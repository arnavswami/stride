#include "reassembly.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <optional>
#include <span>
#include <stdexcept>
#include <string_view>
#include <system_error>

namespace {

// Match 32 samples × 6 channels × 4 bytes without transmitting recordings.
constexpr auto payload = [] {
    std::array<std::uint8_t, stride::payload_bytes> bytes{};
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = static_cast<unsigned char>(i % 251);
    }
    return bytes;
}();

void check(int result, const char* operation) {
    if (result == -1) {
        throw std::system_error(errno, std::generic_category(), operation);
    }
}

class UdpSocket {
public:
    UdpSocket() : fd_(::socket(AF_INET, SOCK_DGRAM, 0)) { check(fd_, "socket"); }
    ~UdpSocket() { ::close(fd_); }
    UdpSocket(const UdpSocket&) = delete;
    UdpSocket& operator=(const UdpSocket&) = delete;
    int fd() const { return fd_; }

private:
    int fd_;
};

sockaddr_in loopback(std::uint16_t port) {
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = htons(port);
    return address;
}

void send_datagram(int fd, std::uint16_t port, std::span<const std::uint8_t> bytes) {
    const auto target = loopback(port);
    const auto sent = ::sendto(fd, bytes.data(), bytes.size(), 0,
                               reinterpret_cast<const sockaddr*>(&target), sizeof(target));
    if (sent == -1) {
        throw std::system_error(errno, std::generic_category(), "sendto");
    }
    if (static_cast<std::size_t>(sent) != bytes.size()) {
        throw std::runtime_error("Incomplete UDP send");
    }
    std::cout << "Sent " << sent << " bytes to 127.0.0.1:" << port << '\n';
}

void send_window(int fd, std::uint16_t port, std::uint32_t window_id) {
    // The local Python pipe uses native float32. Only the encoder defines the wire format.
    stride::Window window{};
    constexpr std::streamsize sample_bytes = sizeof(float) * stride::channel_count;
    for (auto& sample : window) {
        if (!std::cin.read(reinterpret_cast<char*>(sample.data()), sample_bytes)) {
            throw std::runtime_error("Incomplete sensor window");
        }
    }
    if (std::cin.peek() != std::char_traits<char>::eof() || std::cin.bad()) {
        throw std::runtime_error("Expected exactly one sensor window");
    }
    const auto packets = stride::packetize(window, window_id);
    for (const auto& packet : packets) {
        send_datagram(fd, port, packet);
    }
}

void set_receive_timeout(int fd, std::uint16_t timeout_ms) {
    const timeval timeout{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    check(::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)), "setsockopt");
}

void announce_receiver(int fd) {
    sockaddr_in local{};
    socklen_t length = sizeof(local);
    check(::getsockname(fd, reinterpret_cast<sockaddr*>(&local), &length), "getsockname");
    std::cout << "Listening on 127.0.0.1:" << ntohs(local.sin_port) << std::endl;
}

std::size_t receive_datagram(int fd, std::span<std::uint8_t> buffer) {
    const auto received = ::recvfrom(fd, buffer.data(), buffer.size(), 0, nullptr, nullptr);
    if (received == -1) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            throw std::runtime_error("Receive timed out");
        }
        throw std::system_error(errno, std::generic_category(), "recvfrom");
    }
    return static_cast<std::size_t>(received);
}

// Both receivers reserve one extra byte so a truncated oversized datagram fails validation.
void receive_payload(int fd) {
    std::array<std::uint8_t, payload.size() + 1> buffer{};
    const auto received = receive_datagram(fd, buffer);
    if (received != payload.size()) {
        throw std::runtime_error("Unexpected datagram length");
    }
    if (!std::equal(payload.begin(), payload.end(), buffer.begin())) {
        throw std::runtime_error("Unexpected payload bytes");
    }
    std::cout << "Verified " << received << " bytes in one UDP datagram\n";
}

void inspect_packets(int fd) {
    std::array<std::uint8_t, stride::datagram_bytes + 1> buffer{};
    for (std::size_t i = 0; i < stride::packets_per_window; ++i) {
        const auto size = receive_datagram(fd, buffer);
        const auto packet = stride::decode_packet(std::span{buffer}.first(size));
        if (!packet) {
            throw std::runtime_error("Invalid sensor packet");
        }
        const auto first = packet->index * stride::samples_per_packet;
        std::cout << "Window " << packet->window_id << " packet " << static_cast<unsigned>(packet->index)
                  << " samples " << first << '-' << first + packet->samples.size() - 1 << '\n';
    }
}

int report_window(std::uint32_t id, const stride::WindowAssembly& assembly) {
    std::cout << "Window " << id << " | duplicates " << assembly.duplicates();
    if (const auto* window = assembly.completed_window()) {
        std::cout << " | complete | " << window->size() << " samples\n";
        return 0;
    }
    if (assembly.state() == stride::WindowAssembly::State::conflict) {
        std::cout << " | conflicting duplicate | discarded\n";
        return 2;
    }
    std::cout << " | expired | missing";
    for (std::size_t i = 0; i < stride::packets_per_window; ++i) {
        if (!assembly.received().test(i)) {
            std::cout << ' ' << i;
        }
    }
    std::cout << " | discarded\n";
    return 2;
}

int assemble_window(int fd, std::uint32_t id, std::uint16_t timeout_ms) {
    using Assembly = stride::WindowAssembly;
    using namespace std::chrono;
    const auto deadline = Assembly::Clock::now() + milliseconds(timeout_ms);
    Assembly assembly(id, deadline);
    std::optional<in_port_t> peer_port;
    std::array<std::uint8_t, stride::datagram_bytes + 1> buffer{};
    announce_receiver(fd);

    for (;;) {
        const auto now = Assembly::Clock::now();
        assembly.expire(now);
        if (assembly.state() != Assembly::State::pending) {
            break;
        }
        // Recompute the remaining wait even when only irrelevant traffic arrives.
        const auto wait = ceil<milliseconds>(deadline - now);
        pollfd socket{fd, POLLIN, 0};
        const int ready = ::poll(&socket, 1, static_cast<int>(wait.count()));
        if (ready == 0 || (ready < 0 && errno == EINTR)) {
            continue;
        }
        check(ready, "poll");
        sockaddr_in peer{};
        socklen_t length = sizeof(peer);
        const auto size = ::recvfrom(fd, buffer.data(), buffer.size(), MSG_DONTWAIT,
                                     reinterpret_cast<sockaddr*>(&peer), &length);
        if (size == -1) {
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) {
                continue;
            }
            throw std::system_error(errno, std::generic_category(), "recvfrom");
        }
        if (peer.sin_addr.s_addr != htonl(INADDR_LOOPBACK) ||
            (peer_port && peer.sin_port != *peer_port)) {
            continue;
        }
        const auto bytes = std::span{buffer}.first(static_cast<std::size_t>(size));
        assembly.accept(bytes, Assembly::Clock::now());
        if (!peer_port && assembly.received().any()) {
            peer_port = peer.sin_port;
        }
    }

    return report_window(id, assembly);
}

std::uint32_t parse_number(std::string_view text) {
    std::uint32_t value{};
    const auto end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || ptr != end) {
        throw std::invalid_argument("Expected an unsigned 32-bit integer");
    }
    return value;
}

std::uint16_t parse_port_or_timeout(std::string_view text) {
    const auto number = parse_number(text);
    if (number == 0 || number > 65535) {
        throw std::invalid_argument("Port or timeout must be in 1..65535");
    }
    return static_cast<std::uint16_t>(number);
}

}  // namespace

int main(int argc, char** argv) try {
    const std::string_view command = argc > 1 ? argv[1] : "";
    const bool listen = command == "receive" || command == "inspect";
    const bool assemble = command == "assemble";
    const bool valid = (listen && (argc == 2 || argc == 3)) ||
                       (assemble && (argc == 3 || argc == 4)) ||
                       (command == "send" && argc == 3) || (command == "send-window" && argc == 4);
    if (!valid) {
        std::cerr << "Usage: udp_demo receive|inspect [timeout_ms] | send PORT | "
                     "send-window PORT WINDOW_ID < data/window.f32 | assemble WINDOW_ID [deadline_ms]\n";
        return 1;
    }
    UdpSocket socket;
    const auto local = loopback(0);  // The OS assigns an available port to each process.
    check(::bind(socket.fd(), reinterpret_cast<const sockaddr*>(&local), sizeof(local)), "bind");
    if (assemble) {
        const auto deadline_ms = argc == 4 ? parse_port_or_timeout(argv[3]) : stride::replay_deadline_ms;
        return assemble_window(socket.fd(), parse_number(argv[2]), deadline_ms);
    }
    if (listen) {
        const std::uint16_t timeout_ms = argc == 3 ? parse_port_or_timeout(argv[2]) : 60000;
        set_receive_timeout(socket.fd(), timeout_ms);
        announce_receiver(socket.fd());
        if (command == "inspect") {
            inspect_packets(socket.fd());
        } else {
            receive_payload(socket.fd());
        }
    } else if (command == "send-window") {
        send_window(socket.fd(), parse_port_or_timeout(argv[2]), parse_number(argv[3]));
    } else {
        send_datagram(socket.fd(), parse_port_or_timeout(argv[2]), payload);
    }
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
