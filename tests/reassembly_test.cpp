#include "reassembly.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

using namespace std::chrono_literals;
using stride::WindowAssembly;
using State = WindowAssembly::State;
constexpr WindowAssembly::Clock::time_point start{};
constexpr auto deadline = start + 250ms;

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void check_orders(const stride::Window& input, std::uint32_t id) {
    const auto packets = stride::packetize(input, id);
    std::array order{0u, 1u, 2u, 3u};
    do {
        WindowAssembly assembly(id, deadline);
        for (std::size_t i = 0; i < order.size(); ++i) {
            require(!assembly.completed_window(), "Exposed an incomplete window");
            assembly.accept(packets[order[i]], start);
            assembly.accept(packets[order[i]], start);
        }
        const auto* result = assembly.completed_window();
        require(result && assembly.duplicates() == 3, "Duplicate advanced or reopened assembly");
        for (std::size_t i = 0; i < input.size(); ++i) {
            require(std::memcmp((*result)[i].data(), input[i].data(), 6 * sizeof(float)) == 0,
                    "Reconstructed samples differ");
        }
        assembly.expire(deadline);
        require(assembly.state() == State::complete, "Expired a finished request");
    } while (std::next_permutation(order.begin(), order.end()));
}

void check_incomplete(const stride::Window& input) {
    const auto packets = stride::packetize(input, 0);
    // All proper subsets, including the case where no packet ever arrives.
    for (unsigned mask = 0; mask < 15; ++mask) {
        WindowAssembly assembly(0, deadline);
        for (unsigned i = 0; i < 4; ++i) {
            if (mask & (1u << i)) {
                assembly.accept(packets[i], start);
            }
        }
        for (unsigned i = 0; i < 4; ++i) {
            if (mask & (1u << i)) {
                assembly.accept(packets[i], deadline - 1ms);
            }
        }
        assembly.expire(deadline);
        for (const auto& packet : packets) {
            assembly.accept(packet, deadline + 1ms);
        }
        require(assembly.state() == State::expired && !assembly.completed_window(),
                "Expired window was usable");
        require(assembly.received().to_ulong() == mask, "Late packet changed missing indices");
    }
    WindowAssembly just_before(0, deadline), exactly_at(0, deadline);
    for (unsigned i = 0; i < 3; ++i) {
        just_before.accept(packets[i], start);
        exactly_at.accept(packets[i], start);
    }
    just_before.accept(packets[3], deadline - 1ns);
    exactly_at.accept(packets[3], deadline);
    require(just_before.completed_window(), "Rejected a timely final packet");
    require(exactly_at.state() == State::expired, "Accepted a packet at the deadline");
}

void check_isolation(stride::Window input) {
    const auto first = stride::packetize(input, 42);
    input.back().back() = -0.0f;
    const auto changed = stride::packetize(input, 42);
    const auto other = stride::packetize(input, 43);
    WindowAssembly a(42, deadline), b(43, deadline);
    a.accept({}, start);
    auto malformed = first[0];
    malformed[3] = 4;
    a.accept(malformed, start);
    a.accept(other[1], start);
    require(a.received().none(), "Malformed or foreign packet changed assembly");
    a.accept(first[3], start);
    b.accept(other[3], start);
    a.accept(changed[3], start);
    for (unsigned i = 0; i < 3; ++i) {
        a.accept(first[i], start);
        b.accept(other[i], start);
    }
    require(a.state() == State::conflict && !a.completed_window(),
            "Conflicting duplicate allowed completion");
    require(b.completed_window() && *b.completed_window() == input, "Mixed unrelated windows");
}

// Optional dataset check. The default CTest run needs no recorded data.
void check_stream() {
    stride::Window input{};
    std::uint32_t count = 0;
    constexpr std::streamsize row_bytes = stride::channel_count * sizeof(float);
    while (std::cin.peek() != std::char_traits<char>::eof()) {
        for (auto& row : input) {
            if (!std::cin.read(reinterpret_cast<char*>(row.data()), row_bytes)) {
                throw std::runtime_error("Truncated input window");
            }
        }
        check_orders(input, count++);
    }
    require(count > 0 && !std::cin.bad(), "Expected at least one valid window");
    std::cout << count << " windows matched byte for byte in all 24 packet orders\n";
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--stdin") {
        check_stream();
        return 0;
    }
    require(argc == 1, "Usage: reassembly_test [--stdin]");
    stride::Window input{};
    float value = -384.5f;
    for (auto& row : input) {
        for (auto& channel : row) {
            channel = value++;
        }
    }
    input.back().back() = 0.0f;
    check_orders(input, 42);
    check_incomplete(input);
    check_isolation(input);
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
