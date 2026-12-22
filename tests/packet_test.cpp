#include "packet.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void check_round_trip() {
    stride::Window window{};
    float next = -384.5f;
    for (auto& sample : window) {
        for (auto& value : sample) {
            value = next++;
        }
    }
    window.front()[0] = 1.0f;
    window.front()[1] = -0.0f;
    window.back().back() = std::numeric_limits<float>::max();

    const auto packets = stride::packetize(window, 0x89abcdef);
    static_assert(stride::packets_per_window == 4 && stride::datagram_bytes == 776);
    constexpr std::array<std::uint8_t, 16> expected{
        'S', 'T', 1, 0, 0x89, 0xab, 0xcd, 0xef,
        0x3f, 0x80, 0, 0, 0x80, 0, 0, 0,
    };
    require(std::equal(expected.begin(), expected.end(), packets[0].begin()),
            "Unexpected header or float byte order");

    for (std::size_t i : {3u, 0u, 2u, 1u}) {
        const auto packet = stride::decode_packet(packets[i]);
        require(packet && packet->window_id == 0x89abcdef && packet->index == i,
                "Incorrect packet identity");
        for (std::size_t j = 0; j < 32; ++j) {
            for (std::size_t k = 0; k < 6; ++k) {
                require(std::bit_cast<std::uint32_t>(packet->samples[j][k]) ==
                            std::bit_cast<std::uint32_t>(window[i * 32 + j][k]),
                        "Changed a sample or channel");
            }
        }
    }
}

void check_invalid_data() {
    stride::Window window{};
    const auto good = stride::packetize(window, 0).front();
    for (std::size_t length = 0; length < good.size(); ++length) {
        require(!stride::decode_packet(std::span{good}.first(length)), "Accepted short packet");
    }
    std::array<std::uint8_t, 777> oversized{};
    std::copy(good.begin(), good.end(), oversized.begin());
    require(!stride::decode_packet(oversized), "Accepted long packet");
    for (std::size_t i = 0; i < 4; ++i) {
        auto bad = good;
        bad[i] = 4;
        require(!stride::decode_packet(bad), "Accepted bad magic, version or index");
    }

    using Limits = std::numeric_limits<float>;
    for (float value : {Limits::quiet_NaN(), Limits::infinity(), -Limits::infinity()}) {
        window.back().back() = value;
        try {
            (void)stride::packetize(window, 0);
            throw std::runtime_error("Encoded a nonfinite sample");
        } catch (const std::invalid_argument&) {
            // A malformed final sample must fail the entire window.
        }
    }
}

}  // namespace

int main() try {
    check_round_trip();
    check_invalid_data();
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
