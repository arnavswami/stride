#pragma once

#include "features.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

namespace stride {

inline constexpr std::size_t samples_per_packet = 32;
inline constexpr std::size_t packets_per_window =
    samples_per_window / samples_per_packet;
static_assert(samples_per_window % samples_per_packet == 0);

// Version 1: 'S', 'T', version, packet index, big-endian uint32 window ID.
inline constexpr std::size_t header_bytes = 8;
inline constexpr std::size_t payload_bytes = samples_per_packet * channel_count * 4;
inline constexpr std::size_t datagram_bytes = header_bytes + payload_bytes;
using Datagram = std::array<std::uint8_t, datagram_bytes>;

struct SensorPacket {
    std::uint32_t window_id;
    std::uint8_t index;
    std::array<Sample, samples_per_packet> samples;
};

// Validate and encode the whole window before sending any part of it.
[[nodiscard]] std::array<Datagram, packets_per_window>
packetize(const Window& window, std::uint32_t window_id);

// Reject malformed datagrams without exposing partially decoded samples.
[[nodiscard]] std::optional<SensorPacket> decode_packet(std::span<const std::uint8_t> bytes);

}  // namespace stride
