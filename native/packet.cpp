#include "packet.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace stride {
namespace {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
static_assert(packets_per_window == 4 && samples_per_packet == 32 && channel_count == 6,
              "Changing the sensor layout requires a new packet version");
constexpr std::array<std::uint8_t, 3> prefix{'S', 'T', 1};

void write_u32(Datagram& bytes, std::size_t offset, std::uint32_t value) {
    bytes[offset]     = static_cast<std::uint8_t>(value >> 24);
    bytes[offset + 1] = static_cast<std::uint8_t>(value >> 16);
    bytes[offset + 2] = static_cast<std::uint8_t>(value >> 8);
    bytes[offset + 3] = static_cast<std::uint8_t>(value);
}

std::uint32_t read_u32(std::span<const std::uint8_t> bytes, std::size_t offset) {
    return (std::uint32_t{bytes[offset]} << 24) |
           (std::uint32_t{bytes[offset + 1]} << 16) |
           (std::uint32_t{bytes[offset + 2]} << 8) |
           std::uint32_t{bytes[offset + 3]};
}

}  // namespace

std::array<Datagram, packets_per_window>
packetize(const Window& window, std::uint32_t window_id) {
    std::array<Datagram, packets_per_window> packets{};
    for (std::size_t index = 0; index < packets.size(); ++index) {
        auto& bytes = packets[index];
        std::copy(prefix.begin(), prefix.end(), bytes.begin());
        bytes[3] = static_cast<std::uint8_t>(index);
        write_u32(bytes, 4, window_id);

        const auto first = index * samples_per_packet;
        std::size_t offset = header_bytes;
        for (const auto& sample : std::span{window}.subspan(first, samples_per_packet)) {
            for (float value : sample) {
                if (!std::isfinite(value)) {
                    throw std::invalid_argument("Nonfinite sensor reading");
                }
                write_u32(bytes, offset, std::bit_cast<std::uint32_t>(value));
                offset += 4;
            }
        }
    }
    return packets;
}

std::optional<SensorPacket> decode_packet(std::span<const std::uint8_t> bytes) {
    if (bytes.size() != datagram_bytes ||
        !std::equal(prefix.begin(), prefix.end(), bytes.begin()) ||
        bytes[3] >= packets_per_window) {
        return std::nullopt;
    }

    SensorPacket packet{read_u32(bytes, 4), bytes[3], {}};
    std::size_t offset = header_bytes;
    for (auto& sample : packet.samples) {
        for (float& value : sample) {
            value = std::bit_cast<float>(read_u32(bytes, offset));
            if (!std::isfinite(value)) {
                return std::nullopt;
            }
            offset += 4;
        }
    }
    return packet;
}

}  // namespace stride
