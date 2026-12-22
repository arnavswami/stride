#include "reassembly.hpp"

#include <algorithm>
#include <cstring>

namespace stride {

void WindowAssembly::expire(Clock::time_point now) {
    if (state_ == State::pending && now >= deadline_) {
        state_ = State::expired;
    }
}

void WindowAssembly::accept(std::span<const std::uint8_t> bytes, Clock::time_point now) {
    expire(now);
    if (state_ != State::pending) {
        return;
    }
    const auto packet = decode_packet(bytes);
    if (!packet || packet->window_id != window_id_) {
        return;
    }

    // decode_packet checked the index before we use it as an array offset.
    const auto index = packet->index;
    const auto first = index * samples_per_packet;
    auto rows = std::span{samples_}.subspan(first, samples_per_packet);
    if (received_.test(index)) {
        // Compare only float bytes, including the sign bit of zero. Never overwrite a slot.
        for (std::size_t i = 0; i < rows.size(); ++i) {
            if (std::memcmp(rows[i].data(), packet->samples[i].data(),
                            channel_count * sizeof(float)) != 0) {
                state_ = State::conflict;
                return;
            }
        }
        ++duplicates_;
        return;
    }

    std::copy(packet->samples.begin(), packet->samples.end(), rows.begin());
    received_.set(index);
    if (received_.all()) {
        state_ = State::complete;
    }
}

}  // namespace stride
