#pragma once

#include "packet.hpp"

#include <bitset>
#include <chrono>

namespace stride {

inline constexpr std::uint16_t replay_deadline_ms = 250;

// One caller-requested ID from one sender. Use a fresh object for the next request.
class WindowAssembly {
public:
    using Clock = std::chrono::steady_clock;
    enum class State { pending, complete, expired, conflict };

    WindowAssembly(std::uint32_t window_id, Clock::time_point deadline)
        : window_id_(window_id), deadline_(deadline) {}

    void accept(std::span<const std::uint8_t> bytes, Clock::time_point now);
    void expire(Clock::time_point now);

    [[nodiscard]] State state() const { return state_; }
    [[nodiscard]] auto received() const { return received_; }
    [[nodiscard]] std::size_t duplicates() const { return duplicates_; }

    // The caller can borrow the samples only while this assembly is alive.
    [[nodiscard]] const Window* completed_window() const {
        return state_ == State::complete ? &samples_ : nullptr;
    }

private:
    const std::uint32_t window_id_;
    const Clock::time_point deadline_;
    State state_ = State::pending;
    Window samples_{};
    std::bitset<packets_per_window> received_{};
    std::size_t duplicates_ = 0;
};

}  // namespace stride
