#pragma once

#include "reassembly.hpp"

#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <random>

namespace stride {

// Indexed by packet number. No arrival means the packet was dropped.
using Schedule = std::array<std::optional<std::chrono::milliseconds>, packets_per_window>;

struct Scenario {
    double loss = 0.10;
    std::uint32_t max_delay_ms = 0;
    std::uint32_t windows = 10'000;
    std::uint32_t seed = 42;
    std::uint16_t deadline_ms = replay_deadline_ms;
};

struct Counts {
    std::uint64_t completed = 0;
    std::uint64_t reordered = 0;  // Requests with an inversion among timely arrivals.
    std::uint64_t dropped = 0;    // Packets that never arrive.
    std::uint64_t late = 0;       // Surviving packets at or past the deadline.

    void add(const Counts& other);
    bool operator==(const Counts&) const = default;
};

struct Replay {
    WindowAssembly assembly;
    Counts counts;
};

[[nodiscard]] Replay replay_window(const Window& input, std::uint32_t id, const Schedule& schedule,
                                   std::uint16_t deadline_ms = replay_deadline_ms);

// One pair of random streams per trial, advanced once for every request.
class NetworkTrial {
public:
    NetworkTrial(const Scenario& scenario, std::uint32_t trial);
    [[nodiscard]] Replay transmit(const Window& input, std::uint32_t id);

private:
    Scenario scenario_;
    std::mt19937 loss_rng_;
    std::mt19937 delay_rng_;
};

[[nodiscard]] Counts simulate_trial(const Scenario& scenario, std::uint32_t trial);
[[nodiscard]] double expected_coverage(const Scenario& scenario);

}  // namespace stride
