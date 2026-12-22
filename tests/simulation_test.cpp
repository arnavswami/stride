#include "simulation.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {

using namespace std::chrono_literals;
using stride::replay_window;
using stride::simulate_trial;

void require(bool ok, const char* message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}

void check_schedules() {
    stride::Window input{};
    for (std::size_t i = 0; i < input.size(); ++i) {
        input[i][0] = static_cast<float>(i);
    }
    const auto reverse = replay_window(input, 1, {249ms, 200ms, 100ms, 0ms});
    const auto* restored = reverse.assembly.completed_window();
    require(restored && *restored == input && reverse.counts.reordered == 1, "Reverse order failed");

    const auto tied = replay_window(input, 2, {249ms, 249ms, 249ms, 249ms}).counts;
    require(tied.completed == 1 && tied.reordered == 0, "Ties should preserve index order");

    const auto edge = replay_window(input, 3, {100ms, 150ms, 200ms, 250ms});
    require(!edge.assembly.completed_window() && edge.counts.late == 1 && edge.counts.dropped == 0,
            "Deadline should start at the request and exclude 250 ms");
    const auto extended = replay_window(input, 3, {100ms, 150ms, 200ms, 250ms}, 251);
    require(extended.assembly.completed_window() && extended.counts.late == 0,
            "A 251 ms deadline should admit a packet at 250 ms");

    const auto mixed = replay_window(input, 4,
                                     {10ms, std::nullopt, 0ms, std::chrono::milliseconds::max()}).counts;
    require(mixed.completed == 0 && mixed.reordered == 1 && mixed.dropped == 1 && mixed.late == 1,
            "Incorrect accounting for an incomplete request");
    const auto empty = replay_window(input, 5, {}).counts;
    require(empty.completed == 0 && empty.dropped == 4, "Total loss should expire");

    try {
        (void)replay_window(input, 6, {-1ms, 1ms, 2ms, 3ms});
        throw std::runtime_error("Accepted a negative delay");
    } catch (const std::invalid_argument&) {
    }
}

void check_trials() {
    stride::Scenario scenario{.loss = 0.0, .windows = 100};
    const auto clean = simulate_trial(scenario, 0);
    require(clean.completed == 100 && clean.dropped == 0 && clean.late == 0 && clean.reordered == 0,
            "Clean simulation should deliver every packet");
    scenario.loss = 1.0;
    const auto lost = simulate_trial(scenario, 0);
    require(lost.completed == 0 && lost.dropped == 400 && lost.late == 0, "Total loss failed");

    scenario = {.loss = 0.1, .windows = 5000};
    const auto baseline = simulate_trial(scenario, 0);
    require(std::abs(stride::expected_coverage(scenario) - 0.6561) < 1e-12, "Loss formula");
    scenario.max_delay_ms = 249;
    const auto shuffled = simulate_trial(scenario, 0);
    require(shuffled.reordered > 0 && shuffled.completed == baseline.completed &&
            shuffled.dropped == baseline.dropped && shuffled.late == 0,
            "Timely reordering changed coverage");

    scenario.max_delay_ms = 299;
    const auto delayed = simulate_trial(scenario, 0);
    require(delayed == simulate_trial(scenario, 0), "Same seed and trial gave different outcomes");
    require(delayed.dropped == baseline.dropped && delayed.late > 0 &&
            delayed.completed < baseline.completed, "Delays should preserve the drop count");
    require(delayed != simulate_trial(scenario, 1), "Consecutive trials repeated all counts");
    const double expected = stride::expected_coverage(scenario);
    require(std::abs(expected - 0.31640625) < 1e-12, "Inclusive delay formula");
    const double observed = static_cast<double>(delayed.completed) / scenario.windows;
    const double error = std::sqrt(expected * (1 - expected) / scenario.windows);
    require(std::abs(observed - expected) < 6 * error, "Coverage far outside sampling variation");
    scenario.deadline_ms = 300;
    const auto extended = simulate_trial(scenario, 0);
    require(extended.completed == baseline.completed && extended.late == 0 &&
            std::abs(stride::expected_coverage(scenario) - 0.6561) < 1e-12,
            "A 300 ms deadline should cover all surviving packets through 299 ms");
    scenario.deadline_ms = 500;
    require(extended == simulate_trial(scenario, 0), "Excess wait changed the results");
}

}  // namespace

int main() try {
    check_schedules();
    check_trials();
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
