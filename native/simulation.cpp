#include "simulation.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace stride {
namespace {

void validate(const Scenario& scenario) {
    if (!std::isfinite(scenario.loss) || scenario.loss < 0.0 || scenario.loss > 1.0 ||
        scenario.windows == 0) {
        throw std::invalid_argument("Expected loss in [0, 1] and a positive window count");
    }
    if (scenario.deadline_ms == 0) {
        throw std::invalid_argument("Expected a positive deadline in milliseconds");
    }
}

}  // namespace

double expected_coverage(const Scenario& scenario) {
    validate(scenario);
    // Integer delays include both endpoints. Arrival exactly at the deadline is late.
    const double slots = scenario.max_delay_ms + 1.0;
    const double on_time = std::min<double>(scenario.deadline_ms, slots) / slots;
    return std::pow((1.0 - scenario.loss) * on_time, packets_per_window);
}

void Counts::add(const Counts& other) {
    completed += other.completed;
    reordered += other.reordered;
    dropped += other.dropped;
    late += other.late;
}

Replay replay_window(const Window& input, std::uint32_t id, const Schedule& schedule,
                     std::uint16_t deadline_ms) {
    using namespace std::chrono;
    if (deadline_ms == 0) {
        throw std::invalid_argument("Expected a positive deadline in milliseconds");
    }
    constexpr WindowAssembly::Clock::time_point start{};
    const milliseconds budget{deadline_ms};
    const auto deadline = start + budget;
    Replay result{WindowAssembly(id, deadline), {}};
    auto& [assembly, counts] = result;
    const auto packets = packetize(input, id);

    // Pairs sort by delay, then by packet index for simultaneous arrivals.
    std::array<std::pair<milliseconds, std::size_t>, packets_per_window> arrivals{};
    std::size_t size = 0;
    for (std::size_t i = 0; i < schedule.size(); ++i) {
        if (!schedule[i]) {
            ++counts.dropped;
        } else if (*schedule[i] < milliseconds::zero()) {
            throw std::invalid_argument("Negative packet delay");
        } else if (*schedule[i] >= budget) {
            ++counts.late;
        } else {
            arrivals[size++] = {*schedule[i], i};
        }
    }

    std::sort(arrivals.begin(), arrivals.begin() + size);
    bool reordered = false;
    for (std::size_t i = 0; i < size; ++i) {
        const auto [delay, index] = arrivals[i];
        if (i > 0 && index < arrivals[i - 1].second) {
            reordered = true;
        }
        assembly.accept(packets[index], start + delay);
    }
    assembly.expire(deadline);  // Even a request with zero arrivals has a deadline.
    if (const auto* output = assembly.completed_window()) {
        if (*output != input) {
            throw std::runtime_error("Reassembled samples differ from the input");
        }
        ++counts.completed;
    } else if (assembly.state() != WindowAssembly::State::expired) {
        throw std::runtime_error("Unexpected reassembly state");
    }
    counts.reordered = reordered;
    return result;
}

NetworkTrial::NetworkTrial(const Scenario& scenario, std::uint32_t trial) : scenario_(scenario) {
    validate(scenario);
    // Keep packet losses paired across delay scenarios and vice versa.
    std::seed_seq loss_seed{scenario.seed, trial, 0u};
    std::seed_seq delay_seed{scenario.seed, trial, 1u};
    loss_rng_.seed(loss_seed);
    delay_rng_.seed(delay_seed);
}

Replay NetworkTrial::transmit(const Window& input, std::uint32_t id) {
    std::uniform_real_distribution<double> loss_draw(0.0, 1.0);
    std::uniform_int_distribution<std::uint32_t> delay_draw(0, scenario_.max_delay_ms);
    Schedule schedule{};
    for (auto& arrival : schedule) {
        const bool dropped = loss_draw(loss_rng_) < scenario_.loss;
        const auto delay = std::chrono::milliseconds{delay_draw(delay_rng_)};
        if (!dropped) {
            arrival = delay;
        }
    }
    return replay_window(input, id, schedule, scenario_.deadline_ms);
}

Counts simulate_trial(const Scenario& scenario, std::uint32_t trial) {
    NetworkTrial network(scenario, trial);
    // Distinct samples make a misplaced packet observable. Loss is payload-independent.
    Window input{};
    for (std::size_t row = 0; row < input.size(); ++row) {
        for (std::size_t channel = 0; channel < channel_count; ++channel) {
            input[row][channel] = static_cast<float>(row * channel_count + channel);
        }
    }

    Counts counts;
    for (std::uint32_t id = 0; id < scenario.windows; ++id) {
        counts.add(network.transmit(input, id).counts);
    }
    return counts;
}

}  // namespace stride
