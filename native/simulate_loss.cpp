#include "simulation.hpp"

#include <charconv>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace {

constexpr auto usage = "Usage: simulate_loss [--loss 0.10] [--max-delay-ms 0] "
                       "[--deadline-ms 250] [--windows 10000] [--trials 5] [--seed 42]\n";

void parse_number(std::string_view text, auto& value) {
    const auto end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || ptr != end) {
        throw std::invalid_argument("Invalid number");
    }
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view{argv[1]} == "--help") {
        std::cout << usage;
        return 0;
    }
    stride::Scenario scenario;
    std::uint32_t trials = 5;
    for (int i = 1; i < argc; i += 2) {
        if (i + 1 == argc) {
            throw std::invalid_argument("Missing option value");
        }
        const std::string_view option = argv[i];
        const std::string_view value = argv[i + 1];
        if (option == "--loss") {
            parse_number(value, scenario.loss);
        } else if (option == "--max-delay-ms") {
            parse_number(value, scenario.max_delay_ms);
        } else if (option == "--deadline-ms") {
            parse_number(value, scenario.deadline_ms);
        } else if (option == "--windows") {
            parse_number(value, scenario.windows);
        } else if (option == "--seed") {
            parse_number(value, scenario.seed);
        } else if (option == "--trials") {
            parse_number(value, trials);
        } else {
            throw std::invalid_argument("Unknown option");
        }
    }

    const auto requests = std::uint64_t{scenario.windows} * trials;
    constexpr auto max_requests = std::numeric_limits<std::uint64_t>::max() / stride::packets_per_window;
    if (requests == 0 || requests > max_requests) {
        throw std::invalid_argument("Expected positive counts that fit the packet counters");
    }
    const double expected = stride::expected_coverage(scenario);
    std::cout << std::setprecision(15) << "Loss " << scenario.loss
              << " | delay 0.." << scenario.max_delay_ms << " ms | deadline "
              << scenario.deadline_ms << " ms | seed " << scenario.seed
              << " | " << scenario.windows << " windows per trial\n";

    stride::Counts total;
    std::cout << std::fixed << std::setprecision(3);
    for (std::uint32_t trial = 0; trial < trials; ++trial) {
        const auto counts = stride::simulate_trial(scenario, trial);
        total.add(counts);
        std::cout << "Trial " << trial + 1 << " | coverage "
                  << 100.0 * static_cast<double>(counts.completed) / scenario.windows << "%\n";
    }
    const auto sent = requests * stride::packets_per_window;
    const double coverage = static_cast<double>(total.completed) / static_cast<double>(requests);
    std::cout << "Packets " << sent << " | dropped " << total.dropped << " | late " << total.late
              << " | on time " << sent - total.dropped - total.late
              << "\nRequests " << requests << " | complete " << total.completed
              << " | expired " << requests - total.completed << " | reordered " << total.reordered
              << "\nWindow coverage " << 100.0 * coverage << "% | expected "
              << 100.0 * expected << "%\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n' << usage;
    return 1;
}
