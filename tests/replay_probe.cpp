// Local bridge for tools.evaluate_replay. The ground truth stays in Python.
#include "model.hpp"
#include "simulation.hpp"

#include <array>
#include <charconv>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

void parse(std::string_view text, auto& value) {
    const auto end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || ptr != end) {
        throw std::invalid_argument("Invalid replay parameter");
    }
}

}  // namespace

int main(int argc, char** argv) try {
    if (argc != 7) {
        std::cerr << "Usage: replay_probe MODEL LOSS MAX_DELAY_MS DEADLINE_MS SEED TRIAL\n";
        return 1;
    }
    std::ifstream file(argv[1]);
    if (!file) {
        throw std::runtime_error("Cannot open model file");
    }
    const auto model = stride::load_model(file);
    stride::Scenario scenario;
    std::uint32_t trial{};
    parse(argv[2], scenario.loss);
    parse(argv[3], scenario.max_delay_ms);
    parse(argv[4], scenario.deadline_ms);
    parse(argv[5], scenario.seed);
    parse(argv[6], trial);
    stride::NetworkTrial network(scenario, trial);

    static_assert(sizeof(float) == 4 && sizeof(double) == 8);
    constexpr std::streamsize sample_bytes = sizeof(float) * stride::channel_count;
    stride::Window input{};
    std::uint32_t id = 0;
    while (std::cin.peek() != std::char_traits<char>::eof()) {
        for (auto& sample : input) {
            if (!std::cin.read(reinterpret_cast<char*>(sample.data()), sample_bytes)) {
                throw std::runtime_error("Incomplete sensor window");
            }
        }
        const auto replay = network.transmit(input, id);
        std::size_t activity = 0;  // Reserved for an expired request. UCI IDs start at 1.
        if (const auto* window = replay.assembly.completed_window()) {
            activity = stride::predict(*window, model).activity_id;
        }
        // One row even on expiry so the caller can distinguish abstention from missing output.
        const std::array row{static_cast<double>(id), static_cast<double>(replay.counts.dropped),
                             static_cast<double>(replay.counts.late), static_cast<double>(activity)};
        std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(double) * row.size());
        ++id;
    }
    return std::cin.bad() || !std::cout;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
