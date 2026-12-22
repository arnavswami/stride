// One CPU trial. tools.benchmark supplies the same first-fold inputs to both implementations.
#include "model.hpp"
#include "simulation.hpp"

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

auto elapsed_ns(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

std::vector<stride::Window> read_windows() {
    // Bound the input by the UCI HAR training split and keep the corpus off the stack.
    constexpr std::size_t max_windows = 7'352;
    constexpr std::streamsize sample_bytes = sizeof(float) * stride::channel_count;
    std::vector<stride::Window> windows;
    while (std::cin.peek() != std::char_traits<char>::eof()) {
        if (windows.size() == max_windows) {
            throw std::invalid_argument("Too many benchmark windows");
        }
        for (auto& sample : windows.emplace_back()) {
            if (!std::cin.read(reinterpret_cast<char*>(sample.data()), sample_bytes)) {
                throw std::invalid_argument("Incomplete benchmark window");
            }
        }
    }
    if (windows.empty() || std::cin.bad()) {
        throw std::invalid_argument("Expected float32 sensor windows");
    }
    return windows;
}

void measure(std::size_t count, auto predict_one) {
    std::vector<stride::Prediction> warm(count), results(count);
    std::vector<std::int64_t> latency(count);
    for (std::size_t i = 0; i < count; ++i) {
        warm[i] = predict_one(i);
    }
    // Consume the timed results outside the measurement, including in optimized builds.
    const auto verify = [&] {
        for (std::size_t i = 0; i < count; ++i) {
            if (results[i].activity_id != warm[i].activity_id ||
                results[i].probabilities != warm[i].probabilities) {
                throw std::runtime_error("Prediction changed between benchmark passes");
            }
        }
    };

    for (std::size_t i = 0; i < count; ++i) {
        const auto start = Clock::now();
        results[i] = predict_one(i);
        latency[i] = elapsed_ns(start);
    }
    verify();

    const auto start = Clock::now();
    for (std::size_t i = 0; i < count; ++i) {
        results[i] = predict_one(i);
    }
    const auto pass_ns = elapsed_ns(start);
    verify();

    std::cout << pass_ns << '\n' << std::setprecision(17);
    for (std::size_t i = 0; i < count; ++i) {
        std::cout << latency[i] << ' ' << results[i].activity_id;
        for (double p : results[i].probabilities) {
            std::cout << ' ' << p;
        }
        std::cout << '\n';
    }
}

}  // namespace

int main(int argc, char** argv) try {
    const bool replay = argc == 3 && std::string_view(argv[2]) == "--replay";
    if (argc != 2 && !replay) {
        std::cerr << "Usage: stride_benchmark MODEL [--replay] < windows.f32\n";
        return 1;
    }
    std::ifstream file(argv[1]);
    const auto model = stride::load_model(file);
    const auto windows = read_windows();
    if (replay) {
        // Fixed, lossless, out-of-order arrivals in virtual time. No waiting or sockets.
        constexpr stride::Schedule schedule{1ms, 3ms, 0ms, 2ms};
        measure(windows.size(), [&](std::size_t i) {
            const auto result = stride::replay_window(windows[i], static_cast<std::uint32_t>(i), schedule);
            const auto* window = result.assembly.completed_window();
            if (!window) {
                throw std::runtime_error("Lossless replay expired");
            }
            return stride::predict(*window, model);
        });
    } else {
        measure(windows.size(), [&](std::size_t i) { return stride::predict(windows[i], model); });
    }
    return !std::cout;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
