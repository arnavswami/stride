// Local test bridge. Both processes use the host's byte order.
#include "features.hpp"
#include "model.hpp"

#include <array>
#include <exception>
#include <fstream>
#include <iostream>
#include <optional>
#include <string_view>

int main(int argc, char** argv) try {
    const bool predict = argc == 3 && std::string_view(argv[2]) == "--predict";
    if (argc > 2 && !predict) {
        std::cerr << "Usage: feature_probe [model.txt [--predict]]\n";
        return 1;
    }
    std::optional<stride::ModelParameters> model;
    if (argc >= 2) {
        std::ifstream file(argv[1]);
        if (!file) {
            std::cerr << "Cannot open model file\n";
            return 1;
        }
        model = stride::load_model(file);
    }

    static_assert(sizeof(float) == 4 && sizeof(double) == 8);
    constexpr std::streamsize sample_bytes = sizeof(float) * stride::channel_count;
    stride::Window window{};
    while (std::cin.peek() != std::char_traits<char>::eof()) {
        for (auto& sample : window) {
            if (!std::cin.read(reinterpret_cast<char*>(sample.data()), sample_bytes)) {
                std::cerr << "Incomplete sensor window\n";
                return 1;
            }
        }
        if (predict) {
            const auto result = stride::predict(window, *model);
            // Pack scores, probabilities and the ID as doubles without struct padding.
            constexpr auto n = stride::activity_count;
            std::array<double, 2 * n + 1> row{};
            for (std::size_t k = 0; k < n; ++k) {
                row[k] = result.scores[k];
                row[n + k] = result.probabilities[k];
            }
            row.back() = static_cast<double>(result.activity_id);
            std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(double) * row.size());
        } else {
            auto row = stride::extract_features(window);
            if (model) {
                row = stride::standardize(row, model->scaler);
            }
            std::cout.write(reinterpret_cast<const char*>(row.data()), sizeof(double) * row.size());
        }
    }
    return std::cin.bad() || !std::cout;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
