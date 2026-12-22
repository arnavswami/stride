#include "model.hpp"

#include <cmath>
#include <istream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace stride {

Features standardize(const Features& input, const StandardScaler& scaler) {
    Features result{};
    for (std::size_t j = 0; j < input.size(); ++j) {
        if (!std::isfinite(scaler.scale[j]) || scaler.scale[j] <= 0.0) {
            throw std::invalid_argument("Expected a finite positive scale");
        }
        result[j] = (input[j] - scaler.mean[j]) / scaler.scale[j];
        if (!std::isfinite(result[j])) {
            throw std::invalid_argument("Nonfinite standardized feature");
        }
    }
    return result;
}

Prediction predict(const Window& window, const ModelParameters& model) {
    const Features z = standardize(extract_features(window), model.scaler);
    Prediction result{};
    std::size_t best = 0;
    for (std::size_t k = 0; k < activity_count; ++k) {
        double score = model.intercepts[k];
        for (std::size_t j = 0; j < z.size(); ++j) {
            score += model.weights[k][j] * z[j];
        }
        if (!std::isfinite(score)) {
            throw std::invalid_argument("Nonfinite activity score");
        }
        result.scores[k] = score;
        // Match scikit-learn's first maximum, even when probabilities round to a tie.
        if (score > result.scores[best]) {
            best = k;
        }
    }
    result.activity_id = best + 1;

    // Shifting by the maximum keeps each exponential in [0, 1] and at least one at 1.
    double sum = 0.0;
    for (std::size_t k = 0; k < activity_count; ++k) {
        result.probabilities[k] = std::exp(result.scores[k] - result.scores[best]);
        sum += result.probabilities[k];
    }
    for (double& probability : result.probabilities) {
        probability /= sum;
    }
    return result;
}

ModelParameters load_model(std::istream& input) {
    std::string line;
    if (!std::getline(input, line) || line != "stride-logreg-v1") {
        throw std::invalid_argument("Expected a stride-logreg-v1 model");
    }

    ModelParameters model{};
    // Match the statistic-major order of extract_features, including channel order.
    constexpr std::array channels{"total_acc_x", "total_acc_y", "total_acc_z",
                                  "body_gyro_x", "body_gyro_y", "body_gyro_z"};
    constexpr std::array stats{"mean", "std", "min", "max"};
    static_assert(channels.size() * stats.size() == Features{}.size());
    std::size_t j = 0;
    for (const auto stat : stats) {
        for (const auto channel : channels) {
            const std::string expected = std::string(channel) + "_" + stat;
            if (!std::getline(input, line)) {
                throw std::invalid_argument("Missing scaler row for " + expected);
            }
            std::istringstream row(line);
            std::string name;
            auto& mean = model.scaler.mean[j];
            auto& scale = model.scaler.scale[j];
            if (!(row >> name >> mean >> scale) || name != expected ||
                !std::isfinite(mean) || !std::isfinite(scale) || scale <= 0.0 ||
                !(row >> std::ws).eof()) {
                throw std::invalid_argument("Invalid scaler row for " + expected);
            }
            ++j;
        }
    }

    for (std::size_t i = 0; i < activity_count; ++i) {
        if (!std::getline(input, line)) {
            throw std::invalid_argument("Missing classifier row");
        }
        std::istringstream row(line);
        std::string label;
        auto& bias = model.intercepts[i];
        if (!(row >> label >> bias) || label != std::to_string(i + 1) || !std::isfinite(bias)) {
            throw std::invalid_argument("Invalid activity ID or intercept");
        }
        for (double& weight : model.weights[i]) {
            if (!(row >> weight) || !std::isfinite(weight)) {
                throw std::invalid_argument("Invalid classifier weight");
            }
        }
        if (!(row >> std::ws).eof()) {
            throw std::invalid_argument("Unexpected classifier data");
        }
    }
    if (!(input >> std::ws).eof() || input.bad()) {
        throw std::invalid_argument("Unexpected trailing model data");
    }
    return model;
}

}  // namespace stride
