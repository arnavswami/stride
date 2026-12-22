#include "features.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace stride {

Features extract_features(const Window& window) {
    constexpr double count = samples_per_window;
    Features features{};
    for (std::size_t channel = 0; channel < channel_count; ++channel) {
        double sum = 0.0;
        float minimum = window.front()[channel];
        float maximum = minimum;

        for (const auto& sample : window) {
            const float value = sample[channel];
            if (!std::isfinite(value)) {
                throw std::invalid_argument("All sensor readings must be finite");
            }
            sum += value;
            minimum = std::min(minimum, value);
            maximum = std::max(maximum, value);
        }

        // Center before squaring to retain small variations around a large mean.
        const double mean = sum / count;
        double squared_deviations = 0.0;
        for (const auto& sample : window) {
            const double delta = sample[channel] - mean;
            squared_deviations += delta * delta;
        }

        features[channel] = mean;
        features[channel_count + channel] = std::sqrt(squared_deviations / count);
        features[2 * channel_count + channel] = minimum;
        features[3 * channel_count + channel] = maximum;
    }
    return features;
}

}  // namespace stride
