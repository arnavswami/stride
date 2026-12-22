#pragma once

#include "features.hpp"

#include <array>
#include <cstddef>
#include <iosfwd>

namespace stride {

inline constexpr std::size_t activity_count = 6;

struct StandardScaler {
    Features mean;
    Features scale;
};

struct ModelParameters {
    StandardScaler scaler;
    // Row i corresponds to UCI activity ID i + 1.
    std::array<Features, activity_count> weights;
    std::array<double, activity_count> intercepts;
};

struct Prediction {
    std::array<double, activity_count> scores;
    std::array<double, activity_count> probabilities;
    std::size_t activity_id;  // UCI IDs start at 1.
};

// Load once before processing windows. Reject incompatible or malformed exports.
[[nodiscard]] ModelParameters load_model(std::istream& input);
[[nodiscard]] Features standardize(const Features& input, const StandardScaler& scaler);
[[nodiscard]] Prediction predict(const Window& window, const ModelParameters& model);

}  // namespace stride
