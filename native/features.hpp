#pragma once

#include <array>
#include <cstddef>

namespace stride {

inline constexpr std::size_t samples_per_window = 128;
inline constexpr std::size_t channel_count = 6;

// Each sample contains total acceleration XYZ followed by gyroscope XYZ.
using Sample = std::array<float, channel_count>;
using Window = std::array<Sample, samples_per_window>;
using Features = std::array<double, 4 * channel_count>;

// Returns means, population standard deviations, minima and maxima in six-channel blocks.
// Throws std::invalid_argument if any reading is nonfinite.
[[nodiscard]] Features extract_features(const Window& window);

}  // namespace stride
