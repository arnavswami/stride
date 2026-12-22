#include "features.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    // Same hand-worked example as tests/test_features.py.
    stride::Window window{};
    constexpr std::array pattern{0.0f, 1.0f, 2.0f, 1.0f};
    for (std::size_t i = 0; i < window.size(); ++i) {
        window[i][0] = pattern[i % pattern.size()];
        window[i][5] = -3.0f;
    }

    const stride::Features expected{
        1, 0, 0, 0, 0, -3,
        std::sqrt(0.5), 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, -3,
        2, 0, 0, 0, 0, -3,
    };
    const auto actual = stride::extract_features(window);
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected[i]) > 1e-12) {
            std::cerr << "Feature " << i << ": expected " << expected[i]
                      << ", got " << actual[i] << '\n';
            return 1;
        }
    }

    using Limits = std::numeric_limits<float>;
    for (float invalid : {Limits::quiet_NaN(), Limits::infinity(), -Limits::infinity()}) {
        window.back().back() = invalid;
        try {
            (void)stride::extract_features(window);
        } catch (const std::invalid_argument&) {
            continue;
        }
        std::cerr << "Accepted a nonfinite reading\n";
        return 1;
    }
}
