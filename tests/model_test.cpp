#include "model.hpp"

#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

std::string example_model() {
    std::ostringstream text;
    text << "stride-logreg-v1\n";
    for (const auto stat : {"mean", "std", "min", "max"}) {
        for (const auto channel : {"total_acc_x", "total_acc_y", "total_acc_z",
                                   "body_gyro_x", "body_gyro_y", "body_gyro_z"}) {
            text << channel << '_' << stat << " 3 1\n";
        }
    }
    for (int id = 1; id <= 6; ++id) {
        text << id << ' ' << -id;
        for (int j = 0; j < 24; ++j) {
            text << ' ' << 100 * id + j;
        }
        text << '\n';
    }
    return text.str();
}

template <typename Operation>
void expect_invalid(const char* description, Operation operation) {
    try {
        operation();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string("Accepted ") + description);
}

void test_prediction() {
    stride::Window window{};
    for (auto& sample : window) {
        sample[0] = 5.0f;
        sample[5] = -1.0f;
    }
    stride::ModelParameters model{};
    model.scaler.scale.fill(1.0);
    model.scaler.mean[0] = 1.0;
    model.scaler.scale[0] = 2.0;

    // z[0] = (5 - 1) / 2 = 2 and z[23] = -1. Only the last row has a nonzero score.
    model.weights[5][0] = 1.5;
    model.weights[5][23] = 2.0;
    model.intercepts[5] = 1.0;
    const auto result = stride::predict(window, model);
    if (result.activity_id != 6 || result.scores != std::array{0., 0., 0., 0., 0., 2.}) {
        throw std::runtime_error("Incorrect dot product, intercept or UCI activity ID");
    }
    for (std::size_t k = 0; k < stride::activity_count; ++k) {
        const double expected = (k == 5 ? std::exp(2.0) : 1.0) / (5.0 + std::exp(2.0));
        const double p = result.probabilities[k];
        if (!std::isfinite(p) || std::abs(p - expected) > 1e-14) {
            throw std::runtime_error("Incorrect softmax probability");
        }
    }

    // Unshifted exp(1000) overflows. Equal highest scores must select the first ID.
    model.weights = {};
    model.intercepts = {-1000, 1000, -1000, 1000, -1000, -1000};
    const auto tied = stride::predict(window, model);
    if (tied.activity_id != 2 || tied.probabilities != std::array{0., 0.5, 0., 0.5, 0., 0.}) {
        throw std::runtime_error("Unstable softmax or incorrect tie handling");
    }

    model.intercepts.fill(-1000.0);
    const auto uniform = stride::predict(window, model);
    if (uniform.activity_id != 1 || uniform.probabilities[0] != 1.0 / 6.0) {
        throw std::runtime_error("Underflow with equal negative scores");
    }

    // The score difference can be lost when exp rounds both weights to 1.
    model.intercepts.fill(0.0);
    model.intercepts[1] = 1e-20;
    if (stride::predict(window, model).activity_id != 2) {
        throw std::runtime_error("Rounded probabilities changed the winning activity");
    }
    model.weights[0][0] = std::numeric_limits<double>::max();
    expect_invalid("overflowing score", [&] { (void)stride::predict(window, model); });
}

}  // namespace

int main() {
    test_prediction();
    const auto text = example_model();
    std::istringstream input(text);
    auto model = stride::load_model(input);
    if (model.intercepts[5] != -6 || model.weights[0][1] != 101 || model.weights[5][23] != 623) {
        std::cerr << "Incorrect classifier row or column order\n";
        return 1;
    }

    stride::Features raw{};
    raw.fill(3.0);
    raw[0] = 5.0;  // Constant training feature, exported scale is one.
    raw[23] = -1.0;
    model.scaler.scale[23] = 2.0;
    stride::Features expected{};
    expected[0] = 2.0;
    expected[23] = -2.0;
    if (stride::standardize(raw, model.scaler) != expected) {
        std::cerr << "Incorrect standardized features\n";
        return 1;
    }

    auto check_bad_model = [](const char* description, const std::string& contents) {
        std::istringstream stream(contents);
        expect_invalid(description, [&] { (void)stride::load_model(stream); });
    };
    auto changed = [&](const std::string& from, const std::string& to) {
        return std::string(text).replace(text.find(from), from.size(), to);
    };
    check_bad_model("unknown version", changed("v1", "v2"));
    check_bad_model("wrong feature order", changed("acc_x", "acc_y"));
    check_bad_model("zero scale", changed(" 3 1", " 3 0"));
    check_bad_model("negative scale", changed(" 3 1", " 3 -1"));
    check_bad_model("nonfinite mean", changed(" 3 1", " nan 1"));
    check_bad_model("duplicate activity", changed("6 -6", "5 -6"));
    check_bad_model("nonfinite weight", changed("623", "inf"));
    check_bad_model("truncated weights", text.substr(0, text.find("623")));
    check_bad_model("trailing data", text + "extra");

    model.scaler.scale[0] = 0.0;
    expect_invalid("zero divisor", [&] { (void)stride::standardize(raw, model.scaler); });
    model.scaler.scale[0] = 1.0;
    raw.back() = std::numeric_limits<double>::infinity();
    expect_invalid("nonfinite input", [&] { (void)stride::standardize(raw, model.scaler); });
}
