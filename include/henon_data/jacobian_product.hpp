#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numbers>

#include "henon_data/utils.hpp"

namespace henon_data::analysis_detail
{
  // L counts the Jacobian factors. P = J_L ... J_1 and Q = J_L^(-T) ... J_1^(-T) = P^(-T).
  // Store both products as rows.
  // Each product uses at most nine multiply-adds per step. J copies two rows and updates the last row.
  // J^(-T) reuses one scaled row. Power-of-two scaling is exact while the entries remain representable.
  // Order the singular values as s1 >= s2 >= s3.
  // Then s1 = ||P||, s3 = 1 / ||Q||, and s2 = abs(B)^L / (s1 s3).
  // Uniform exponential growth of s2 / s3 with L characterizes domination. See Bochi and Gourmelon, Math. Z. 263 (2009).
  class jacobian_product
  {
  public:
    using matrix = std::array<vec3, 3>;

    // The unscaled product is 2^exponent * value.
    struct scaled_product
    {
      matrix value{vec3{1., 0., 0.}, vec3{0., 1., 0.}, vec3{0., 0., 1.}};
      std::int64_t exponent = 0;
    };

    explicit jacobian_product(double B) : B_(B), inverse_B_(1. / B), log_abs_B_(std::log(std::abs(B))) {}

    void push(double c, double d)
    {
      const auto &p = p_.value;
      const auto &q = q_.value;
      vec3 last_p, first_q, second_q, last_q;
      for (std::size_t col = 0; col < 3; ++col)
      {
        last_p[col] = B_ * p[0][col] + c * p[1][col] + d * p[2][col];
        last_q[col] = inverse_B_ * q[0][col];
        first_q[col] = q[1][col] - c * last_q[col];
        second_q[col] = q[2][col] - d * last_q[col];
      }
      p_.value = {p[1], p[2], last_p};
      q_.value = {first_q, second_q, last_q};
      rescale(p_);
      rescale(q_);
      ++steps_;
    }

    std::int64_t size() const { return steps_; }
    const scaled_product &p() const { return p_; }
    const scaled_product &q() const { return q_; }

    void reset()
    {
      p_ = {};
      q_ = {};
      steps_ = 0;
    }

    std::array<double, 3> log_singular_values() const
    {
      const double log_s1 = log_norm(p_.value) + p_.exponent * std::numbers::ln2;
      // The largest singular value of the inverse transpose is the reciprocal of s3.
      const double log_s3 = -(log_norm(q_.value) + q_.exponent * std::numbers::ln2);
      const double log_s2 = steps_ * log_abs_B_ - log_s1 - log_s3;
      return {log_s1, log_s2, log_s3};
    }

    double gap() const
    {
      const auto logs = log_singular_values();
      const double delta = logs[1] - logs[2];
      // The gap is nonnegative because s2 >= s3. Gaps below about 1e-7 carry rounding error.
      return delta < 0. ? 0. : delta;
    }

  private:
    static void rescale(scaled_product &product)
    {
      double largest = 0.;
      for (const auto &row : product.value)
        for (double x : row)
          largest = std::max(largest, std::abs(x));
      if (largest < 0x1p-16 || largest > 0x1p16)
      {
        const int power = std::ilogb(largest);
        // Widen before negation because ilogb(0) can return the minimum int.
        const int inverse_power = static_cast<int>(-static_cast<std::int64_t>(power));
        for (auto &row : product.value)
          for (double &x : row)
            x = std::scalbn(x, inverse_power);
        product.exponent += power;
      }
    }

    static double log_norm(const matrix &m)
    {
      const double g00 = dot(m[0], m[0]), g11 = dot(m[1], m[1]), g22 = dot(m[2], m[2]);
      const double g01 = dot(m[0], m[1]), g02 = dot(m[0], m[2]), g12 = dot(m[1], m[2]);
      const double off_diagonal_squared = g01 * g01 + g02 * g02 + g12 * g12;
      if (off_diagonal_squared == 0.)
        return 0.5 * std::log(std::max({g00, g11, g22}));

      // Center and scale the 3 by 3 symmetric Gram matrix for the trigonometric formula (Smith, 1961).
      const double mean = (g00 + g11 + g22) / 3.;
      const double centered_g00 = g00 - mean, centered_g11 = g11 - mean, centered_g22 = g22 - mean;
      const double scale = std::sqrt(
          (centered_g00 * centered_g00 + centered_g11 * centered_g11 + centered_g22 * centered_g22 + 2. * off_diagonal_squared) / 6.);
      const double h00 = centered_g00 / scale, h11 = centered_g11 / scale, h22 = centered_g22 / scale;
      const double h01 = g01 / scale, h02 = g02 / scale, h12 = g12 / scale;
      const double determinant = h00 * (h11 * h22 - h12 * h12) - h01 * (h01 * h22 - h02 * h12) + h02 * (h01 * h12 - h11 * h02);
      const double angle = std::acos(std::clamp(0.5 * determinant, -1., 1.)) / 3.;
      return 0.5 * std::log(mean + 2. * scale * std::cos(angle));
    }

    double B_, inverse_B_, log_abs_B_;
    scaled_product p_, q_;
    std::int64_t steps_ = 0;
  };
} // namespace henon_data::analysis_detail
