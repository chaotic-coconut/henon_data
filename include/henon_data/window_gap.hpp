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
  class window_gap
  {
  public:
    using matrix = std::array<vec3, 3>;

    struct scaled_product
    {
      matrix value{vec3{1., 0., 0.}, vec3{0., 1., 0.}, vec3{0., 0., 1.}};
      std::int64_t exponent = 0;
    };

    explicit window_gap(double B) : B_(B), inverse_B_(1. / B), log_abs_B_(std::log(std::abs(B))) {}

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

  private:
    static void rescale(scaled_product &product)
    {
      double largest = 0.;
      for (const auto &row : product.value)
        for (double x : row)
          largest = std::max(largest, std::abs(x));
      if ((largest < 0x1p-16 || largest > 0x1p16) && largest > 0. && std::isfinite(largest))
      {
        const int power = std::ilogb(largest);
        for (auto &row : product.value)
          for (double &x : row)
            x = std::scalbn(x, -power);
        product.exponent += power;
      }
    }

    static double log_norm(const matrix &m)
    {
      const double a = dot(m[0], m[0]), b = dot(m[1], m[1]), c = dot(m[2], m[2]);
      const double u = dot(m[0], m[1]), v = dot(m[0], m[2]), w = dot(m[1], m[2]);
      const double off_diagonal_squared = u * u + v * v + w * w;
      if (off_diagonal_squared == 0.)
        return 0.5 * std::log(std::max({a, b, c}));

      // Centering and scaling the Gram matrix lets us solve its cubic with the cosine triple-angle identity.
      const double mean = (a + b + c) / 3.;
      const double x = a - mean, y = b - mean, z = c - mean;
      const double scale = std::sqrt((x * x + y * y + z * z + 2. * off_diagonal_squared) / 6.);
      const double A = x / scale, B = y / scale, C = z / scale;
      const double U = u / scale, V = v / scale, W = w / scale;
      const double determinant = A * (B * C - W * W) - U * (U * C - V * W) + V * (U * W - B * V);
      const double angle = std::acos(std::clamp(0.5 * determinant, -1., 1.)) / 3.;
      return 0.5 * std::log(mean + 2. * scale * std::cos(angle));
    }

    double B_, inverse_B_, log_abs_B_;
    scaled_product p_, q_;
    std::int64_t steps_ = 0;
  };
} // namespace henon_data::analysis_detail
