#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numbers>

#include "henon_data/utils.hpp"

namespace henon_data::analysis_detail
{
  // L counts the Jacobian factors. P = J_L ... J_1 and Q = J_L^(-T) ... J_1^(-T) = P^(-T).
  // Order the singular values of P as s1 >= s2 >= s3. Then s1 = ||P|| and s3 = 1 / ||Q||.
  // det P = B^L, so s2 = abs(B)^L / (s1 s3).
  // Domination is equivalent to uniform exponential growth of s2 / s3 with L. See Bochi and Gourmelon, Math. Z. 263 (2009).
  //
  // Q is a separate product because P loses s3 to rounding when s1 / s3 > 1 / epsilon. Inversion of P cannot recover s3.
  // ||Q|| is a largest singular value. Rounding changes it by at most the norm of the rounding error,
  // so the direct product keeps s3.
  //
  // m[i][j] is row i, column j. The updates use the row structure of J, with at most nine multiply-adds per step:
  //   J P:      the new rows 0 and 1 are rows 1 and 2 of P. The new last row is B row 0 + c row 1 + d row 2.
  //   J^(-T) Q: the new last row r is row 0 of Q divided by B. The new rows 0 and 1 are row 1 - c r and row 2 - d r.
  // The rescale multiplies by a power of two and keeps the exponent separately. This changes only the
  // floating-point exponent and adds no rounding error, unless an entry becomes subnormal.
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

    std::int64_t steps() const { return steps_; }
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
      // For small log singular values, the gap has absolute rounding error near 1e-15
      // For s2 = s3, the log calculation can round below zero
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
        // P and Q are never zero because det P = B^L. The 64-bit negation only avoids undefined behavior for ilogb(0).
        // For an input of 0, ilogb returns INT_MIN here. In C++, −INT_MIN overflows an int.
        // But this case cannot happen. The matrix is zero only if all its entries are zero, and det P = B^L with |B| >= 1e-6.
        const int inverse_power = static_cast<int>(-static_cast<std::int64_t>(power));
        for (auto &row : product.value)
          for (double &x : row)
            x = std::scalbn(x, inverse_power);
        product.exponent += power;
      }
    }

    static void jacobi_rotate(double &gii, double &gjj, double &gij, double &gik, double &gjk)
    {
      if (gij == 0.)
        return;
      const double half_difference = 0.5 * (gjj - gii);
      // Product scaling bounds the sum of squares. Use hypot when the sum underflows.
      const double squared_length = half_difference * half_difference + gij * gij;
      const double length = std::isnormal(squared_length) ? std::sqrt(squared_length) : std::hypot(half_difference, gij);
      const double tangent = gij / (half_difference + std::copysign(length, half_difference));
      const double cosine = 1. / std::sqrt(1. + tangent * tangent);
      const double sine = tangent * cosine;
      const double shift = tangent * gij;
      gii -= shift;
      gjj += shift;
      gij = 0.;
      const double next_gik = cosine * gik - sine * gjk;
      gjk = sine * gik + cosine * gjk;
      gik = next_gik;
    }

    static double log_norm(const matrix &m)
    {
      double g00 = dot(m[0], m[0]), g11 = dot(m[1], m[1]), g22 = dot(m[2], m[2]);
      double g01 = dot(m[0], m[1]), g02 = dot(m[0], m[2]), g12 = dot(m[1], m[2]);
      constexpr double eps = std::numeric_limits<double>::epsilon();

      // Jacobi rotations give lambda_max with relative error near machine precision, even for repeated eigenvalues.
      for (int sweep = 0; sweep < 8; ++sweep)
      {
        const double off_diagonal_squared = 2. * (g01 * g01 + g02 * g02 + g12 * g12);
        const double diagonal_squared = g00 * g00 + g11 * g11 + g22 * g22;
        if (off_diagonal_squared < eps * eps * diagonal_squared)
          break;
        jacobi_rotate(g00, g11, g01, g02, g12);
        jacobi_rotate(g00, g22, g02, g01, g12);
        jacobi_rotate(g11, g22, g12, g01, g02);
      }
      return 0.5 * std::log(std::max({g00, g11, g22}));
    }

    double B_, inverse_B_, log_abs_B_;
    scaled_product p_, q_;
    std::int64_t steps_ = 0;
  };
} // namespace henon_data::analysis_detail
