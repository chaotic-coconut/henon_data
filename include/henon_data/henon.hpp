#pragma once

#include <limits>

#include "henon_data/utils.hpp"

namespace henon_data
{
  struct jac
  {
    double c, d;
  };

  struct henon_map
  {
    double M1 = 0., M2 = 0., A = 0., B = std::numeric_limits<double>::quiet_NaN(), p = 0., q = 0., r = 0.;

    constexpr vec3 step(const vec3 &v) const
    {
      return {v[1], v[2], M1 + B * v[0] + M2 * v[1] + A * v[2] + p * v[2] * v[2] + q * v[1] * v[1] * v[2] + r * v[2] * v[2] * v[2]};
    }
    constexpr vec3 step_inverse(const vec3 &v) const
    {
      return {(v[2] - M1 - M2 * v[0] - A * v[1] - p * v[1] * v[1] - q * v[0] * v[0] * v[1] - r * v[1] * v[1] * v[1]) / B, v[0], v[1]};
    }
    constexpr jac jacobian(const vec3 &v) const
    {
      return {M2 + 2 * q * v[1] * v[2], A + 2 * p * v[2] + q * v[1] * v[1] + 3 * r * v[2] * v[2]};
    }
    constexpr vec3 apply_J(const jac &j, const vec3 &v) const { return {v[1], v[2], B * v[0] + j.c * v[1] + j.d * v[2]}; }
    constexpr vec3 apply_Jinv(const jac &j, const vec3 &v) const { return {(v[2] - j.c * v[0] - j.d * v[1]) / B, v[0], v[1]}; }
    constexpr vec3 apply_JT(const jac &j, const vec3 &v) const { return {B * v[2], v[0] + j.c * v[2], v[1] + j.d * v[2]}; }
    constexpr vec3 apply_JinvT(const jac &j, const vec3 &v) const
    {
      const double s = v[0] / B;
      return {v[1] - j.c * s, v[2] - j.d * s, s};
    }
  };

  constexpr henon_map quadratic(double M1, double M2, double B = .7) { return {.M1 = M1, .M2 = M2, .B = B, .p = -1.}; }

  constexpr henon_map cubic(double A, double C, double B = .7) { return {.M2 = C, .A = A, .B = B, .q = -1.5, .r = 2}; }

} // namespace henon_data
