#pragma once

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>

#include "henon_data/utils.hpp"

namespace henon_data
{
  enum class map_family : std::uint8_t
  {
    quadratic = 0,
    cubic = 1
  };

  // J = [[0, 1, 0], [0, 0, 1], [B, c, d]]. Only c and d depend on the state, so jac stores only them.
  // c = derivative of z' with respect to y. d = derivative of z' with respect to z.
  // det J = B.
  struct jac
  {
    double c, d;
  };

  // x' = y, y' = z, z' = M1 + B x + M2 y + A z + p z^2 + q y^2 z + r z^3.
  struct henon_map
  {
    // The factories set B. NaN marks a map without a valid B.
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
    // J^(-1) = [[-c/B, -d/B, 1/B], [1, 0, 0], [0, 1, 0]] and J^(-T) = [[-c/B, 1, 0], [-d/B, 0, 1], [1/B, 0, 0]].
    // J maps a tangent vector at x to the tangent vector at f(x). J^(-1) maps it back.
    // J^(-T) is the adjoint (dual) system: (J^(-T) w) . (J v) = w . v for all v and w.
    // So if w is normal to a plane V of tangent vectors at x, J^(-T) w is normal to the image plane J V at f(x).
    // J^T maps such a normal back. For a unit normal n, |B| ||J^(-T) n|| is the area factor from V to J V.
    // The analysis uses J for e_u and J^(-T) for n_cu (V = E^cu) forward, and J^(-1) for e_ss and J^T for n_cs
    // (V = E^cs) backward.
    constexpr vec3 apply_J(const jac &j, const vec3 &v) const { return {v[1], v[2], B * v[0] + j.c * v[1] + j.d * v[2]}; }
    constexpr vec3 apply_Jinv(const jac &j, const vec3 &v) const { return {(v[2] - j.c * v[0] - j.d * v[1]) / B, v[0], v[1]}; }
    constexpr vec3 apply_JT(const jac &j, const vec3 &v) const { return {B * v[2], v[0] + j.c * v[2], v[1] + j.d * v[2]}; }
    constexpr vec3 apply_JinvT(const jac &j, const vec3 &v) const
    {
      const double s = v[0] / B;
      return {v[1] - j.c * s, v[2] - j.d * s, s};
    }
  };

  // p = -1 gives z' = M1 + B x + M2 y - z^2.
  constexpr henon_map quadratic(double M1, double M2, double B = .7) { return {.M1 = M1, .M2 = M2, .B = B, .p = -1.}; }

  // kappa is the coefficient in the quadratic fixed-point equation z^2 - kappa z - M1 = 0.
  constexpr double quadratic_kappa(const henon_map &m) { return m.B + m.M2 - 1.; }

  // The fixed points (z, z, z) of the quadratic family solve z^2 - kappa z - M1 = 0. Their multipliers solve
  // lambda^3 + 2 z lambda^2 - M2 lambda - B = 0. The start box uses the larger root z+.
  // At almost all PH pixels of the B survey, z+ is a saddle with one multiplier below -1 (after a period doubling).
  // The attractors of interest contain this saddle and its unstable manifold. Elsewhere z+ can have two unstable
  // multipliers. At the smaller root z-, at least one multiplier is above +1.
  inline std::optional<double> quadratic_fixed_point(const henon_map &m)
  {
    const double kappa = quadratic_kappa(m);
    const double discriminant = kappa * kappa + 4. * m.M1;
    if (discriminant >= 0.)
      return (kappa + std::sqrt(discriminant)) / 2.;
    return std::nullopt;
  }

  // z' = B x + C y + A z - 1.5 y^2 z + 2 z^3. The linear y coefficient C uses M2 and contributes to c.
  // S. Gonchenko, E. Karatetskaia, A. Kazakov and V. Kruglov, "Conjoined Lorenz twins -
  // a new pseudohyperbolic attractor in three-dimensional maps and flows", Chaos 32 (2022).
  constexpr henon_map cubic(double A, double C, double B = .7) { return {.M2 = C, .A = A, .B = B, .q = -1.5, .r = 2}; }

} // namespace henon_data
