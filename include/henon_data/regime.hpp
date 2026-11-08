#pragma once

#include <cstdint>

#include "henon_data/analysis.hpp"

namespace henon_data
{
  enum class regime : std::uint8_t
  {
    escaped,
    regular,
    chaotic,
    pseudohyperbolic,
    hyperbolic
  };

  struct label_options
  {
    double le_zero = 1e-3;
    double beta_min = 1e-4;
  };

  // In order: escaped status -> escaped; fixed_point status -> regular; LE1 < le_zero -> regular.
  // Missing either angle -> chaotic.
  // Hyperbolic if (LE2 < -le_zero and beta1 > beta_min) or (LE2 > le_zero and beta2 > beta_min).
  // Otherwise pseudohyperbolic if LE1 + LE2 > 0 and beta2 > beta_min; otherwise chaotic.
  // le_zero = 1e-3 because the twins have LE2 = 1.3e-4 (Chaos 2022), a near-zero exponent
  // of a discrete Lorenz attractor, not a second unstable direction.
  inline regime classify(const analysis &a, const label_options &opt)
  {
    if (a.st == status::escaped)
      return regime::escaped;
    if (a.st == status::fixed_point)
      return regime::regular;
    const auto &le = a.lyapunov_exponents;
    if (le[0] < opt.le_zero)
      return regime::regular;
    if (!a.min_beta1 || !a.min_beta2)
      return regime::chaotic;
    if ((le[1] < -opt.le_zero && *a.min_beta1 > opt.beta_min) || (le[1] > opt.le_zero && *a.min_beta2 > opt.beta_min))
      return regime::hyperbolic;
    if (le[0] + le[1] > 0. && *a.min_beta2 > opt.beta_min)
      return regime::pseudohyperbolic;
    return regime::chaotic;
  }
} // namespace henon_data
