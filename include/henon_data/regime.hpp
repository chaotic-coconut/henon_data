#pragma once

#include <cstdint>
#include <utility>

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
    // The paper's criterion takes the minimum angle over 1e7 iterations. A minimum only decreases
    // with orbit length, so regular and chaotic labels from a shorter run are final, while
    // pseudohyperbolic and hyperbolic labels are provisional. 0 turns the confirmation off.
    // Do not label from runs shorter than 1e5 steps: the statistical error of LE2 at 1e4 steps is about 1e-3,
    // the size of le_zero (the Fig. 9 twins, attempt 1, get the label hyperbolic at 1e4 steps).
    std::int64_t confirm_steps = 10'000'000;
  };

  struct labelled_orbit
  {
    analysis result;
    regime label;
    std::int64_t n_steps;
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
  inline labelled_orbit label_orbit(const henon_map &m, vec3 s, analysis_options opt, const label_options &lab)
  {
    auto result = analyze(m, s, opt);
    auto label = classify(result, lab);
    if ((label == regime::pseudohyperbolic || label == regime::hyperbolic) && lab.confirm_steps > opt.n_steps)
    {
      opt.n_steps = lab.confirm_steps;
      result = analyze(m, s, opt);
      label = classify(result, lab);
    }
    return {std::move(result), label, opt.n_steps};
  }
} // namespace henon_data
