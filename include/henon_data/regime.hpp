#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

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
    std::vector<double> area_margins{0.0, 0.125, 0.25};
    double area_margin_decide = 0.25;
    std::int64_t area_drift_min = 3;
    double beta2_fall_ratio = 0.8;
  };

  struct area_measurement
  {
    double epsilon;
    area_gap gap{};
  };

  struct labelled_orbit
  {
    analysis result;
    regime label;
    std::int64_t n_steps;
    std::vector<std::optional<area_measurement>> area_checks{}; // indexed by the configured fractions
    std::optional<bool> beta2_unresolved{}, area_drift{};
  };

  // In order: escaped status -> escaped; LE1 < le_zero -> regular.
  // Hyperbolic if (LE2 < -le_zero and beta1 present and > beta_min)
  // or (LE2 > le_zero and beta2 present and > beta_min).
  // Otherwise pseudohyperbolic if LE1 + LE2 > 0 and beta2 present and > beta_min; otherwise chaotic.
  // le_zero = 1e-3 because the twins have LE2 = 1.3e-4 (Chaos 2022), a near-zero exponent
  // of a discrete Lorenz attractor, not a second unstable direction.
  inline regime classify(const analysis &a, const label_options &opt)
  {
    if (a.st == status::escaped)
      return regime::escaped;
    const auto &le = a.lyapunov_exponents;
    if (le[0] < opt.le_zero)
      return regime::regular;
    if ((le[1] < -opt.le_zero && a.min_beta1 && *a.min_beta1 > opt.beta_min) ||
        (le[1] > opt.le_zero && a.min_beta2 && *a.min_beta2 > opt.beta_min))
      return regime::hyperbolic;
    if (le[0] + le[1] > 0. && a.min_beta2 && *a.min_beta2 > opt.beta_min)
      return regime::pseudohyperbolic;
    return regime::chaotic;
  }
  inline void clear_unresolved_angles(analysis &a, const label_options &lab)
  {
    const auto &le = a.lyapunov_exponents;
    if (le[0] - le[1] <= lab.le_zero)
    {
      a.min_beta1.reset();
      a.beta1_histogram.reset();
    }
    if (le[1] - le[2] <= lab.le_zero)
    {
      a.min_beta2.reset();
      a.min_beta2_prefix.reset();
      a.beta2_histogram.reset();
    }
  }

  namespace label_detail
  {
    inline bool confirmation_candidate(regime label) { return label == regime::pseudohyperbolic || label == regime::hyperbolic; }

    inline std::int64_t label_horizon(std::int64_t n_steps, const label_options &lab) { return std::max(n_steps, lab.confirm_steps); }

    inline double mean_area(const analysis &a) { return a.lyapunov_exponents[0] + a.lyapunov_exponents[1]; }

    inline labelled_orbit run_analysis(const henon_map &m, vec3 s, analysis_options opt, const label_options &lab, bool decides_label,
                                       std::optional<double> initial_mean = std::nullopt)
    {
      std::vector<std::optional<area_measurement>> area_checks;
      opt.area_margins.clear();
      if (initial_mean)
      {
        opt.area_margins.reserve(lab.area_margins.size());
        area_checks.resize(lab.area_margins.size());
        for (std::size_t i = 0; i < lab.area_margins.size(); ++i)
        {
          const double fraction = lab.area_margins[i];
          if (fraction != 0. && !(*initial_mean > 0.))
            continue;
          const double epsilon = fraction == 0. ? 0. : fraction * *initial_mean;
          if (std::isfinite(epsilon))
          {
            opt.area_margins.push_back(epsilon);
            area_checks[i].emplace(epsilon);
          }
        }
      }
      else if (!lab.area_margins.empty() && lab.area_margins.front() == 0.)
      {
        opt.area_margins = {0.};
        area_checks.emplace_back(area_measurement{0.});
      }

      auto result = analyze(m, s, opt);
      clear_unresolved_angles(result, lab);
      const auto label = classify(result, lab);
      if (result.st == status::escaped)
        area_checks.clear();
      auto gap = result.area_gaps.begin();
      for (auto &area : area_checks)
        if (area)
          area->gap = *gap++;

      labelled_orbit labelled{std::move(result), label, opt.n_steps, std::move(area_checks)};
      if (decides_label && label == regime::pseudohyperbolic)
      {
        const auto &a = labelled.result;
        if (a.min_beta2 && a.min_beta2_prefix)
          labelled.beta2_unresolved = std::sin(*a.min_beta2) < lab.beta2_fall_ratio * std::sin(*a.min_beta2_prefix);
        const auto deciding = std::ranges::find(lab.area_margins, lab.area_margin_decide);
        const auto index = static_cast<std::size_t>(deciding - lab.area_margins.begin());
        if (index < labelled.area_checks.size())
        {
          const auto &area = labelled.area_checks[index];
          if (area)
            labelled.area_drift = area->gap.final - area->gap.prefix >= lab.area_drift_min;
        }
      }
      return labelled;
    }
  } // namespace label_detail

  inline labelled_orbit label_orbit(const henon_map &m, vec3 s, analysis_options opt, const label_options &lab)
  {
    const auto horizon = label_detail::label_horizon(opt.n_steps, lab);
    auto initial = label_detail::run_analysis(m, s, opt, lab, horizon == opt.n_steps);
    if (label_detail::confirmation_candidate(initial.label) && horizon > opt.n_steps)
    {
      opt.n_steps = horizon;
      return label_detail::run_analysis(m, s, std::move(opt), lab, true, label_detail::mean_area(initial.result));
    }
    return initial;
  }
} // namespace henon_data
