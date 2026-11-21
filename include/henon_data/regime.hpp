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

  // The twins paper is S. Gonchenko, E. Karatetskaia, A. Kazakov and V. Kruglov,
  // "Conjoined Lorenz twins - a new pseudohyperbolic attractor in three-dimensional maps and flows", Chaos 32 (2022).
  struct label_options
  {
    double le_zero = 1e-3;
    double beta_min = 1e-4;
    // The twins paper (Chaos 2022) uses the minimum angle over 1e7 steps.
    // The generator confirms only PH and hyperbolic pilot labels. Zero disables confirmation.
    // For a fixed splitting, a longer run can only lower the minimum angle. A failed angle test stays failed.
    // Exponent-based labels can change on longer runs.
    // Use at least 1e5 steps to label. At 1e4 steps, the LE2 error is about 1e-3, the size of le_zero.
    // For example, attempt 1 of Fig. 9 is hyperbolic at 1e4 steps.
    std::int64_t confirm_steps = 10'000'000;
    std::vector<double> area_margin_fractions{0.0, 0.125, 0.25}; // Fractions of the pilot rate LE1 + LE2.
    double area_margin_decide = 0.25; // Fraction whose gaps set area_drift.
    std::int64_t area_drift_min = 3;   // Minimum gap growth in steps for area_drift.
    double beta2_fall_ratio = 0.8;    // Ratio of angle sines for beta2_unresolved.
  };

  struct area_measurement
  {
    double margin;
    area_gap gap{};
  };

  struct labelled_orbit
  {
    analysis result;
    regime label;
    std::int64_t n_steps;
    std::vector<std::optional<area_measurement>> area_checks{}; // One entry per configured fraction. points_batch relies on this size.
    std::optional<bool> beta2_unresolved{}, area_drift{};
  };

  // First check for escape. Then LE1 < le_zero gives regular.
  // Hyperbolic if (LE2 < -le_zero and beta1 present and > beta_min)
  // or (LE2 > le_zero and beta2 present and > beta_min).
  // Otherwise, LE1 + LE2 > 0 and beta2 above beta_min give pseudohyperbolic. The remaining label is chaotic.
  // The twins paper (Chaos 2022) gives LE2 = 1.3e-4. le_zero = 1e-3 treats it as near zero.
  inline regime classify(const analysis &a, const label_options &opt)
  {
    if (a.orbit_status == status::escaped)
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
    enum class run_role : std::uint8_t
    {
      pilot,
      decides_label
    };
    inline bool confirmation_candidate(regime label) { return label == regime::pseudohyperbolic || label == regime::hyperbolic; }

    inline std::int64_t label_horizon(std::int64_t n_steps, const label_options &lab) { return std::max(n_steps, lab.confirm_steps); }

    inline double area_growth_rate(const analysis &a) { return a.lyapunov_exponents[0] + a.lyapunov_exponents[1]; }

    struct area_margin_setup
    {
      std::vector<double> margins;
      std::vector<std::optional<area_measurement>> checks;
    };

    inline area_margin_setup area_margins_for(const label_options &lab, std::optional<double> pilot_area_rate)
    {
      area_margin_setup setup;
      setup.checks.resize(lab.area_margin_fractions.size());
      if (pilot_area_rate)
      {
        setup.margins.reserve(lab.area_margin_fractions.size());
        for (std::size_t i = 0; i < lab.area_margin_fractions.size(); ++i)
        {
          const double fraction = lab.area_margin_fractions[i];
          if (fraction != 0. && !(*pilot_area_rate > 0.))
            continue;
          const double margin = fraction == 0. ? 0. : fraction * *pilot_area_rate;
          if (std::isfinite(margin))
          {
            setup.margins.push_back(margin);
            setup.checks[i].emplace(margin);
          }
        }
      }
      else if (!lab.area_margin_fractions.empty() && lab.area_margin_fractions.front() == 0.)
      {
        setup.margins = {0.};
        setup.checks.front().emplace(0.);
      }
      return setup;
    }

    inline void set_flags(labelled_orbit &labelled, const label_options &lab)
    {
      const auto &a = labelled.result;
      if (a.min_beta2 && a.min_beta2_prefix)
        labelled.beta2_unresolved = std::sin(*a.min_beta2) < lab.beta2_fall_ratio * std::sin(*a.min_beta2_prefix);
      const auto deciding = std::ranges::find(lab.area_margin_fractions, lab.area_margin_decide);
      if (deciding != lab.area_margin_fractions.end())
      {
        const auto &area = labelled.area_checks[static_cast<std::size_t>(deciding - lab.area_margin_fractions.begin())];
        if (area)
          labelled.area_drift = area->gap.final - area->gap.prefix >= lab.area_drift_min;
      }
    }

    inline labelled_orbit run_analysis(const henon_map &m, vec3 state, analysis_options opt, const label_options &lab, run_role role,
                                       std::optional<double> pilot_area_rate = std::nullopt)
    {
      auto [margins, area_checks] = area_margins_for(lab, pilot_area_rate);
      opt.area_margins = std::move(margins);
      auto result = analyze(m, state, opt);
      clear_unresolved_angles(result, lab);
      const auto label = classify(result, lab);
      if (result.orbit_status == status::escaped)
        std::ranges::fill(area_checks, std::nullopt);
      auto gap = result.area_gaps.begin();
      for (auto &area : area_checks)
        if (area)
          area->gap = *gap++;

      labelled_orbit labelled{std::move(result), label, opt.n_steps, std::move(area_checks)};
      if (role == run_role::decides_label && label == regime::pseudohyperbolic)
        set_flags(labelled, lab);
      return labelled;
    }
  } // namespace label_detail

  inline labelled_orbit label_orbit(const henon_map &m, vec3 state, analysis_options opt, const label_options &lab)
  {
    const auto horizon = label_detail::label_horizon(opt.n_steps, lab);
    const auto role = horizon == opt.n_steps ? label_detail::run_role::decides_label : label_detail::run_role::pilot;
    auto pilot = label_detail::run_analysis(m, state, opt, lab, role);
    if (label_detail::confirmation_candidate(pilot.label) && horizon > opt.n_steps)
    {
      opt.n_steps = horizon;
      return label_detail::run_analysis(m, state, std::move(opt), lab, label_detail::run_role::decides_label,
                                        label_detail::area_growth_rate(pilot.result));
    }
    return pilot;
  }
} // namespace henon_data
