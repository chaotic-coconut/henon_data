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
  // The stored regime column uses 0 for escaped through 4 for hyperbolic.
  // A change to this order breaks compatibility with stored runs.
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
    // Threshold in natural log units per step. An exponent with a smaller magnitude counts as zero.
    // The regular and hyperbolic tests use it. An angle needs an exponent gap above it.
    // At 1e4 steps, the LE2 error is about 1e-3, the size of le_zero. So label with at least 1e5 steps.
    double le_zero = 1e-3;
    // The transversality tests use this angle threshold in radians.
    double beta_min = 1e-4;

    // Measured steps of the confirmation. The confirmation runs only if confirm_steps > n_steps.
    // The default follows the twins paper (Chaos 2022), which uses the minimum angle over 1e7 steps.
    // Short runs can miss tangencies. Attempt 1 of Fig. 9 passes the PH test at 1e5 steps.
    // At 1e6 steps, its beta2 falls below beta_min, and the label becomes chaotic.
    std::int64_t confirm_steps = 10'000'000;

    std::int64_t area_rate_window = 500;
    double area_rate_min = 1e-3;
    std::int64_t area_long_window = 1000;
    double area_keep_ratio = 0.75;
    double beta2_fall_ratio = 0.8;   // Threshold for the ratio of full-run to prefix beta2 sines.
  };

  enum class area_screen : std::uint8_t
  {
    clear,
    unresolved,
    long_contraction
  };

  struct labelled_orbit
  {
    analysis result;
    regime label;
    // Measurement length in steps for the stored pilot or confirmation.
    std::int64_t n_steps;
    // Only the PH rule at the label horizon makes these checks applicable.
    std::optional<bool> beta2_unresolved;
    std::optional<henon_data::area_screen> area_screen;
  };

  namespace label_detail
  {
    // Resolve an angle between two Oseledets subspaces only when its exponent gap exceeds le_zero.
    // beta1 compares E^u and E^cs and needs LE1 - LE2 > le_zero. beta2 compares E^ss and E^cu and needs LE2 - LE3 > le_zero.
    inline bool beta1_resolved(const analysis &result, double le_zero)
    {
      const auto &le = result.lyapunov_exponents;
      return le[0] - le[1] > le_zero;
    }

    inline bool beta2_resolved(const analysis &result, double le_zero)
    {
      const auto &le = result.lyapunov_exponents;
      return le[1] - le[2] > le_zero;
    }
  } // namespace label_detail

  // Rules in priority order:
  //   escaped      the orbit escaped
  //   regular      LE1 < le_zero
  //   PH           LE1 + LE2 > 0, LE3 < 0 and beta2 > beta_min
  //   hyperbolic   LE2 < -le_zero and beta1 > beta_min, the index-1 signature
  //   chaotic      none of the above
  // A missing or unresolved angle fails its test.
  // The PH rule covers an index-2 signature (LE2 > le_zero, beta2 > beta_min) with LE3 < 0.
  // The hyperbolic rule gives necessary conditions for one unstable direction, not a proof.
  inline regime classify(const analysis &result, const label_options &label_settings)
  {
    if (result.orbit_status == status::escaped)
      return regime::escaped;
    const auto &le = result.lyapunov_exponents;
    if (le[0] < label_settings.le_zero)
      return regime::regular;
    // For abs(B) < 1, LE1 + LE2 > 0 already gives LE3 < 0. The test guards direct calls with other B.
    if (le[0] + le[1] > 0. && le[2] < 0. && result.min_beta2 && label_detail::beta2_resolved(result, label_settings.le_zero) &&
        *result.min_beta2 > label_settings.beta_min)
      return regime::pseudohyperbolic;
    if (le[1] < -label_settings.le_zero && result.min_beta1 && label_detail::beta1_resolved(result, label_settings.le_zero) &&
        *result.min_beta1 > label_settings.beta_min)
      return regime::hyperbolic;
    return regime::chaotic;
  }

  // Clear each unresolved angle and its histogram. For beta2, also clear the prefix minimum.
  inline void clear_unresolved_angles(analysis &result, const label_options &label_settings)
  {
    if (!label_detail::beta1_resolved(result, label_settings.le_zero))
    {
      result.min_beta1.reset();
      result.beta1_histogram.reset();
    }
    if (!label_detail::beta2_resolved(result, label_settings.le_zero))
    {
      result.min_beta2.reset();
      result.min_beta2_prefix.reset();
      result.beta2_histogram.reset();
    }
  }

  namespace label_detail
  {
    // The role controls only the flags.
    // The pilot role also covers henon_point requests at lengths other than the label horizon H.
    enum class run_role : std::uint8_t
    {
      pilot,
      decides_label
    };

    // Only PH and hyperbolic pilot labels get a confirmation run. Both need an angle minimum above beta_min.
    // For a fixed splitting, a longer run can only lower that minimum. So the confirmation can reject these labels.
    // Exponent estimates also change with run length.
    inline bool confirmation_candidate(regime label) { return label == regime::pseudohyperbolic || label == regime::hyperbolic; }

    // The label horizon H is the target length in measured steps.
    // If the pilot reaches H, its result supplies the final label.
    inline std::int64_t label_horizon(std::int64_t n_steps, const label_options &label_settings)
    {
      return std::max(n_steps, label_settings.confirm_steps);
    }

    inline void set_flags(labelled_orbit &labelled, const analysis_options &opt, const label_options &label_settings)
    {
      const auto &result = labelled.result;
      if (result.min_beta2 && result.min_beta2_prefix)
        labelled.beta2_unresolved = std::sin(*result.min_beta2) < label_settings.beta2_fall_ratio * std::sin(*result.min_beta2_prefix);

      labelled.area_screen = area_screen::unresolved;
      const auto index = [&opt](std::int64_t length)
      { return static_cast<std::size_t>(std::ranges::find(opt.area_windows, length) - opt.area_windows.begin()); };
      const auto long_index = index(label_settings.area_long_window);
      if (long_index >= result.area_final.windows.size())
        return;
      const auto &long_final = result.area_final.windows[long_index];
      if (long_final.nonpositive > 0)
      {
        labelled.area_screen = area_screen::long_contraction;
        return;
      }

      const auto rate_index = index(label_settings.area_rate_window);
      if (rate_index < result.area_final.windows.size() && long_index < result.area_prefix.windows.size() &&
          result.area_final.windows[rate_index].min_rate >= label_settings.area_rate_min &&
          long_final.min_rate >= label_settings.area_keep_ratio * result.area_prefix.windows[long_index].min_rate)
        labelled.area_screen = area_screen::clear;
    }

    inline labelled_orbit run_analysis(const henon_map &m, vec3 state, const analysis_options &opt, const label_options &label_settings,
                                       run_role role)
    {
      auto result = analyze(m, state, opt);
      clear_unresolved_angles(result, label_settings);
      const auto label = classify(result, label_settings);
      labelled_orbit labelled{std::move(result), label, opt.n_steps, {}, {}};
      if (role == run_role::decides_label && label == regime::pseudohyperbolic)
      {
        set_flags(labelled, opt, label_settings);
        if (labelled.area_screen != area_screen::clear || labelled.beta2_unresolved.value_or(true))
          labelled.label = regime::chaotic;
      }
      return labelled;
    }
  } // namespace label_detail

  // The pilot runs for n_steps measured steps.
  // If the pilot label qualifies and H > n_steps, confirmation runs for H steps from the same start.
  // Its result replaces the pilot result.
  inline labelled_orbit label_orbit(const henon_map &m, vec3 state, analysis_options opt, const label_options &label_settings)
  {
    const auto horizon = label_detail::label_horizon(opt.n_steps, label_settings);
    const auto role = horizon == opt.n_steps ? label_detail::run_role::decides_label : label_detail::run_role::pilot;
    auto pilot = label_detail::run_analysis(m, state, opt, label_settings, role);
    if (label_detail::confirmation_candidate(pilot.label) && horizon > opt.n_steps)
    {
      opt.n_steps = horizon;
      return label_detail::run_analysis(m, state, opt, label_settings, label_detail::run_role::decides_label);
    }
    return pilot;
  }
} // namespace henon_data
