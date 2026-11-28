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

    // Fractions of LE1 + LE2 from the pilot. In the generator, positive fractions need confirmation.
    // Positive fractions also need a positive pilot area rate.
    std::vector<double> area_margin_fractions{0.0, 0.125, 0.25};
    double area_margin_decide = 0.25; // Fraction whose record gaps set area_drift.
    // Period-two variation can grow a record gap by one or two steps. The default of 3 ignores it.
    std::int64_t area_drift_min = 3; // Minimum record gap growth in steps for area_drift.
    double beta2_fall_ratio = 0.8;   // Threshold for the ratio of full-run to prefix beta2 sines.
  };

  struct area_measurement
  {
    // The absolute log-area margin per step equals the fraction times the pilot area rate.
    // The zero fraction always gives a zero margin.
    double margin;
    // gap.prefix and gap.final give the longest record gaps at the prefix and full run, in steps.
    area_gap gap{};
  };

  struct labelled_orbit
  {
    analysis result;
    regime label;
    // Measurement length in steps for the stored pilot or confirmation.
    std::int64_t n_steps;
    std::vector<std::optional<area_measurement>> area_checks{}; // One entry per configured fraction. points_batch relies on this size.
    // A run can set flags only when it decides the label and passes the PH rule.
    // The run keeps PH only if both flags are false. Otherwise it assigns chaotic.
    std::optional<bool> beta2_unresolved{}, area_drift{};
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

    // Estimate the mean log-area growth in E^cu per step from LE1 + LE2.
    inline double area_growth_rate(const analysis &result) { return result.lyapunov_exponents[0] + result.lyapunov_exponents[1]; }

    struct area_margin_setup
    {
      // analyze() takes a compact list of margins.
      std::vector<double> margins;
      // Each configured fraction has one output slot. The populated slots follow the order of margins.
      // An empty slot marks a skipped check.
      std::vector<std::optional<area_measurement>> checks;
    };

    // Convert each usable fraction to a log-area margin per step.
    // The record gap uses log-area gain minus the margin at each step.
    inline area_margin_setup area_margins_for(const label_options &label_settings, std::optional<double> pilot_area_rate)
    {
      area_margin_setup setup;
      setup.checks.resize(label_settings.area_margin_fractions.size());
      if (pilot_area_rate)
      {
        setup.margins.reserve(label_settings.area_margin_fractions.size());
        for (std::size_t i = 0; i < label_settings.area_margin_fractions.size(); ++i)
        {
          const double fraction = label_settings.area_margin_fractions[i];
          // Positive fractions require positive area growth in the pilot.
          if (fraction != 0. && !(*pilot_area_rate > 0.))
            continue;
          // Zero tracks records in the raw log area, regardless of the pilot rate.
          const double margin = fraction == 0. ? 0. : fraction * *pilot_area_rate;
          if (std::isfinite(margin))
          {
            setup.margins.push_back(margin);
            setup.checks[i].emplace(margin);
          }
        }
      }

      // Before a pilot rate is available, use the zero-margin check if configured.
      // The config requires ascending fractions, so a configured zero comes first.
      else if (!label_settings.area_margin_fractions.empty() && label_settings.area_margin_fractions.front() == 0.)
      {
        setup.margins = {0.};
        setup.checks.front().emplace(0.);
      }
      return setup;
    }

    // Compare the prefix with the full run.
    // Each flag starts null and stays null when its inputs are missing.
    inline void set_flags(labelled_orbit &labelled, const label_options &label_settings)
    {
      const auto &result = labelled.result;
      if (result.min_beta2 && result.min_beta2_prefix)
        labelled.beta2_unresolved = std::sin(*result.min_beta2) < label_settings.beta2_fall_ratio * std::sin(*result.min_beta2_prefix);

      // Each fraction has a slot at the same index in area_checks, even when the check has no margin.
      const auto deciding_fraction = std::ranges::find(label_settings.area_margin_fractions, label_settings.area_margin_decide);
      if (deciding_fraction != label_settings.area_margin_fractions.end())
      {
        const auto &check =
            labelled.area_checks[static_cast<std::size_t>(deciding_fraction - label_settings.area_margin_fractions.begin())];
        if (check)
          labelled.area_drift = check->gap.final - check->gap.prefix >= label_settings.area_drift_min;
      }
    }

    // Set the margins, call analyze(), and clear unresolved angles before assigning the label.
    // Put the record gaps in their fraction slots. An escaped orbit has no record gaps.
    // Apply the uniformity checks only when the run decides the label and passes the PH rule.
    inline labelled_orbit run_analysis(const henon_map &m, vec3 state, analysis_options opt, const label_options &label_settings,
                                       run_role role, std::optional<double> pilot_area_rate = std::nullopt)
    {
      auto [margins, area_checks] = area_margins_for(label_settings, pilot_area_rate);
      opt.area_margins = std::move(margins);
      auto result = analyze(m, state, opt);
      clear_unresolved_angles(result, label_settings);
      const auto label = classify(result, label_settings);
      if (result.orbit_status == status::escaped)
        std::ranges::fill(area_checks, std::nullopt);
      auto gap = result.area_gaps.begin();
      for (auto &check : area_checks)
        if (check)
          check->gap = *gap++;

      labelled_orbit labelled{std::move(result), label, opt.n_steps, std::move(area_checks)};
      if (role == run_role::decides_label && label == regime::pseudohyperbolic)
      {
        set_flags(labelled, label_settings);
        // A null flag means the check did not run and cannot pass.
        if (labelled.area_drift.value_or(true) || labelled.beta2_unresolved.value_or(true))
          labelled.label = regime::chaotic;
      }
      return labelled;
    }
  } // namespace label_detail

  // The pilot runs for n_steps measured steps.
  // If the pilot label qualifies and H > n_steps, confirmation runs for H steps from the same start.
  // Confirmation uses the pilot area rate for its margins. Its result replaces the pilot result.
  inline labelled_orbit label_orbit(const henon_map &m, vec3 state, analysis_options opt, const label_options &label_settings)
  {
    const auto horizon = label_detail::label_horizon(opt.n_steps, label_settings);
    const auto role = horizon == opt.n_steps ? label_detail::run_role::decides_label : label_detail::run_role::pilot;
    auto pilot = label_detail::run_analysis(m, state, opt, label_settings, role);
    if (label_detail::confirmation_candidate(pilot.label) && horizon > opt.n_steps)
    {
      opt.n_steps = horizon;
      return label_detail::run_analysis(m, state, std::move(opt), label_settings, label_detail::run_role::decides_label,
                                        label_detail::area_growth_rate(pilot.result));
    }
    return pilot;
  }
} // namespace henon_data
