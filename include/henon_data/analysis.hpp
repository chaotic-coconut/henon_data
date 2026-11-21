#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "henon_data/henon.hpp"
#include "henon_data/jacobian_product.hpp"
#include "henon_data/orbit.hpp"
#include "henon_data/utils.hpp"

namespace henon_data
{
  struct analysis_options
  {
    std::int64_t n_transient = 10'000; // During the transient, only the state advances.
    std::int64_t n_relax = 10'000;     // These steps relax the vectors and provide backward overlap.
    std::int64_t n_steps = 1'000'000;  // The run measures this many steps.
    // Restarting the backward vectors changes the angles by their convergence error.
    // The error is about exp(-(LE1 - LE2) * n_relax) for beta1 and exp(-(LE2 - LE3) * n_relax) for beta2.
    // For the reference maps, LE2 - LE3 is about 0.36. The beta2 convergence error is below rounding error.
    // beta1 can differ in the last digits when LE1 - LE2 is small.
    // beta1 decides the hyperbolic label for one unstable direction, which needs LE2 < -le_zero.
    std::int64_t segment = 1'000'000; // This limit bounds the memory for the backward pass.
    // With angles on, the forward pass runs n_relax steps beyond the measurement for the backward overlap.
    // An escape in the backward overlap discards the run.
    bool angles = true;                    // The backward pass computes the angle minima.
    std::size_t histogram_bins = 0;        // Histograms require angles. Zero disables them.
    std::int64_t window_length = 0;        // The run saves this many z values. Zero disables the saved series.
    std::vector<double> area_margins;      // The gaps use absolute log-area margins. An empty list disables the record gaps.
    std::int64_t sv_gap_product_steps = 0; // Each Jacobian product spans this many measured steps. Zero disables the check.
  };

  // The prefix is the first tenth of the run. The flags compare it with the full run.
  // An enabled Jacobian product must fit in the prefix.
  constexpr std::int64_t prefix_steps(std::int64_t n_steps) { return n_steps / 10; }

  inline std::string validate(const analysis_options &opt)
  {
    if (opt.n_transient < 0)
      return "n_transient must be >= 0";
    // The backward vector for beta1 converges at the rate LE1 - LE2.
    // The same n_relax sets vector relaxation and the backward overlap.
    if (opt.n_relax < 10000)
      return "n_relax must be >= 10000";
    if (opt.n_steps <= 0)
      return "n_steps must be > 0";
    if (opt.segment <= 0)
      return "segment must be > 0";
    if (opt.window_length < 0 || opt.window_length > opt.n_steps)
      return "window_length must be between 0 and n_steps";
    if (opt.histogram_bins != 0 && !opt.angles)
      return "histogram_bins requires angles";
    if (opt.sv_gap_product_steps != 0 && (opt.sv_gap_product_steps < 2 || opt.sv_gap_product_steps > prefix_steps(opt.n_steps)))
      return "sv_gap_product_steps must be 0 or between 2 and n_steps / 10";
    if (std::ranges::any_of(opt.area_margins, [](double margin) { return !std::isfinite(margin) || margin < 0.; }))
      return "area_margins must be finite and nonnegative";
    return {};
  }

  struct log_histogram
  {
    double log10_lo = -10.; // range in log10(sin beta)
    double log10_hi = 0.;
    std::vector<std::uint64_t> counts; // bin width = (log10_hi - log10_lo) / counts.size()
    std::uint64_t below = 0;           // sin beta < 10^log10_lo, including 0
  };

  struct area_gap
  {
    std::int64_t prefix = 0;
    std::int64_t final = 0;

    bool operator==(const area_gap &) const = default;
  };

  struct analysis
  {
    status orbit_status;
    std::array<double, 3> lyapunov_exponents;
    std::optional<double> min_beta1, min_beta2;
    std::optional<log_histogram> beta1_histogram, beta2_histogram;
    vec3 window_start{};             // state before the window
    std::vector<float> window;       // window[i] = z after i + 1 measurement steps
    std::vector<area_gap> area_gaps; // same order as analysis_options::area_margins
    std::optional<double> min_beta2_prefix;
    std::optional<double> sv_gap_min_prefix, sv_gap_min_final;
  };

  namespace analysis_detail
  {
    // A record is a step k where A(k) - margin * k exceeds its value at every earlier step.
    // A tie leaves the record unchanged.
    // The gap is the longest interval between records or from the last record to the current step.
    class area_gap_tracker
    {
    public:
      explicit area_gap_tracker(double margin) : margin_(margin) {}

      void push(double increment, std::int64_t step)
      {
        distance_from_record_ += increment - margin_;
        if (distance_from_record_ > 0.)
        {
          longest_ = std::max(longest_, step - last_record_);
          // Keep rounding error local to the gap instead of accumulating it over the whole run.
          distance_from_record_ = 0.;
          last_record_ = step;
        }
      }

      std::int64_t gap(std::int64_t step) const { return std::max(longest_, step - last_record_); }

    private:
      double margin_;
      double distance_from_record_ = 0.;
      std::int64_t last_record_ = 0, longest_ = 0;
    };

    inline double normalize(vec3 &v)
    {
      const double norm = std::sqrt(dot(v, v));
      for (int c = 0; c < 3; ++c)
        v[c] /= norm;
      return norm;
    }

    struct forward_sweep
    {
      vec3 state;
      vec3 e_u{1. / 3., 2. / 3., 2. / 3.};
      vec3 n_cu{2. / 3., 1. / 3., -2. / 3.};

      std::array<double, 2> step(const henon_map &m, const jac &j)
      {
        e_u = m.apply_J(j, e_u);
        n_cu = m.apply_JinvT(j, n_cu);
        const double norm_u = normalize(e_u);
        const double norm_cu = normalize(n_cu);
        state = m.step(state);
        return {norm_u, norm_cu};
      }
    };

    class measurements
    {
    public:
      measurements(analysis &result, const analysis_options &opt, const henon_map &m, const vec3 &state)
          : result_(result), opt_(opt), prefix_(prefix_steps(opt.n_steps))
      {
        result_.orbit_status = status::success;
        result_.window_start = state;
        result_.window.resize(static_cast<std::size_t>(opt_.window_length));
        result_.area_gaps.resize(opt_.area_margins.size());
        area_trackers_.reserve(opt_.area_margins.size());
        for (const double margin : opt_.area_margins)
          area_trackers_.emplace_back(margin);
        log_abs_B_ = std::log(std::abs(m.B));
        if (opt_.sv_gap_product_steps > 0)
          product_.emplace(m.B);
      }

      std::int64_t prefix() const { return prefix_; }

      void push(const std::array<double, 2> &norms, std::int64_t measured_step, const jac &j, const vec3 &state)
      {
        sum_u_ += std::log(norms[0]);
        const double log_norm_cu = std::log(norms[1]);
        sum_cu_ += log_norm_cu;
        if (!area_trackers_.empty())
        {
          // measured_step counts from 0. The area trackers count from 1.
          const auto step = measured_step + 1;
          // The cofactor map on the unit normal gives the area stretch in E^cu.
          for (auto &tracker : area_trackers_)
            tracker.push(log_abs_B_ + log_norm_cu, step);
          if (step == prefix_)
            for (std::size_t i = 0; i < area_trackers_.size(); ++i)
              result_.area_gaps[i].prefix = area_trackers_[i].gap(step);
        }
        if (measured_step < opt_.window_length)
          result_.window[static_cast<std::size_t>(measured_step)] = static_cast<float>(state[2]);
        if (product_)
        {
          product_->push(j.c, j.d);
          if (product_->steps() == opt_.sv_gap_product_steps)
          {
            const double gap = product_->gap();
            result_.sv_gap_min_final = std::min(gap, result_.sv_gap_min_final.value_or(gap));
            if (measured_step < prefix_)
              result_.sv_gap_min_prefix = std::min(gap, result_.sv_gap_min_prefix.value_or(gap));
            product_->reset();
          }
        }
      }

      void finish()
      {
        const double le1 = sum_u_ / opt_.n_steps;
        const double le3 = -sum_cu_ / opt_.n_steps;
        result_.lyapunov_exponents = {le1, log_abs_B_ - le1 - le3, le3};
        for (std::size_t i = 0; i < area_trackers_.size(); ++i)
          result_.area_gaps[i].final = area_trackers_[i].gap(opt_.n_steps);
      }

    private:
      analysis &result_;
      const analysis_options &opt_;
      std::int64_t prefix_;
      double log_abs_B_;
      std::vector<area_gap_tracker> area_trackers_;
      std::optional<jacobian_product> product_;
      double sum_u_ = 0., sum_cu_ = 0.;
    };

    struct angle_segment
    {
      std::vector<jac> jacobians;
      std::vector<vec3> unstable, normals;
    };

    struct angle_minima
    {
      double min_sin_beta1 = 1., min_sin_beta2 = 1., min_sin_beta2_prefix = 1.;
    };

    inline void bin(log_histogram &h, double x)
    {
      if (!(x >= std::pow(10., h.log10_lo)))
        ++h.below;
      else
      {
        const double width = (h.log10_hi - h.log10_lo) / static_cast<double>(h.counts.size());
        const auto index = static_cast<std::size_t>(std::floor((std::log10(x) - h.log10_lo) / width));
        ++h.counts[std::min(index, h.counts.size() - 1)];
      }
    }

    inline angle_minima backward_sweep(const henon_map &m, const angle_segment &segment, std::int64_t length, std::int64_t prefix_end,
                                       angle_minima minima, analysis &result)
    {
      vec3 e_ss{-2. / 3., 2. / 3., -1. / 3.};
      vec3 n_cs{1. / 3., 2. / 3., 2. / 3.};
      for (auto i = static_cast<std::int64_t>(segment.jacobians.size()); i-- > 0;)
      {
        const auto index = static_cast<std::size_t>(i);
        e_ss = m.apply_Jinv(segment.jacobians[index], e_ss);
        n_cs = m.apply_JT(segment.jacobians[index], n_cs);
        normalize(e_ss);
        normalize(n_cs);
        if (i < length)
        {
          const double sin_beta1 = std::abs(dot(segment.unstable[index], n_cs));
          const double sin_beta2 = std::abs(dot(segment.normals[index], e_ss));
          minima.min_sin_beta1 = std::min(minima.min_sin_beta1, sin_beta1);
          minima.min_sin_beta2 = std::min(minima.min_sin_beta2, sin_beta2);
          if (i < prefix_end)
            minima.min_sin_beta2_prefix = std::min(minima.min_sin_beta2_prefix, sin_beta2);
          if (result.beta1_histogram)
          {
            bin(*result.beta1_histogram, sin_beta1);
            bin(*result.beta2_histogram, sin_beta2);
          }
        }
      }
      return minima;
    }

    inline status measure_with_angles(const henon_map &m, forward_sweep &forward, const analysis_options &opt, measurements &measured,
                                      analysis &result)
    {
      if (opt.histogram_bins != 0)
      {
        result.beta1_histogram.emplace();
        result.beta2_histogram.emplace();
        result.beta1_histogram->counts.resize(opt.histogram_bins);
        result.beta2_histogram->counts.resize(opt.histogram_bins);
      }
      angle_segment segment;
      const auto capacity = static_cast<std::size_t>(std::min(opt.segment, opt.n_steps));
      segment.jacobians.reserve(capacity + static_cast<std::size_t>(opt.n_relax));
      segment.unstable.reserve(capacity);
      segment.normals.reserve(capacity);
      angle_minima minima;
      for (std::int64_t measured_step = 0; measured_step < opt.n_steps;)
      {
        const auto length = std::min(opt.segment, opt.n_steps - measured_step);
        const auto prefix_end = measured.prefix() - measured_step;
        segment.jacobians.clear();
        segment.unstable.clear();
        segment.normals.clear();
        for (std::int64_t i = 0; i < length; ++i)
        {
          segment.jacobians.push_back(m.jacobian(forward.state));
          segment.unstable.push_back(forward.e_u);
          segment.normals.push_back(forward.n_cu);
          const auto norms = forward.step(m, segment.jacobians.back());
          if (escaped(forward.state))
            return status::escaped;
          measured.push(norms, measured_step + i, segment.jacobians.back(), forward.state);
        }
        const auto saved = forward;
        for (std::int64_t i = 0; i < opt.n_relax; ++i)
        {
          segment.jacobians.push_back(m.jacobian(forward.state));
          forward.state = m.step(forward.state);
          if (escaped(forward.state))
            return status::escaped;
        }
        minima = backward_sweep(m, segment, length, prefix_end, minima, result);
        forward = saved;
        measured_step += length;
      }
      result.min_beta1 = std::asin(std::min(minima.min_sin_beta1, 1.));
      result.min_beta2 = std::asin(std::min(minima.min_sin_beta2, 1.));
      if (measured.prefix() > 0)
        result.min_beta2_prefix = std::asin(std::min(minima.min_sin_beta2_prefix, 1.));
      return status::success;
    }
  } // namespace analysis_detail

  // One orbit supplies one forward and one backward sweep with single vectors.
  // Forward, apply_J sends e_u toward E^u. apply_JinvT sends n_cu toward the normal of E^cu.
  // Backward, apply_Jinv sends e_ss toward E^ss. apply_JT sends n_cs toward the normal of E^cs.
  // beta1 = angle between E^u and E^cs = asin|e_u . n_cs|  (uniform hyperbolicity, dim E^u = 1)
  // beta2 = angle between E^cu and E^ss = asin|n_cu . e_ss| (pseudohyperbolicity)
  // analyze() returns raw minima. They are meaningful when the corresponding Lyapunov gap is positive.
  // label_orbit drops angles and histograms whose gaps are unresolved.
  // LE1 from the growth of e_u, LE3 = -(growth of n_cu), LE2 = log|B| - LE1 - LE3 (det J = B).
  inline analysis analyze(const henon_map &m, vec3 state, const analysis_options &opt)
  {
    const auto failed = [](status failure)
    {
      constexpr double nan = std::numeric_limits<double>::quiet_NaN();
      analysis result{};
      result.orbit_status = failure;
      result.lyapunov_exponents = {nan, nan, nan};
      return result;
    };
    if (transient(m, state, opt.n_transient) == status::escaped)
      return failed(status::escaped);

    analysis_detail::forward_sweep forward{state};
    for (std::int64_t i = 0; i < opt.n_relax; ++i)
    {
      forward.step(m, m.jacobian(forward.state));
      if (escaped(forward.state))
        return failed(status::escaped);
    }

    analysis result{};
    analysis_detail::measurements measured(result, opt, m, forward.state);
    if (opt.angles)
    {
      if (analysis_detail::measure_with_angles(m, forward, opt, measured, result) == status::escaped)
        return failed(status::escaped);
    }
    else
    {
      for (std::int64_t measured_step = 0; measured_step < opt.n_steps; ++measured_step)
      {
        const auto j = m.jacobian(forward.state);
        const auto norms = forward.step(m, j);
        if (escaped(forward.state))
          return failed(status::escaped);
        measured.push(norms, measured_step, j, forward.state);
      }
    }
    measured.finish();
    return result;
  }
} // namespace henon_data
