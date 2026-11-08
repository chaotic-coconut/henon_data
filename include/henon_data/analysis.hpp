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
#include "henon_data/orbit.hpp"
#include "henon_data/utils.hpp"

namespace henon_data
{
  struct analysis_options
  {
    std::int64_t n_transient = 10'000; // point only
    std::int64_t n_relax = 10'000;     // vector relaxation, also the backward overlap per segment
    std::int64_t n_steps = 1'000'000;  // measurement length
    // segment changes the angles only by the convergence error of the restarted backward vectors:
    // about exp(-(LE1 - LE2) * n_relax) for beta1 and exp(-(LE2 - LE3) * n_relax) for beta2.
    // beta2 is always converged for these maps (LE2 - LE3 is about 0.36). beta1 can differ in the last digits
    // when LE1 - LE2 is small; it only decides the hyperbolic label, which needs LE2 < -le_zero.
    std::int64_t segment = 1'000'000; // memory chunk of the backward pass
    // With angles on, the forward pass runs n_relax steps beyond the measurement for the backward overlap.
    // The orbit must also survive them; an escape there discards the run.
    bool angles = true;             // backward pass: min_beta1, min_beta2
    std::size_t histogram_bins = 0; // 0: off; used only when angles is true
    std::int64_t window_length = 0; // 0: off; must be <= n_steps
  };

  inline std::string validate(const analysis_options &opt)
  {
    if (opt.n_transient < 0)
      return "n_transient must be >= 0";
    // The backward vector for beta1 converges with the gap LE1 - LE2 (about 0.011 for the references).
    // With n_relax = 1000, changing segment from 100000 to 1000 changed min_beta1 by 3.7e-4 relative;
    // from n_relax = 3000 on, the results are identical.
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
    return {};
  }

  struct log_histogram
  {
    double log10_lo = -10.; // range in log10(sin beta)
    double log10_hi = 0.;
    std::vector<std::uint64_t> counts; // bin width = (log10_hi - log10_lo) / counts.size()
    std::uint64_t below = 0;           // sin beta < 10^log10_lo, including 0
  };

  struct analysis
  {
    status st;
    std::array<double, 3> lyapunov_exponents;
    std::optional<double> min_beta1, min_beta2;
    std::optional<log_histogram> beta1_histogram, beta2_histogram;
    vec3 window_start{};       // state before the window
    std::vector<float> window; // window[i] = z after i + 1 measurement steps
  };

  // One orbit, one forward and one backward sweep, with single vectors (no QR):
  // forward:  e_u with apply_J (tends to E^u), n_cu with apply_JinvT (tends to the normal of E^cu);
  // backward over the stored orbit: e_ss with apply_Jinv (tends to E^ss), n_cs with apply_JT (normal of E^cs).
  // beta1 = angle between E^u and E^cs = asin|e_u . n_cs|  (uniform hyperbolicity, dim E^u = 1)
  // beta2 = angle between E^cu and E^ss = asin|n_cu . e_ss| (pseudohyperbolicity)
  // LE1 from the growth of e_u, LE3 = -(growth of n_cu), LE2 = log|B| - LE1 - LE3 (det J = B).
  inline analysis analyze(const henon_map &m, vec3 s, const analysis_options &opt)
  {
    const auto failed = [](status st)
    {
      constexpr double nan = std::numeric_limits<double>::quiet_NaN();
      analysis result{};
      result.st = st;
      result.lyapunov_exponents = {nan, nan, nan};
      return result;
    };
    std::int64_t small_steps = 0;
    for (std::int64_t i = 0; i < opt.n_transient; ++i)
    {
      const auto next = m.step(s);
      if (!(std::abs(next[2]) < escape_limit))
        return failed(status::escaped);
      double change = 0.;
      for (int c = 0; c < 3; ++c)
        change = std::max(change, std::abs(next[c] - s[c]));
      // One small step is not enough: an orbit that starts near a saddle moves slowly at first.
      // 1000 consecutive steps cover unstable multipliers down to about 1.01.
      small_steps = change < 1e-12 ? small_steps + 1 : 0;
      if (small_steps >= 1000)
        return failed(status::fixed_point);
      s = next;
    }

    vec3 e_u{1. / 3., 2. / 3., 2. / 3.};
    vec3 n_cu{2. / 3., 1. / 3., -2. / 3.};
    const auto normalize = [](vec3 &v)
    {
      const double norm = std::sqrt(dot(v, v));
      for (int c = 0; c < 3; ++c)
        v[c] /= norm;
      return norm;
    };
    const auto forward = [&](const jac &j)
    {
      e_u = m.apply_J(j, e_u);
      n_cu = m.apply_JinvT(j, n_cu);
      const double norm_u = normalize(e_u);
      const double norm_cu = normalize(n_cu);
      s = m.step(s);
      return std::array{norm_u, norm_cu};
    };
    for (std::int64_t i = 0; i < opt.n_relax; ++i)
    {
      forward(m.jacobian(s));
      if (!(std::abs(s[2]) < escape_limit))
        return failed(status::escaped);
    }

    analysis result{};
    result.st = status::success;
    result.window_start = s;
    result.window.resize(static_cast<std::size_t>(opt.window_length));
    double sum_u = 0., sum_cu = 0.;
    const auto measure = [&](const std::array<double, 2> &norms, std::int64_t g)
    {
      sum_u += std::log(norms[0]);
      sum_cu += std::log(norms[1]);
      if (g < opt.window_length)
        result.window[static_cast<std::size_t>(g)] = static_cast<float>(s[2]);
    };

    if (!opt.angles)
    {
      for (std::int64_t g = 0; g < opt.n_steps; ++g)
      {
        const auto norms = forward(m.jacobian(s));
        if (!(std::abs(s[2]) < escape_limit))
          return failed(status::escaped);
        measure(norms, g);
      }
    }
    else
    {
      if (opt.histogram_bins != 0)
      {
        result.beta1_histogram.emplace();
        result.beta2_histogram.emplace();
        result.beta1_histogram->counts.resize(opt.histogram_bins);
        result.beta2_histogram->counts.resize(opt.histogram_bins);
      }
      const auto bin = [](log_histogram &h, double x)
      {
        if (!(x >= std::pow(10., h.log10_lo)))
          ++h.below;
        else
        {
          const double width = (h.log10_hi - h.log10_lo) / static_cast<double>(h.counts.size());
          const auto index = static_cast<std::size_t>(std::floor((std::log10(x) - h.log10_lo) / width));
          ++h.counts[std::min(index, h.counts.size() - 1)];
        }
      };
      std::vector<jac> jacobians;
      std::vector<vec3> unstable, normals;
      const auto capacity = static_cast<std::size_t>(std::min(opt.segment, opt.n_steps));
      jacobians.reserve(capacity + static_cast<std::size_t>(opt.n_relax));
      unstable.reserve(capacity);
      normals.reserve(capacity);
      double minimum1 = 1., minimum2 = 1.;
      for (std::int64_t g = 0; g < opt.n_steps;)
      {
        const auto length = std::min(opt.segment, opt.n_steps - g);
        jacobians.clear();
        unstable.clear();
        normals.clear();
        vec3 saved_s{}, saved_u{}, saved_cu{};
        for (std::int64_t i = 0; i < length + opt.n_relax; ++i)
        {
          jacobians.push_back(m.jacobian(s));
          if (i < length)
          {
            unstable.push_back(e_u);
            normals.push_back(n_cu);
            const auto norms = forward(jacobians.back());
            measure(norms, g + i);
          }
          else
            s = m.step(s);
          if (!(std::abs(s[2]) < escape_limit))
            return failed(status::escaped);
          if (i + 1 == length)
          {
            saved_s = s;
            saved_u = e_u;
            saved_cu = n_cu;
          }
        }
        vec3 e_ss{-2. / 3., 2. / 3., -1. / 3.};
        vec3 n_cs{1. / 3., 2. / 3., 2. / 3.};
        for (std::int64_t i = length + opt.n_relax; i-- > 0;)
        {
          const auto index = static_cast<std::size_t>(i);
          e_ss = m.apply_Jinv(jacobians[index], e_ss);
          n_cs = m.apply_JT(jacobians[index], n_cs);
          normalize(e_ss);
          normalize(n_cs);
          if (i < length)
          {
            const double s1 = std::abs(dot(unstable[index], n_cs));
            const double s2 = std::abs(dot(normals[index], e_ss));
            minimum1 = std::min(minimum1, s1);
            minimum2 = std::min(minimum2, s2);
            if (opt.histogram_bins != 0)
            {
              bin(*result.beta1_histogram, s1);
              bin(*result.beta2_histogram, s2);
            }
          }
        }
        s = saved_s;
        e_u = saved_u;
        n_cu = saved_cu;
        g += length;
      }
      result.min_beta1 = std::asin(std::min(minimum1, 1.));
      result.min_beta2 = std::asin(std::min(minimum2, 1.));
    }
    const double le1 = sum_u / opt.n_steps;
    const double le3 = -sum_cu / opt.n_steps;
    result.lyapunov_exponents = {le1, std::log(std::abs(m.B)) - le1 - le3, le3};
    return result;
  }
} // namespace henon_data
