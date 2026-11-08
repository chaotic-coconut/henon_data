#pragma once

#include <cmath>
#include <cstdint>
#include <span>

#include "henon_data/henon.hpp"

namespace henon_data
{
  enum class status : std::uint8_t
  {
    success = 0,
    escaped = 1,
    fixed_point = 2
  };

  // Modelling assumption for the parameter windows of this project: both map families
  // with B = 0.7, near their pseudohyperbolic regions, where the attractors stay within
  // |z| < 1. Once |z| > 10 the nonlinear term dominates and |z| grows every step.
  // The limit is not valid for arbitrary parameters.
  inline constexpr double escape_limit = 10.;

  constexpr status transient(const henon_map &m, vec3 &s, std::int64_t n)
  {
    for (std::int64_t i = 0; i < n; ++i)
    {
      s = m.step(s);
      if (!(std::abs(s[2]) < escape_limit))
        return status::escaped;
    }
    return status::success;
  }
  // out[i] is z after i + 1 steps.
  // On success, s is the state of the last recorded value.
  // After status::escaped, s is the first state beyond escape_limit and out is only
  // partly written: discard both.
  constexpr status record(const henon_map &m, vec3 &s, std::span<float> out)
  {
    for (std::size_t i = 0; i < out.size(); ++i)
    {
      s = m.step(s);
      if (!(std::abs(s[2]) < escape_limit))
        return status::escaped;
      out[i] = static_cast<float>(s[2]);
    }
    return status::success;
  }
} // namespace henon_data
