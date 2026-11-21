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
    escaped = 1
  };

  // On the first crossing from below 10, abs(z) >= 10 and both earlier magnitudes are below 10.
  // For quadratic maps with abs(M1), abs(M2), abs(B) <= 1, abs(z') >= z^2 - 1 - 2 abs(z) > abs(z).
  // For cubic maps with abs(A) + abs(C) + abs(B) <= 4, abs(z') >= 0.5 abs(z)^3 - 4 abs(z) > abs(z).
  // Both bounds hold while the two earlier magnitudes are at most abs(z).
  // Thus abs(z) keeps growing after the first crossing. All example configs meet the parameter bounds.
  inline constexpr double escape_limit = 10.;

  // NaN counts as an escape.
  constexpr bool escaped(const vec3 &state) { return !(std::abs(state[2]) < escape_limit); }

  constexpr status transient(const henon_map &m, vec3 &state, std::int64_t n)
  {
    for (std::int64_t i = 0; i < n; ++i)
    {
      state = m.step(state);
      if (escaped(state))
        return status::escaped;
    }
    return status::success;
  }
  // The tests use this standalone recorder.
  // out[i] is z after i + 1 steps.
  // On success, state is the state of the last recorded value.
  // After status::escaped, state is the first state beyond escape_limit and out is only
  // partly written. Discard both.
  constexpr status record(const henon_map &m, vec3 &state, std::span<float> out)
  {
    for (std::size_t i = 0; i < out.size(); ++i)
    {
      state = m.step(state);
      if (escaped(state))
        return status::escaped;
      out[i] = static_cast<float>(state[2]);
    }
    return status::success;
  }
} // namespace henon_data
