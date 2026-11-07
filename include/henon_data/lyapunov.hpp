#pragma once

#include <cmath>
#include <cstdint>
#include <limits>

#include "henon_data/henon.hpp"
#include "henon_data/orbit.hpp"
#include "henon_data/utils.hpp"

namespace henon_data
{
  struct lyapunov_result
  {
    status st;
    std::array<double, 3> lyapunov_exponents;
  };

  // The exponents are returned in Gram-Schmidt order and are not sorted on purpose.
  // From the generic starting frame this order is descending on chaotic orbits.
  // A result that is not descending means a special case (for example a fixed point
  // with nearly equal multipliers) or a bug. Sorting would hide it.
  constexpr lyapunov_result lyapunov(const henon_map &m, vec3 s, std::int64_t n_relax, std::int64_t n)
  {
    std::array<vec3, 3> v = {{{1. / 3., 2. / 3., 2. / 3.}, {2. / 3., 1. / 3., -2. / 3.}, {-2. / 3., 2. / 3., -1. / 3.}}};
    vec3 sum_log_norms = {0., 0., 0.};

    for (std::int64_t i = 0; i < n_relax + n; ++i)
    {
      const auto j = m.jacobian(s);
      for (int k = 0; k < 3; ++k)
        v[k] = m.apply_J(j, v[k]);

      // Gram-Schmidt orthogonalization
      for (int k = 0; k < 3; ++k)
      {
        for (int l = 0; l < k; ++l)
        {
          const double d = dot(v[k], v[l]);
          for (int c = 0; c < 3; ++c)
            v[k][c] -= d * v[l][c];
        }
        const double norm = std::sqrt(dot(v[k], v[k]));
        if (i >= n_relax)
          sum_log_norms[k] += std::log(norm);
        for (int c = 0; c < 3; ++c)
          v[k][c] /= norm;
      }

      s = m.step(s);
      if (!(std::abs(s[2]) < escape_limit))
        return {
            status::escaped,
            {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::quiet_NaN()}};
    }

    for (int k = 0; k < 3; ++k)
      sum_log_norms[k] /= n;
    return {status::success, sum_log_norms};
  }
} // namespace henon_data
