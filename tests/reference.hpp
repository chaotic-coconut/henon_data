#pragma once

#include <henon_data/henon.hpp>
#include <henon_data/seed.hpp>
#include <henon_data/utils.hpp>

#include <array>
#include <cmath>
#include <cstdint>

namespace henon_data::test_reference
{
  inline constexpr auto reference_quadratic = quadratic(-0.02, 0.85);
  inline constexpr auto reference_cubic = cubic(-0.9, 0.9);
  inline constexpr std::array reference_maps{reference_quadratic, reference_cubic};

  inline vec3 reference_center(map_family family)
  {
    if (family == map_family::cubic)
      return {};
    const double z_plus = quadratic_fixed_point(reference_quadratic).value();
    return {z_plus, z_plus, z_plus};
  }

  inline vec3 reference_start(map_family family, std::uint64_t attempt = 0)
  {
    return initial_condition(seed_for(family, 0, 0, attempt), reference_center(family), 0.01);
  }

  inline double normalize(vec3 &v)
  {
    const double norm = std::sqrt(dot(v, v));
    for (double &component : v)
      component /= norm;
    return norm;
  }
} // namespace henon_data::test_reference
