#pragma once

#include <henon_data/henon.hpp>
#include <henon_data/seed.hpp>
#include <henon_data/utils.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace henon_data::test_reference
{
  inline constexpr std::array reference_maps{quadratic(-0.02, 0.85), cubic(-0.9, 0.9)};

  inline vec3 reference_center(map_family family)
  {
    if (family == map_family::cubic)
      return {};
    const auto quadratic_index = static_cast<std::size_t>(map_family::quadratic);
    const double z_plus = quadratic_fixed_point(reference_maps[quadratic_index]).value();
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
