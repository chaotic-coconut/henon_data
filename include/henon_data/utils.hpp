#pragma once

#include <array>

namespace henon_data
{
  using vec3 = std::array<double, 3>;

  constexpr double dot(const vec3 &a, const vec3 &b) noexcept { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
} // namespace henon_data
