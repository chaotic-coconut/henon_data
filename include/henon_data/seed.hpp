#pragma once

#include <cstdint>
#include <henon_data/utils.hpp>

namespace henon_data
{
  constexpr std::uint64_t splitmix64(std::uint64_t &state) noexcept
  {
    auto z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  constexpr double to_unit(std::uint64_t u) noexcept { return (u >> 11) * 0x1.0p-53; }

  constexpr std::uint64_t seed_for(std::uint64_t system, std::uint64_t i, std::uint64_t j, std::uint64_t k) noexcept
  {
    const auto mix = [](std::uint64_t x) constexpr noexcept { return splitmix64(x); };
    auto h = mix(system);
    h = mix(h ^ i);
    h = mix(h ^ j);
    h = mix(h ^ k);
    return h;
  }

  constexpr vec3 initial_condition(std::uint64_t seed, const vec3 &center, double delta) noexcept
  {
    auto state = seed;
    vec3 result{};
    for (int c = 0; c < 3; ++c)
    {
      result[c] = center[c] + (2 * to_unit(splitmix64(state)) - 1) * delta;
    }
    return result;
  }
} // namespace henon_data
