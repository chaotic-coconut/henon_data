#pragma once

#include <cstdint>

#include "henon_data/henon.hpp"
#include "henon_data/utils.hpp"

namespace henon_data
{
  // SplitMix64 from Steele, Lea and Flood, OOPSLA 2014.
  // Each call adds a fixed constant to state and returns a hash of the new state.
  // Thus repeated calls on one state variable give a pseudo-random sequence that depends only on its start value.
  constexpr std::uint64_t splitmix64(std::uint64_t &state) noexcept
  {
    auto z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  // The top 53 bits give a value in [0, 1).
  constexpr double to_unit(std::uint64_t u) noexcept { return (u >> 11) * 0x1.0p-53; }

  // Hash (family, i, j, attempt). The seed depends on indices.
  // Grids of the same shape use the same start offsets for a given family and delta.
  // mix takes a copy, so here splitmix64 is a pure hash of x.
  constexpr std::uint64_t seed_for(std::uint64_t family_index, std::uint64_t i, std::uint64_t j, std::uint64_t attempt) noexcept
  {
    const auto mix = [](std::uint64_t x) constexpr noexcept { return splitmix64(x); };
    auto h = mix(family_index);
    h = mix(h ^ i);
    h = mix(h ^ j);
    h = mix(h ^ attempt);
    return h;
  }

  constexpr std::uint64_t seed_for(map_family family, std::uint64_t i, std::uint64_t j, std::uint64_t attempt) noexcept
  {
    return seed_for(static_cast<std::uint64_t>(family), i, j, attempt);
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
