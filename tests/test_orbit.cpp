#include "reference.hpp"

#include <henon_data/orbit.hpp>

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <cmath>
#include <limits>
#include <span>

namespace
{
  using namespace henon_data;
  using test_reference::reference_start;
  constexpr const auto &reference = test_reference::reference_maps[0];
} // namespace

TEST_CASE("Transient matches manual steps exactly", "[orbit]")
{
  auto s = reference_start(map_family::quadratic);
  auto manual = s;
  for (int i = 0; i < 1000; ++i)
    manual = reference.step(manual);
  REQUIRE(transient(reference, s, 1000) == status::success);
  REQUIRE(s == manual);
}

TEST_CASE("Record stores z after each step exactly", "[orbit]")
{
  auto s = reference_start(map_family::quadratic);
  auto manual = s;
  std::array<float, 4096> out{};
  REQUIRE(record(reference, s, out) == status::success);
  for (std::size_t i = 0; i < out.size(); ++i)
  {
    CAPTURE(i);
    manual = reference.step(manual);
    REQUIRE(out[i] == static_cast<float>(manual[2]));
  }
}

TEST_CASE("Record leaves state at the last recorded sample", "[orbit]")
{
  auto s = reference_start(map_family::quadratic);
  std::array<float, 4096> out{};
  REQUIRE(record(reference, s, out) == status::success);
  REQUIRE(static_cast<float>(s[2]) == out.back());
}

TEST_CASE("Split record windows match a single window exactly", "[orbit]")
{
  auto whole_state = reference_start(map_family::quadratic);
  auto split_state = whole_state;
  std::array<float, 4096> whole{}, split{};
  REQUIRE(record(reference, whole_state, whole) == status::success);
  REQUIRE(record(reference, split_state, std::span<float>(split).first(2048)) == status::success);
  REQUIRE(record(reference, split_state, std::span<float>(split).subspan(2048)) == status::success);
  REQUIRE(split == whole);
}

TEST_CASE("Orbit operations detect escape", "[orbit]")
{
  vec3 s{5., 5., 5.};
  REQUIRE(transient(reference, s, 3) == status::escaped);
  s = {5., 5., 5.};
  std::array<float, 4096> out{};
  REQUIRE(record(reference, s, out) == status::escaped);
}

TEST_CASE("Orbit operations treat NaN as escape", "[orbit]")
{
  const vec3 initial{std::numeric_limits<double>::quiet_NaN(), 0., 0.};
  auto s = initial;
  REQUIRE(transient(reference, s, 3) == status::escaped);
  s = initial;
  std::array<float, 4096> out{};
  REQUIRE(record(reference, s, out) == status::escaped);
}

TEST_CASE("Identical seeds produce identical recorded windows", "[orbit]")
{
  auto a = reference_start(map_family::quadratic, 7);
  auto b = reference_start(map_family::quadratic, 7);
  REQUIRE(transient(reference, a, 10000) == status::success);
  REQUIRE(transient(reference, b, 10000) == status::success);
  std::array<float, 4096> first{}, second{};
  REQUIRE(record(reference, a, first) == status::success);
  REQUIRE(record(reference, b, second) == status::success);
  REQUIRE(first == second);
}

TEST_CASE("Quadratic reference has zero escapes over 1000 seeds", "[orbit][slow]")
{
  // Measured reference: zero escapes out of 1000 seeds, checked exactly.
  for (std::uint64_t k = 0; k < 1000; ++k)
  {
    CAPTURE(k);
    auto s = reference_start(map_family::quadratic, k);
    REQUIRE(transient(reference, s, 10000) == status::success);
  }
}
