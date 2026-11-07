#include <henon_data/seed.hpp>

#include <catch2/catch_test_macros.hpp>

namespace
{
  using namespace henon_data;

  constexpr auto compile_time_seed = seed_for(0, 0, 0, 0);
  static_assert(seed_for(0, 0, 0, 0) == compile_time_seed);
} // namespace

TEST_CASE("SplitMix64 matches the reference sequence from zero", "[seed]")
{
  std::uint64_t state = 0;
  REQUIRE(splitmix64(state) == 0xe220a8397b1dcdafULL);
  REQUIRE(splitmix64(state) == 0x6e789e6aa1b965f4ULL);
  REQUIRE(splitmix64(state) == 0x06c45d188009454fULL);
}

TEST_CASE("SplitMix64 matches the reference sequence from 1234567", "[seed]")
{
  std::uint64_t state = 1234567;
  REQUIRE(splitmix64(state) == 6457827717110365317ULL);
  REQUIRE(splitmix64(state) == 3203168211198807973ULL);
  REQUIRE(splitmix64(state) == 9817491932198370423ULL);
}

TEST_CASE("Integer to unit conversion matches the reference value", "[seed]")
{
  REQUIRE(to_unit(0xe220a8397b1dcdafULL) == 0.88331080821364261);
}

TEST_CASE("Seeds are reproducible and distinguish index order and neighbors", "[seed]")
{
  const auto seed = seed_for(42, 1, 2, 3);
  REQUIRE(seed == seed_for(42, 1, 2, 3));
  REQUIRE(seed != seed_for(42, 2, 1, 3));
  REQUIRE(seed != seed_for(42, 1, 2, 4));
}

TEST_CASE("Initial conditions are reproducible bounded and seed dependent", "[seed]")
{
  const vec3 center{0.05, -0.06, 0.07};
  constexpr double delta = 0.01;
  const auto point = initial_condition(1234567, center, delta);
  REQUIRE(point == initial_condition(1234567, center, delta));
  REQUIRE(point != initial_condition(1234568, center, delta));
  for (std::size_t c = 0; c < 3; ++c)
  {
    CAPTURE(c);
    REQUIRE(point[c] >= center[c] - delta);
    REQUIRE(point[c] <= center[c] + delta);
  }
}
