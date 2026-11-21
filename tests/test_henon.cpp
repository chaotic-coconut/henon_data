#include "reference.hpp"

#include <henon_data/henon.hpp>
#include <henon_data/utils.hpp>

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <array>
#include <cmath>

namespace
{
  using namespace henon_data;
  using Catch::Matchers::WithinAbs;

  using test_reference::reference_maps;
  constexpr vec3 state{0.17, -0.23, 0.31};

  void require_close(const vec3 &actual, const vec3 &expected, double tolerance)
  {
    for (std::size_t i = 0; i < 3; ++i)
    {
      CAPTURE(i);
      REQUIRE_THAT(actual[i], WithinAbs(expected[i], tolerance));
    }
  }

  constexpr vec3 negate(const vec3 &v) { return {-v[0], -v[1], -v[2]}; }

  static_assert(quadratic(-0.02, 0.85).step({0, 0, 0})[2] == -0.02);
} // namespace

TEST_CASE("Factories set the default determinant and polynomial coefficients", "[henon]")
{
  const auto quadratic_map = quadratic(-0.02, 0.85);
  REQUIRE(quadratic_map.B == 0.7);
  REQUIRE(quadratic_map.M1 == -0.02);
  REQUIRE(quadratic_map.M2 == 0.85);
  REQUIRE(quadratic_map.A == 0.);
  REQUIRE(quadratic_map.p == -1.);
  REQUIRE(quadratic_map.q == 0.);
  REQUIRE(quadratic_map.r == 0.);

  const auto cubic_map = cubic(-0.9, 0.9);
  REQUIRE(cubic_map.B == 0.7);
  REQUIRE(cubic_map.M1 == 0.);
  REQUIRE(cubic_map.M2 == 0.9);
  REQUIRE(cubic_map.A == -0.9);
  REQUIRE(cubic_map.p == 0.);
  REQUIRE(cubic_map.q == -1.5);
  REQUIRE(cubic_map.r == 2.);
  REQUIRE(quadratic(-0.02, 0.85, 0.5).B == 0.5);
  REQUIRE(cubic(-0.9, 0.9, 0.5).B == 0.5);
}

TEST_CASE("Analytic nonzero fixed points remain fixed", "[henon]")
{
  SECTION("quadratic")
  {
    const auto &map = reference_maps[0];
    const double k = map.B + map.M2 - 1.;
    const double z = 0.5 * (k - std::sqrt(k * k + 4. * map.M1));
    const vec3 fixed{z, z, z};
    require_close(map.step(fixed), fixed, 1e-14);
  }
  SECTION("cubic")
  {
    const auto &map = reference_maps[1];
    const double z = std::sqrt(2. * (1. - map.A - map.B - map.M2));
    REQUIRE(z > 0.);
    const vec3 fixed{z, z, z};
    require_close(map.step(fixed), fixed, 1e-14);
  }
}

TEST_CASE("Jacobian columns agree with central differences", "[henon]")
{
  constexpr double h = 6e-6;
  for (const auto &map : reference_maps)
  {
    CAPTURE(map.p, map.q, map.r);
    const auto j = map.jacobian(state);
    for (std::size_t column = 0; column < 3; ++column)
    {
      CAPTURE(column);
      vec3 basis{};
      basis[column] = 1.;
      auto plus = state;
      auto minus = state;
      plus[column] += h;
      minus[column] -= h;
      const auto forward = map.step(plus);
      const auto backward = map.step(minus);
      vec3 difference{};
      for (std::size_t row = 0; row < 3; ++row)
      {
        difference[row] = (forward[row] - backward[row]) / (2. * h);
      }
      require_close(map.apply_J(j, basis), difference, 1e-8);
    }
  }
}

TEST_CASE("Jacobian and inverse satisfy their adjoint identities", "[henon]")
{
  const vec3 a{0.37, -0.41, 0.53};
  const vec3 b{-0.61, 0.73, 0.89};
  for (const auto &map : reference_maps)
  {
    CAPTURE(map.p, map.q, map.r);
    const auto j = map.jacobian(state);
    REQUIRE_THAT(dot(map.apply_J(j, a), b), WithinAbs(dot(a, map.apply_JT(j, b)), 1e-14));
    REQUIRE_THAT(dot(map.apply_Jinv(j, a), b), WithinAbs(dot(a, map.apply_JinvT(j, b)), 1e-14));
  }
}

TEST_CASE("Jacobian and map inverses recover their inputs", "[henon]")
{
  const vec3 w{0.37, -0.41, 0.53};
  const vec3 m{-0.61, 0.73, 0.89};
  for (const auto &map : reference_maps)
  {
    CAPTURE(map.p, map.q, map.r);
    const auto j = map.jacobian(state);
    require_close(map.apply_J(j, map.apply_Jinv(j, w)), w, 1e-14);
    require_close(map.apply_Jinv(j, map.apply_J(j, w)), w, 1e-14);
    require_close(map.apply_JT(j, map.apply_JinvT(j, m)), m, 1e-14);
    require_close(map.step_inverse(map.step(state)), state, 1e-14);
  }
}

TEST_CASE("Jacobian determinant equals B", "[henon]")
{
  for (const auto &map : reference_maps)
  {
    CAPTURE(map.p, map.q, map.r);
    const auto j = map.jacobian(state);
    const auto a = map.apply_J(j, {1., 0., 0.});
    const auto b = map.apply_J(j, {0., 1., 0.});
    const auto c = map.apply_J(j, {0., 0., 1.});
    const vec3 cross{b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]};
    REQUIRE_THAT(dot(a, cross), WithinAbs(map.B, 1e-15));
  }
}

TEST_CASE("Cubic twins have odd steps and even Jacobians", "[henon]")
{
  const auto &map = reference_maps[1];
  REQUIRE(map.step(negate(state)) == negate(map.step(state)));
  const auto positive = map.jacobian(state);
  const auto negative = map.jacobian(negate(state));
  REQUIRE(negative.c == positive.c);
  REQUIRE(negative.d == positive.d);
}

TEST_CASE("Quadratic golden orbit is reproducible after 1000 steps", "[henon]")
{
  const auto &map = reference_maps[0];
  vec3 s{0.05, 0.06, 0.07};
  for (int i = 0; i < 1000; ++i)
  {
    s = map.step(s);
  }
  REQUIRE(s[2] == 0x1.d8b74a0e43fep-2);
}
