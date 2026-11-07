#include <henon_data/lyapunov.hpp>
#include <henon_data/seed.hpp>
#include <henon_data/utils.hpp>

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <vector>

namespace
{
  using namespace henon_data;
  constexpr std::array references{quadratic(-0.02, 0.85), cubic(-0.9, 0.9)};

  vec3 center(const henon_map &m, std::uint64_t system)
  {
    if (system == 1)
      return {0., 0., 0.};
    const double k = m.B + m.M2 - 1.;
    const double zp = (k + std::sqrt(k * k + 4. * m.M1)) / 2.;
    return {zp, zp, zp};
  }

  lyapunov_result standard_run(const henon_map &m, vec3 s, std::int64_t n)
  {
    REQUIRE(transient(m, s, 10000) == status::success);
    const auto result = lyapunov(m, s, 10000, n);
    REQUIRE(result.st == status::success);
    return result;
  }

  template <class Apply>
  vec3 backward_qr(const std::vector<jac> &jacobians, Apply apply, std::int64_t n)
  {
    std::array<vec3, 3> v = {{{1., 0., 0.}, {0., 1., 0.}, {0., 0., 1.}}};
    vec3 sums{};
    std::int64_t visited = 0;
    for (auto it = jacobians.rbegin(); it != jacobians.rend(); ++it, ++visited)
    {
      for (int k = 0; k < 3; ++k)
        v[k] = apply(*it, v[k]);
      for (int k = 0; k < 3; ++k)
      {
        for (int l = 0; l < k; ++l)
        {
          const double d = dot(v[k], v[l]);
          for (int c = 0; c < 3; ++c)
            v[k][c] -= d * v[l][c];
        }
        const double norm = std::sqrt(dot(v[k], v[k]));
        if (visited >= 10000)
          sums[k] += std::log(norm);
        for (int c = 0; c < 3; ++c)
          v[k][c] /= norm;
      }
    }
    for (auto &sum : sums)
      sum /= n;
    return sums;
  }

  void check_chaotic_spectrum(const vec3 &l)
  {
    INFO(std::setprecision(17) << "l1=" << l[0] << ", l2=" << l[1] << ", l3=" << l[2]);
    REQUIRE(l[0] > 0.);
    REQUIRE(l[0] + l[1] > 0.);
    REQUIRE(l[0] >= l[1]);
    REQUIRE(l[1] >= l[2]);
  }
} // namespace

TEST_CASE("Lyapunov sums equal log determinant for both references", "[lyapunov]")
{
  for (std::uint64_t system = 0; system < references.size(); ++system)
  {
    CAPTURE(system);
    const auto &m = references[system];
    const auto s = initial_condition(seed_for(system, 0, 0, 0), center(m, system), 0.01);
    const auto l = standard_run(m, s, 100000).lyapunov_exponents;
    const double sum = l[0] + l[1] + l[2];
    INFO(std::setprecision(17) << "sum=" << sum << ", log(B)=" << std::log(0.7));
    // Measured sum-rule error is at most 2e-14; requested margin is 1e-10.
    REQUIRE(std::abs(sum - std::log(0.7)) < 1e-10);
  }
}

TEST_CASE("Stable fixed points have the analytic Lyapunov spectrum", "[lyapunov]")
{
  lyapunov_result result{};
  SECTION("quadratic fixed point")
  {
    const auto m = quadratic(-0.31, -0.875);
    const auto s = initial_condition(seed_for(0, 0, 0, 0), {-0.4, -0.4, -0.4}, 0.01);
    result = standard_run(m, s, 100000);
  }
  SECTION("cubic origin")
  {
    result = lyapunov(cubic(0.8, -0.875), {0., 0., 0.}, 10000, 100000);
    REQUIRE(result.st == status::success);
  }
  const vec3 expected{0.5 * std::log(0.875), 0.5 * std::log(0.875), std::log(0.8)};
  for (std::size_t i = 0; i < 3; ++i)
  {
    INFO(std::setprecision(17) << "component=" << i << ", actual=" << result.lyapunov_exponents[i] << ", expected=" << expected[i]);
    // Measured agreement is six digits at N=100000; requested tolerance is 1e-5.
    REQUIRE(std::abs(result.lyapunov_exponents[i] - expected[i]) < 1e-5);
  }
}

TEST_CASE("Twins Lyapunov spectra agree with published values across seeds", "[lyapunov][slow]")
{
  const auto m = cubic(-0.9, 0.9);
  const vec3 published{0.01468, 0.00013, -0.37149};
  std::array<double, 8> leading{};
  for (std::uint64_t k = 0; k < leading.size(); ++k)
  {
    CAPTURE(k);
    const auto s = initial_condition(seed_for(1, 0, 0, k), {0., 0., 0.}, 0.01);
    const auto l = standard_run(m, s, 1000000).lyapunov_exponents;
    check_chaotic_spectrum(l);
    for (std::size_t i = 0; i < 3; ++i)
    {
      INFO(std::setprecision(17) << "component=" << i << ", actual=" << l[i] << ", published=" << published[i]);
      // Chaos 2022: 0.01468 +/-4e-5, 0.00013 +/-3e-5, -0.37149 +/-4e-5.
      // Measured ranges: [0.014644,0.014709], [0.000102,0.000155], [-0.371492,-0.371450]; margin 1e-4.
      REQUIRE(std::abs(l[i] - published[i]) < 1e-4);
    }
    leading[k] = l[0];
  }
  const auto [low, high] = std::minmax_element(leading.begin(), leading.end());
  CAPTURE(*low, *high);
  // Measured l1 spread is 0.014709-0.014644=6.5e-5; requested margin is 2e-4.
  REQUIRE(*high - *low < 2e-4);
}

TEST_CASE("Quadratic Lyapunov spectra agree with independent reference across seeds", "[lyapunov][slow]")
{
  const auto m = quadratic(-0.02, 0.85);
  std::array<double, 8> leading{};
  for (std::uint64_t k = 0; k < leading.size(); ++k)
  {
    CAPTURE(k);
    const auto s = initial_condition(seed_for(0, 0, 0, k), center(m, 0), 0.01);
    const auto l = standard_run(m, s, 1000000).lyapunov_exponents;
    check_chaotic_spectrum(l);
    INFO(std::setprecision(17) << "l1=" << l[0] << ", l2=" << l[1] << ", l3=" << l[2]);
    // Independent forward/backward reference: measured l1 in [0.011476,0.011518]; margin 1e-4 about 0.0115.
    REQUIRE(std::abs(l[0] - 0.0115) < 1e-4);
    // Measured l2 in [-0.000006,0.000005]; requested zero-exponent margin is 1e-4.
    REQUIRE(std::abs(l[1]) < 1e-4);
    // Measured l3 in [-0.368193,-0.368149]; margin 1e-4 about -0.36817.
    REQUIRE(std::abs(l[2] + 0.36817) < 1e-4);
    leading[k] = l[0];
  }
  const auto [low, high] = std::minmax_element(leading.begin(), leading.end());
  CAPTURE(*low, *high);
  // Measured l1 spread is 0.011518-0.011476=4.2e-5; requested margin is 2e-4.
  REQUIRE(*high - *low < 2e-4);
}

TEST_CASE("Backward inverse and transpose QR recover the forward spectrum", "[lyapunov]")
{
  constexpr std::int64_t n = 100000;
  for (std::uint64_t system = 0; system < references.size(); ++system)
  {
    CAPTURE(system);
    const auto &m = references[system];
    auto s = initial_condition(seed_for(0, 0, 0, 3), center(m, system), 0.01);
    REQUIRE(transient(m, s, 10000) == status::success);
    const auto f = lyapunov(m, s, 10000, n);
    REQUIRE(f.st == status::success);
    std::vector<jac> jacobians;
    jacobians.reserve(n + 10000);
    for (std::int64_t i = 0; i < n + 10000; ++i)
    {
      jacobians.push_back(m.jacobian(s));
      s = m.step(s);
    }
    const auto inverse = backward_qr(jacobians, [&](const jac &j, const vec3 &v) { return m.apply_Jinv(j, v); }, n);
    const auto transpose = backward_qr(jacobians, [&](const jac &j, const vec3 &v) { return m.apply_JT(j, v); }, n);
    for (std::size_t i = 0; i < 3; ++i)
    {
      INFO(std::setprecision(17) << "component=" << i << ", inverse=" << inverse[i] << ", expected inverse=" << -f.lyapunov_exponents[2 - i]
                                 << ", transpose=" << transpose[i] << ", forward=" << f.lyapunov_exponents[i]);
      // Measured backward differences at N=100000 are at most 5.4e-5; requested margin is 2e-4.
      REQUIRE(std::abs(inverse[i] + f.lyapunov_exponents[2 - i]) < 2e-4);
      // Same measured bound (5.4e-5) and requested margin (2e-4) for the transpose pass.
      REQUIRE(std::abs(transpose[i] - f.lyapunov_exponents[i]) < 2e-4);
    }
  }
}

TEST_CASE("Cubic twins have exactly equal Lyapunov exponents", "[lyapunov]")
{
  const auto m = cubic(-0.9, 0.9);
  const auto s = initial_condition(seed_for(1, 0, 0, 5), {0., 0., 0.}, 0.01);
  const vec3 negative{-s[0], -s[1], -s[2]};
  const auto a = lyapunov(m, s, 10000, 200000);
  const auto b = lyapunov(m, negative, 10000, 200000);
  REQUIRE(a.st == status::success);
  REQUIRE(b.st == status::success);
  for (std::size_t i = 0; i < 3; ++i)
  {
    CAPTURE(i);
    REQUIRE(a.lyapunov_exponents[i] == b.lyapunov_exponents[i]);
  }
}

TEST_CASE("Lyapunov computation reports escaped orbits", "[lyapunov]")
{
  const auto result = lyapunov(quadratic(-0.02, 0.85), {5., 5., 5.}, 10000, 100000);
  REQUIRE(result.st == status::escaped);
  for (const auto exponent : result.lyapunov_exponents)
    REQUIRE(std::isnan(exponent));
}

TEST_CASE("Period-two quadratic orbit has its Lyapunov spectrum in descending order", "[lyapunov]")
{
  const auto m = henon_data::quadratic(7.203125, -2., -0.5);
  const auto result = lyapunov(m, {2.375, 0.125, 2.375}, 10000, 100000);
  REQUIRE(result.st == status::success);
  const auto &l = result.lyapunov_exponents;
  INFO(std::setprecision(17) << "l1=" << l[0] << ", l2=" << l[1] << ", l3=" << l[2]);
  REQUIRE(l[0] >= l[1]);
  REQUIRE(l[1] >= l[2]);
  const vec3 expected{0.34657, -0.02839, -1.01133};
  for (std::size_t i = 0; i < 3; ++i)
  {
    CAPTURE(i);
    // Requested tolerance about the reference spectrum (0.34657, -0.02839, -1.01133).
    REQUIRE(std::abs(l[i] - expected[i]) < 1e-4);
  }
}
