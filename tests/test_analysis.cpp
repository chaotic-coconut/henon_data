#include "reference.hpp"

#include <henon_data/analysis.hpp>
#include <henon_data/lyapunov.hpp>
#include <henon_data/regime.hpp>
#include <henon_data/seed.hpp>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <ranges>
#include <utility>
#include <vector>

namespace
{
  using namespace henon_data;
  using test_reference::normalize;
  using test_reference::reference_maps;
  using test_reference::reference_start;

  analysis_options options(std::int64_t n = 100000)
  {
    analysis_options opt;
    opt.n_steps = n;
    return opt;
  }

  void require_success(const analysis &a)
  {
    REQUIRE(a.orbit_status == status::success);
    REQUIRE(a.min_beta1.has_value());
    REQUIRE(a.min_beta2.has_value());
    INFO(std::setprecision(17) << "beta1=" << *a.min_beta1 << ", beta2=" << *a.min_beta2);
    REQUIRE(std::isfinite(*a.min_beta1));
    REQUIRE(std::isfinite(*a.min_beta2));
  }

  std::array<double, 3> reference_eigenvalues(jac j, double B)
  {
    const auto polynomial = [&](double x) { return ((x - j.d) * x - j.c) * x - B; };
    const auto root = [&](double lower, double upper)
    {
      const bool lower_sign = std::signbit(polynomial(lower));
      REQUIRE(lower_sign != std::signbit(polynomial(upper)));
      for (int i = 0; i < 60; ++i)
      {
        const double middle = std::midpoint(lower, upper);
        if (std::signbit(polynomial(middle)) == lower_sign)
          lower = middle;
        else
          upper = middle;
      }
      return std::midpoint(lower, upper);
    };
    std::array eigenvalues{root(-1.3, -1.2), root(-0.7, -0.6), root(0.8, 0.9)};
    std::ranges::sort(eigenvalues, [](double a, double b) { return std::abs(a) > std::abs(b); });
    return eigenvalues;
  }

  constexpr vec3 sv_gap_start{0.50868762406327306, 0.51004019527364208, 0.50989585182494557};
} // namespace

TEST_CASE("Analysis single-vector exponents agree with QR", "[analysis]")
{
  for (std::uint64_t system = 0; system < reference_maps.size(); ++system)
  {
    CAPTURE(system);
    const auto &m = reference_maps[system];
    const auto initial = reference_start(static_cast<map_family>(system), 0);
    auto s = initial;
    REQUIRE(transient(m, s, 10000) == status::success);
    const auto q = lyapunov(m, s, 10000, 100000);
    REQUIRE(q.orbit_status == status::success);
    const auto a = analyze(m, initial, options());
    require_success(a);
    REQUIRE(a.lyapunov_exponents[0] == q.lyapunov_exponents[0]);
    for (std::size_t i : {1U, 2U})
    {
      INFO(std::setprecision(17) << "component=" << i << ", analysis=" << a.lyapunov_exponents[i] << ", QR=" << q.lyapunov_exponents[i]);
      // Measured LE3 difference at most 2.2e-16; requested LE2 and LE3 margin is 1e-12.
      REQUIRE(std::abs(a.lyapunov_exponents[i] - q.lyapunov_exponents[i]) < 1e-12);
    }
  }
}

TEST_CASE("Reference analysis has a positive pseudohyperbolic angle bound", "[analysis]")
{
  for (std::uint64_t system = 0; system < reference_maps.size(); ++system)
  {
    CAPTURE(system);
    const auto a = analyze(reference_maps[system], reference_start(static_cast<map_family>(system), 0), options());
    require_success(a);
    CAPTURE(*a.min_beta2);
    // Measured beta2: quadratic 0.0842 to 0.0861, twins 0.0752 to 0.0792; lower bound 0.05.
    REQUIRE(*a.min_beta2 > 0.05);
  }
}

TEST_CASE("Analysis is invariant under memory segmentation", "[analysis][slow]")
{
  const auto &m = reference_maps[0];
  const auto s = reference_start(map_family::quadratic, 1);
  auto opt = options(1000000);
  opt.window_length = 4096;
  opt.segment = 1000000;
  const auto whole = analyze(m, s, opt);
  opt.segment = 1000;
  const auto split = analyze(m, s, opt);
  require_success(whole);
  require_success(split);
  for (std::size_t i = 0; i < 3; ++i)
  {
    CAPTURE(i, whole.lyapunov_exponents[i], split.lyapunov_exponents[i]);
    // Measured identical to 17 digits across segments; requested margin is 1e-12.
    REQUIRE(std::abs(whole.lyapunov_exponents[i] - split.lyapunov_exponents[i]) < 1e-12);
  }
  // Measured angle minima identical to 17 digits across segments; margin 1e-12.
  REQUIRE(std::abs(*whole.min_beta1 - *split.min_beta1) < 1e-12);
  REQUIRE(std::abs(*whole.min_beta2 - *split.min_beta2) < 1e-12);
  REQUIRE(whole.window == split.window);
}

TEST_CASE("Analysis window agrees exactly with record", "[analysis]")
{
  const auto &m = reference_maps[0];
  const auto initial = reference_start(map_family::quadratic, 2);
  auto opt = options();
  opt.window_length = 4096;
  const auto a = analyze(m, initial, opt);
  require_success(a);
  auto s = initial;
  REQUIRE(transient(m, s, 20000) == status::success);
  REQUIRE(a.window_start == s);
  std::vector<float> out(4096);
  REQUIRE(record(m, s, out) == status::success);
  REQUIRE(a.window == out);
}

TEST_CASE("Analysis respects twins symmetry exactly", "[analysis][theory]")
{
  const auto &m = reference_maps[1];
  SECTION("raw analysis")
  {
    const auto s = reference_start(map_family::cubic, 5);
    auto opt = options(200000);
    opt.n_transient = 0;
    const auto a = analyze(m, s, opt);
    const auto b = analyze(m, {-s[0], -s[1], -s[2]}, opt);
    require_success(a);
    require_success(b);
    REQUIRE(a.lyapunov_exponents == b.lyapunov_exponents);
    REQUIRE(a.min_beta1 == b.min_beta1);
    REQUIRE(a.min_beta2 == b.min_beta2);
  }
  SECTION("confirmed pseudohyperbolic analysis")
  {
    constexpr vec3 s{0.004, -0.003, 0.006};
    auto opt = options(100000);
    opt.n_transient = 100000;
    opt.n_relax = 10000;
    opt.area_windows = {250, 500, 1000, 2000};
    label_options label_settings;
    label_settings.confirm_steps = 1000000;
    const auto a = label_orbit(m, s, opt, label_settings);
    const auto b = label_orbit(m, {-s[0], -s[1], -s[2]}, opt, label_settings);
    REQUIRE(a.label == regime::pseudohyperbolic);
    REQUIRE(b.label == a.label);
    REQUIRE(a.n_steps == label_settings.confirm_steps);
    REQUIRE(b.n_steps == a.n_steps);
    CHECK(a.result.area_prefix == b.result.area_prefix);
    CHECK(a.result.area_final == b.result.area_final);
    const auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
    REQUIRE(a.result.min_beta2_prefix.has_value());
    REQUIRE(b.result.min_beta2_prefix.has_value());
    CHECK(bits(*a.result.min_beta2_prefix) == bits(*b.result.min_beta2_prefix));
    REQUIRE(a.beta2_unresolved.has_value());
    REQUIRE(a.area_screen.has_value());
    CHECK(a.beta2_unresolved == b.beta2_unresolved);
    CHECK(a.area_screen == b.area_screen);
  }
}

TEST_CASE("Fixed-point area rate equals the expansion of the leading eigenspace", "[analysis][theory]")
{
  const auto &m = reference_maps[0];
  const double z = quadratic_fixed_point(m).value();
  const vec3 fixed{z, z, z};
  const auto next = m.step(fixed);
  for (std::size_t i = 0; i < fixed.size(); ++i)
    REQUIRE_THAT(next[i], Catch::Matchers::WithinAbs(fixed[i], 1e-15));

  const auto j = m.jacobian(fixed);
  const auto [mu1, mu2, mu3] = reference_eigenvalues(j, m.B);
  REQUIRE_THAT(std::abs(mu1 * mu2 * mu3), Catch::Matchers::WithinAbs(std::abs(m.B), 1e-12));
  const double expected = std::log(std::abs(mu1)) + std::log(std::abs(mu2));
  const double log_abs_B = std::log(std::abs(m.B));
  vec3 normal{2. / 3., 1. / 3., -2. / 3.};
  for (int k = 0; k < 300; ++k)
  {
    normal = m.apply_JinvT(j, normal);
    normalize(normal);
  }
  for (int k = 0; k < 10; ++k)
  {
    normal = m.apply_JinvT(j, normal);
    const double area = log_abs_B + std::log(normalize(normal));
    CHECK_THAT(area, Catch::Matchers::WithinAbs(expected, 1e-12));
  }
}

TEST_CASE("Fixed-point product singular logs include the eigenvector corrections", "[analysis][sv-gap]")
{
  const auto &m = reference_maps[0];
  const double z = quadratic_fixed_point(m).value();
  const jac j{m.M2, -2. * z};
  const auto [mu1, mu2, mu3] = reference_eigenvalues(j, m.B);
  const auto log_cosine = [&](double mu)
  {
    const vec3 v{1., mu, mu * mu};
    const vec3 w{m.B / mu, mu - j.d, 1.};
    return std::log(std::abs(dot(w, v)) / (std::sqrt(dot(w, w)) * std::sqrt(dot(v, v))));
  };
  const double log_cos1 = log_cosine(mu1), log_cos3 = log_cosine(mu3);
  constexpr int length = 1000;
  const std::array expected{length * std::log(std::abs(mu1)) - log_cos1, length * std::log(std::abs(mu2)) + log_cos1 - log_cos3,
                            length * std::log(std::abs(mu3)) + log_cos3};
  analysis_detail::jacobian_product product(m.B);
  for (int k = 0; k < length; ++k)
    product.push(j.c, j.d);
  const auto actual = product.log_singular_values();
  for (std::size_t i = 0; i < expected.size(); ++i)
  {
    CAPTURE(i);
    CHECK_THAT(actual[i], Catch::Matchers::WithinAbs(expected[i], 1e-9));
  }
}

TEST_CASE("Equal singular values give a zero gap", "[analysis][sv-gap]")
{
  analysis_detail::jacobian_product product(0.7);
  product.push(0., 0.);
  product.push(0., 0.);
  const double gap = product.gap();
  CHECK(gap >= 0.);
  CHECK(gap <= 1e-15);
}

TEST_CASE("Nearly equal singular values give the reference gap", "[analysis][sv-gap]")
{
  const auto m = quadratic(3e-11, 0., 0.7);
  const double z = quadratic_fixed_point(m).value();
  analysis_detail::jacobian_product product(m.B);
  product.push(0., -2. * z);
  product.push(0., -2. * z);
  // The expected gap comes from an 80-digit calculation.
  CHECK_THAT(product.gap(), Catch::Matchers::WithinAbs(2.0000001655e-10, 1e-14));
}

TEST_CASE("Nearly scalar Gram matrices give finite gaps", "[analysis][sv-gap]")
{
  const auto m = quadratic(4e-163, 0., 0.7);
  const double z = quadratic_fixed_point(m).value();
  const auto state = initial_condition(seed_for(map_family::quadratic, 0, 0, 0), {z, z, z}, 0.01);
  auto opt = options(100000);
  opt.n_transient = 10000;
  opt.n_relax = 10000;
  opt.angles = false;
  opt.sv_gap_product_steps = 3;
  const auto a = analyze(m, state, opt);
  REQUIRE(a.orbit_status == status::success);
  for (const auto gap : {a.sv_gap_min_prefix, a.sv_gap_min_final})
  {
    REQUIRE(gap.has_value());
    CHECK(std::isfinite(*gap));
    CHECK(*gap >= 0.);
    CHECK(*gap <= 1e-15);
  }
}

TEST_CASE("Analysis reproduces reference singular-value gaps", "[analysis][sv-gap]")
{
  auto opt = options(100000);
  opt.n_transient = 100000;
  opt.n_relax = 10000;
  for (const auto [length, expected] : std::array{std::pair{10, 2.60256}, std::pair{30, 8.52056}, std::pair{50, 14.8173}})
  {
    CAPTURE(length);
    opt.sv_gap_product_steps = length;
    const auto a = analyze(reference_maps[0], sv_gap_start, opt);
    REQUIRE(a.orbit_status == status::success);
    REQUIRE(a.sv_gap_min_final.has_value());
    CHECK_THAT(*a.sv_gap_min_final, Catch::Matchers::WithinAbs(expected, 1e-4));
  }
}

TEST_CASE("Aligned products satisfy the inverse-transpose identity on an orbit", "[analysis][sv-gap]")
{
  const auto &m = reference_maps[0];
  auto state = sv_gap_start;
  for (int k = 0; k < 100000 + 10000; ++k)
    state = m.step(state);
  analysis_detail::jacobian_product product(m.B);
  for (int k = 0; k < 10; ++k)
  {
    const auto j = m.jacobian(state);
    product.push(j.c, j.d);
    state = m.step(state);
  }
  const auto &p = product.p();
  const auto &q = product.q();
  double max_error = 0.;
  for (std::size_t i = 0; i < 3; ++i)
    for (std::size_t j = 0; j < 3; ++j)
    {
      double element = 0.;
      for (std::size_t k = 0; k < 3; ++k)
        element += std::scalbn(p.value[k][i], static_cast<int>(p.exponent)) * std::scalbn(q.value[k][j], static_cast<int>(q.exponent));
      REQUIRE(std::isfinite(element));
      max_error = std::max(max_error, std::abs(element - (i == j ? 1. : 0.)));
    }
  CHECK(max_error <= 1e-11);
}

TEST_CASE("Area, line stretch, and angle recover the determinant along an orbit", "[analysis][theory]")
{
  const auto &m = reference_maps[0];
  vec3 s{0.511, 0.512, 0.510};
  for (int k = 0; k < 100000; ++k)
    s = m.step(s);
  std::array<jac, 3000> jacobians;
  for (auto &j : jacobians)
  {
    j = m.jacobian(s);
    s = m.step(s);
  }

  constexpr std::size_t first = 1000, last = 2000;
  const double log_abs_B = std::log(std::abs(m.B));
  vec3 normal{2. / 3., 1. / 3., -2. / 3.};
  for (std::size_t k = 0; k < first; ++k)
  {
    normal = m.apply_JinvT(jacobians[k], normal);
    normalize(normal);
  }
  std::array<vec3, last - first + 1> normals;
  std::array<double, last - first> area_increments, log_inverse_stretches;
  normals.front() = normal;
  for (std::size_t k = first; k < last; ++k)
  {
    const auto i = k - first;
    normals[i + 1] = m.apply_JinvT(jacobians[k], normals[i]);
    area_increments[i] = log_abs_B + std::log(normalize(normals[i + 1]));
  }

  vec3 line{-2. / 3., 2. / 3., -1. / 3.};
  vec3 line_at_last{};
  for (std::size_t k = jacobians.size(); k-- > first;)
  {
    line = m.apply_Jinv(jacobians[k], line);
    const double r = normalize(line);
    if (k == last)
      line_at_last = line;
    if (k < last)
      log_inverse_stretches[k - first] = std::log(r);
  }
  const double sin_first = std::abs(dot(normals.front(), line));
  const double sin_last = std::abs(dot(normals.back(), line_at_last));
  REQUIRE(sin_first > 0.);
  REQUIRE(sin_last > 0.);
  const double sum_area = std::accumulate(area_increments.begin(), area_increments.end(), 0.);
  const double sum_log_r = std::accumulate(log_inverse_stretches.begin(), log_inverse_stretches.end(), 0.);
  // The endpoint angle terms account for transporting the line and the plane together.
  CHECK_THAT(sum_area - sum_log_r + std::log(sin_last) - std::log(sin_first),
             Catch::Matchers::WithinAbs((last - first) * log_abs_B, 1e-10));
}

TEST_CASE("Analysis histograms count every measurement and locate the minima", "[analysis]")
{
  const auto &m = reference_maps[0];
  auto opt = options();
  opt.histogram_bins = 1000;
  const auto a = analyze(m, reference_start(map_family::quadratic, 0), opt);
  require_success(a);
  REQUIRE(a.beta1_histogram.has_value());
  REQUIRE(a.beta2_histogram.has_value());
  const auto check = [](const log_histogram &h, double beta)
  {
    REQUIRE(h.counts.size() == 1000);
    REQUIRE(std::accumulate(h.counts.begin(), h.counts.end(), h.below) == 100000);
    const double x = std::sin(beta);
    if (x < 1e-10)
      REQUIRE(h.below > 0);
    else
    {
      REQUIRE(h.below == 0);
      const auto first = std::find_if(h.counts.begin(), h.counts.end(), [](auto count) { return count != 0; });
      REQUIRE(first != h.counts.end());
      const double width = (h.log10_hi - h.log10_lo) / static_cast<double>(h.counts.size());
      const auto bin = std::min(static_cast<std::size_t>(std::floor((std::log10(x) - h.log10_lo) / width)), h.counts.size() - 1);
      REQUIRE(static_cast<std::size_t>(first - h.counts.begin()) == bin);
    }
  };
  check(*a.beta1_histogram, *a.min_beta1);
  check(*a.beta2_histogram, *a.min_beta2);
  opt.histogram_bins = 0;
  const auto no_histograms = analyze(m, reference_start(map_family::quadratic, 0), opt);
  REQUIRE_FALSE(no_histograms.beta1_histogram.has_value());
  REQUIRE_FALSE(no_histograms.beta2_histogram.has_value());
}

TEST_CASE("Analysis without angles keeps the same exponents", "[analysis]")
{
  const auto &m = reference_maps[0];
  auto opt = options();
  const auto s = reference_start(map_family::quadratic, 0);
  const auto with_angles = analyze(m, s, opt);
  require_success(with_angles);
  opt.angles = false;
  const auto without = analyze(m, s, opt);
  REQUIRE(without.orbit_status == status::success);
  REQUIRE_FALSE(without.min_beta1.has_value());
  REQUIRE_FALSE(without.min_beta2.has_value());
  REQUIRE_FALSE(without.min_beta2_prefix.has_value());
  REQUIRE(without.lyapunov_exponents == with_angles.lyapunov_exponents);
  REQUIRE(classify(without, {}) == regime::chaotic);
}

TEST_CASE("Area windows preserve analysis bits and respect segment boundaries", "[analysis][area-windows]")
{
  SECTION("existing fields and overlapping segments")
  {
    const auto m = quadratic(0.05, 0.85, 0.7);
    constexpr vec3 s{0.629, 0.630, 0.628};
    auto opt = options(100000);
    opt.n_transient = 100000;
    opt.segment = 1000000;
    opt.histogram_bins = 64;
    opt.window_length = 4096;
    opt.diagnostics = true;
    opt.sv_gap_product_steps = 50;
    const auto off = analyze(m, s, opt);
    opt.area_windows = {250, 500, 1000, 2000};
    const auto on = analyze(m, s, opt);
    REQUIRE(off.area_final.windows.empty());
    REQUIRE(on.area_final.windows.size() == opt.area_windows.size());
    const auto double_bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
    const auto float_bits = [](float x) { return std::bit_cast<std::uint32_t>(x); };
    const auto check_histograms = [&](const std::optional<log_histogram> &a, const std::optional<log_histogram> &b)
    {
      REQUIRE(a.has_value());
      REQUIRE(b.has_value());
      REQUIRE(double_bits(a->log10_lo) == double_bits(b->log10_lo));
      REQUIRE(double_bits(a->log10_hi) == double_bits(b->log10_hi));
      REQUIRE(a->counts == b->counts);
      REQUIRE(a->below == b->below);
    };
    const auto check_bits = [&](const analysis &a, const analysis &b)
    {
      require_success(a);
      require_success(b);
      REQUIRE(std::ranges::equal(a.lyapunov_exponents, b.lyapunov_exponents, {}, double_bits, double_bits));
      REQUIRE(double_bits(*a.min_beta1) == double_bits(*b.min_beta1));
      REQUIRE(double_bits(*a.min_beta2) == double_bits(*b.min_beta2));
      REQUIRE(a.min_beta2_prefix.has_value());
      REQUIRE(b.min_beta2_prefix.has_value());
      REQUIRE(double_bits(*a.min_beta2_prefix) == double_bits(*b.min_beta2_prefix));
      REQUIRE(std::ranges::equal(a.window_start, b.window_start, {}, double_bits, double_bits));
      REQUIRE(std::ranges::equal(a.window, b.window, {}, float_bits, float_bits));
      check_histograms(a.beta1_histogram, b.beta1_histogram);
      check_histograms(a.beta2_histogram, b.beta2_histogram);
    };
    check_bits(off, on);
    REQUIRE(off.sv_gap_min_prefix == on.sv_gap_min_prefix);
    REQUIRE(off.sv_gap_min_final == on.sv_gap_min_final);
    const auto &d0 = *off.diagnostics;
    const auto &d1 = *on.diagnostics;
    REQUIRE(std::ranges::equal(d0.area_increment, d1.area_increment, {}, float_bits, float_bits));
    REQUIRE(std::ranges::equal(d0.stretch_u, d1.stretch_u, {}, float_bits, float_bits));
    REQUIRE(std::ranges::equal(d0.sin_beta1, d1.sin_beta1, {}, float_bits, float_bits));
    REQUIRE(std::ranges::equal(d0.sin_beta2, d1.sin_beta2, {}, float_bits, float_bits));
    REQUIRE(std::ranges::equal(d0.sv_gap_blocks, d1.sv_gap_blocks, {}, double_bits, double_bits));
    REQUIRE(d0.checkpoints.size() == d1.checkpoints.size());
    for (std::size_t i = 0; i < d0.checkpoints.size(); ++i)
    {
      const auto &c0 = d0.checkpoints[i];
      const auto &c1 = d1.checkpoints[i];
      CHECK(c0.steps == c1.steps);
      CHECK(std::ranges::equal(c0.lyapunov_exponents, c1.lyapunov_exponents, {}, double_bits, double_bits));
      CHECK(double_bits(c0.min_beta1) == double_bits(c1.min_beta1));
      CHECK(double_bits(c0.min_beta2) == double_bits(c1.min_beta2));
      CHECK(double_bits(c0.sv_gap_min) == double_bits(c1.sv_gap_min));
    }

    for (const auto &[angles, segment] : {std::pair{true, 30001}, std::pair{false, 1000000}})
    {
      CAPTURE(angles, segment);
      opt.angles = angles;
      opt.histogram_bins = 0;
      opt.segment = segment;
      const auto split = analyze(m, s, opt);
      REQUIRE(split.orbit_status == status::success);
      REQUIRE(split.area_prefix == on.area_prefix);
      REQUIRE(split.area_final == on.area_final);
      REQUIRE(split.diagnostics->area_rate_argmin == d1.area_rate_argmin);
      REQUIRE(split.sv_gap_min_prefix == on.sv_gap_min_prefix);
      REQUIRE(split.sv_gap_min_final == on.sv_gap_min_final);
    }
  }
  SECTION("prefix ends at exactly the first complete window")
  {
    auto opt = options(30);
    opt.area_windows = {3};
    const auto a = analyze(quadratic(0., 0., 0.125), {}, opt);
    REQUIRE(a.orbit_status == status::success);
    REQUIRE(a.area_prefix.windows[0].min_rate < 0.);
    REQUIRE(a.area_prefix.windows[0].nonpositive == 1);
    REQUIRE(a.area_final.windows[0].nonpositive == 28);
  }
}

TEST_CASE("The beta2 prefix minimum agrees with a shorter analysis", "[analysis][beta2-prefix]")
{
  const auto m = quadratic(0.05, 0.85, 0.7);
  constexpr vec3 s{0.629, 0.630, 0.628};
  // For n = 10, the first excluded state has a smaller angle than the sole prefix state.
  for (const auto n : {100000, 10})
  {
    CAPTURE(n);
    auto opt = options(n);
    opt.segment = 7000;
    if (n == 100000)
      opt.n_transient = 7000;
    const auto full = analyze(m, s, opt);
    opt.n_steps /= 10;
    const auto prefix = analyze(m, s, opt);
    require_success(full);
    require_success(prefix);
    REQUIRE(full.min_beta2_prefix.has_value());
    // The backward vectors differ only by the convergence error after the overlap.
    CHECK_THAT(*full.min_beta2_prefix, Catch::Matchers::WithinRel(*prefix.min_beta2, 1e-12));
    CHECK(*full.min_beta2 < *full.min_beta2_prefix);
    if (n == 100000)
    {
      opt.n_steps = opt.segment;
      const auto first_segment = analyze(m, s, opt);
      require_success(first_segment);
      REQUIRE(*first_segment.min_beta2 > *full.min_beta2_prefix);
    }
  }
}

TEST_CASE("Diagnostics checkpoints agree with the prefix, full run and separate runs", "[analysis]")
{
  const auto &m = reference_maps[0];
  const auto s = reference_start(map_family::quadratic, 0);
  auto opt = options(27180);
  opt.segment = 7000;
  opt.window_length = 5000;
  opt.area_windows = {250, 500};
  opt.sv_gap_product_steps = 30;
  opt.diagnostics = true;
  const auto full = analyze(m, s, opt);
  require_success(full);
  REQUIRE(full.diagnostics.has_value());
  const auto &data = *full.diagnostics;
  const auto steps = data.checkpoints | std::views::transform(&diagnostic_checkpoint::steps);
  constexpr std::array expected_steps{1000, 2000, 2718, 5000, 10000, 20000, 27180};
  REQUIRE(std::ranges::equal(steps, expected_steps));
  const auto bits = [](double value) { return std::bit_cast<std::uint64_t>(value); };
  const auto &final = data.checkpoints.back();
  const auto &prefix = data.checkpoints[2];
  REQUIRE(full.min_beta2_prefix.has_value());
  REQUIRE(full.sv_gap_min_prefix.has_value());
  REQUIRE(full.sv_gap_min_final.has_value());
  CHECK(std::ranges::equal(final.lyapunov_exponents, full.lyapunov_exponents, {}, bits, bits));
  CHECK(bits(final.min_beta1) == bits(*full.min_beta1));
  CHECK(bits(final.min_beta2) == bits(*full.min_beta2));
  CHECK(bits(final.sv_gap_min) == bits(*full.sv_gap_min_final));
  CHECK(bits(prefix.min_beta2) == bits(*full.min_beta2_prefix));
  CHECK(bits(prefix.sv_gap_min) == bits(*full.sv_gap_min_prefix));
  CHECK(prefix.area == full.area_prefix);
  CHECK(final.area == full.area_final);

  for (const auto &checkpoint : data.checkpoints)
  {
    CAPTURE(checkpoint.steps);
    auto shorter_opt = opt;
    shorter_opt.n_steps = checkpoint.steps;
    shorter_opt.window_length = 0;
    shorter_opt.diagnostics = false;
    const auto shorter = analyze(m, s, shorter_opt);
    require_success(shorter);
    CHECK_FALSE(shorter.diagnostics.has_value());
    CHECK(std::ranges::equal(checkpoint.lyapunov_exponents, shorter.lyapunov_exponents, {}, bits, bits));
    CHECK_THAT(checkpoint.min_beta1, Catch::Matchers::WithinRel(*shorter.min_beta1, 1e-12));
    CHECK_THAT(checkpoint.min_beta2, Catch::Matchers::WithinRel(*shorter.min_beta2, 1e-12));
    REQUIRE(shorter.sv_gap_min_final.has_value());
    CHECK(bits(checkpoint.sv_gap_min) == bits(*shorter.sv_gap_min_final));
    CHECK(checkpoint.area == shorter.area_final);
  }

  REQUIRE(data.area_increment.size() == static_cast<std::size_t>(opt.window_length));
  double sum = 0., magnitude = 0.;
  for (const double increment : data.area_increment)
  {
    sum += increment;
    magnitude += std::abs(increment);
  }
  const auto &window = data.checkpoints[3];
  REQUIRE(window.steps == opt.window_length);
  const auto &le = window.lyapunov_exponents;
  // Allow float rounding per increment and rounding in the double sums.
  const double tolerance = std::numeric_limits<float>::epsilon() * magnitude / window.steps + 1e-12;
  CHECK_THAT(sum / window.steps, Catch::Matchers::WithinAbs(le[0] + le[1], tolerance));

  REQUIRE(data.sv_gap_blocks.size() == static_cast<std::size_t>(opt.window_length / opt.sv_gap_product_steps));
  auto state = full.window_start;
  analysis_detail::jacobian_product product(m.B);
  for (const double gap : data.sv_gap_blocks)
  {
    for (std::int64_t step = 0; step < opt.sv_gap_product_steps; ++step)
    {
      const auto j = m.jacobian(state);
      product.push(j.c, j.d);
      state = m.step(state);
    }
    CHECK(bits(gap) == bits(product.gap()));
    product.reset();
  }
}

TEST_CASE("Diagnostics window series agree with saddle fixed point eigenvectors", "[analysis]")
{
  // The origin is exact. The multipliers are 2, 0.75 and 0.5.
  const auto m = cubic(3.25, -2.875, 0.75);
  constexpr vec3 fixed{};
  REQUIRE(m.step(fixed) == fixed);
  auto opt = options(1000);
  opt.window_length = 128;
  opt.diagnostics = true;
  const auto a = analyze(m, fixed, opt);
  require_success(a);
  REQUIRE(a.diagnostics.has_value());
  const auto &data = *a.diagnostics;
  constexpr double mu3 = 0.5;
  const auto j = m.jacobian(fixed);
  vec3 normal{m.B / mu3, mu3 - j.d, 1.};
  vec3 e_ss{1., mu3, mu3 * mu3};
  normalize(normal);
  normalize(e_ss);
  const double expected_sin = std::abs(dot(normal, e_ss));
  const double expected_area = std::log(2. * 0.75);
  const double expected_stretch = std::log(2.);
  // Compare the window samples at their stored float precision.
  for (const auto &[series, expected] : std::array{std::pair{&data.area_increment, expected_area},
                                                   std::pair{&data.stretch_u, expected_stretch}, std::pair{&data.sin_beta2, expected_sin}})
  {
    REQUIRE(series->size() == static_cast<std::size_t>(opt.window_length));
    CHECK(std::ranges::all_of(*series, [expected](float value) { return value == static_cast<float>(expected); }));
  }
  REQUIRE(data.sin_beta1.size() == static_cast<std::size_t>(opt.window_length));
  const auto &final = data.checkpoints.back();
  CHECK_THAT(final.lyapunov_exponents[0], Catch::Matchers::WithinAbs(expected_stretch, 1e-12));
  CHECK_THAT(final.lyapunov_exponents[0] + final.lyapunov_exponents[1], Catch::Matchers::WithinAbs(expected_area, 1e-12));
  CHECK_THAT(std::sin(final.min_beta2), Catch::Matchers::WithinAbs(expected_sin, 1e-12));
}

TEST_CASE("Diagnostics handle an empty prefix and disabled angle and product checks", "[analysis]")
{
  auto opt = options(9);
  opt.window_length = opt.n_steps;
  opt.diagnostics = true;
  opt.angles = false;
  const auto a = analyze(reference_maps[0], sv_gap_start, opt);
  REQUIRE(a.orbit_status == status::success);
  REQUIRE(a.diagnostics.has_value());
  const auto &data = *a.diagnostics;
  CHECK(data.sin_beta1.empty());
  CHECK(data.sin_beta2.empty());
  CHECK(data.sv_gap_blocks.empty());
  REQUIRE(data.checkpoints.size() == 2);
  CHECK(data.checkpoints.front().steps == 0);
  CHECK(std::isnan(data.checkpoints.front().lyapunov_exponents[0]));
  CHECK(data.checkpoints.front().area.windows.empty());
  CHECK(data.checkpoints.back().steps == opt.n_steps);
  for (const auto &checkpoint : data.checkpoints)
  {
    CHECK(std::isnan(checkpoint.min_beta1));
    CHECK(std::isnan(checkpoint.min_beta2));
    CHECK(std::isnan(checkpoint.sv_gap_min));
  }
}

TEST_CASE("The singular-value prefix minimum agrees with shorter products", "[analysis][sv-gap]")
{
  const auto &m = reference_maps[0];
  auto opt = options(100000);
  opt.n_transient = 100000;
  opt.n_relax = 10000;
  opt.sv_gap_product_steps = 50;

  SECTION("Ten thousand measured steps")
  {
    const auto full = analyze(m, sv_gap_start, opt);
    opt.n_steps = 10000;
    const auto prefix = analyze(m, sv_gap_start, opt);
    REQUIRE(full.orbit_status == status::success);
    REQUIRE(prefix.orbit_status == status::success);
    REQUIRE(full.sv_gap_min_prefix.has_value());
    REQUIRE(prefix.sv_gap_min_final.has_value());
    CHECK_THAT(*full.sv_gap_min_prefix, Catch::Matchers::WithinAbs(15.56150, 1e-4));
    CHECK(std::bit_cast<std::uint64_t>(*full.sv_gap_min_prefix) == std::bit_cast<std::uint64_t>(*prefix.sv_gap_min_final));
  }

  SECTION("One product in the prefix")
  {
    opt.n_steps = 500;
    const auto a = analyze(m, sv_gap_start, opt);
    REQUIRE(a.orbit_status == status::success);
    REQUIRE(a.sv_gap_min_prefix.has_value());

    // The second product has a smaller gap and ends beyond the prefix.
    auto state = sv_gap_start;
    REQUIRE(transient(m, state, opt.n_transient + opt.n_relax) == status::success);
    analysis_detail::jacobian_product product(m.B);
    for (int step = 0; step < 50; ++step)
    {
      const auto j = m.jacobian(state);
      product.push(j.c, j.d);
      state = m.step(state);
    }
    CHECK(std::bit_cast<std::uint64_t>(*a.sv_gap_min_prefix) == std::bit_cast<std::uint64_t>(product.gap()));
  }
}

TEST_CASE("Escaped analysis returns NaNs and no partial results", "[analysis]")
{
  auto opt = options();
  opt.window_length = 4096;
  opt.histogram_bins = 1000;
  opt.area_windows = {250, 500};
  const auto a = analyze(reference_maps[0], {5., 5., 5.}, opt);
  REQUIRE(a.orbit_status == status::escaped);
  for (const auto le : a.lyapunov_exponents)
    REQUIRE(std::isnan(le));
  REQUIRE_FALSE(a.min_beta1.has_value());
  REQUIRE_FALSE(a.min_beta2.has_value());
  REQUIRE_FALSE(a.min_beta2_prefix.has_value());
  REQUIRE_FALSE(a.beta1_histogram.has_value());
  REQUIRE_FALSE(a.beta2_histogram.has_value());
  REQUIRE(a.window.empty());
  REQUIRE(a.area_prefix.windows.empty());
  REQUIRE(a.area_final.windows.empty());
  REQUIRE(classify(a, {}) == regime::escaped);
}

TEST_CASE("Stable fixed points are labelled regular", "[analysis]")
{
  const std::array stable{quadratic(-0.31, -0.875), cubic(0.8, -0.875)};
  for (std::uint64_t system = 0; system < stable.size(); ++system)
  {
    CAPTURE(system);
    const vec3 center = system == 0 ? vec3{-0.4, -0.4, -0.4} : vec3{};
    const auto s = initial_condition(seed_for(static_cast<map_family>(system), 0, 0, 0), center, 0.01);
    const auto a = analyze(stable[system], s, options());
    REQUIRE(a.orbit_status == status::success);
    REQUIRE(classify(a, {}) == regime::regular);
    REQUIRE(a.lyapunov_exponents[0] < 0.);
  }
}

TEST_CASE("Analysis reproduces the stable quadratic fixed point exponent and window", "[analysis]")
{
  const auto m = quadratic(-0.06, 0.80);
  const auto s = initial_condition(seed_for(map_family::quadratic, 0, 0, 0), {0.3, 0.3, 0.3}, 0.01);
  auto opt = options(100000);
  opt.window_length = 64;
  opt.histogram_bins = 10;
  const auto labelled = label_orbit(m, s, opt, {});
  const auto &a = labelled.result;
  REQUIRE(a.orbit_status == status::success);
  // Known-answer exponent log(0.9696192...) = -0.0308518663; requested margin is 1e-8.
  REQUIRE(a.lyapunov_exponents[0] == Catch::Approx(-0.0308518663).margin(1e-8));
  REQUIRE(a.window.size() == 64);
  for (const auto sample : a.window)
    REQUIRE(sample == 0.3f);
  REQUIRE(labelled.label == regime::regular);
  REQUIRE(a.min_beta1.has_value());
  REQUIRE(a.beta1_histogram.has_value());
  REQUIRE_FALSE(a.min_beta2.has_value());
  REQUIRE_FALSE(a.beta2_histogram.has_value());
  REQUIRE_FALSE(a.min_beta2_prefix.has_value());
}

TEST_CASE("An index-2 signature classifies as pseudohyperbolic", "[analysis]")
{
  analysis a{};
  a.orbit_status = status::success;
  a.lyapunov_exponents = {0.01, 0.0095, -0.37};
  a.min_beta2 = 0.1;
  REQUIRE(classify(a, {}) == regime::pseudohyperbolic);
}

TEST_CASE("A quadratic fixed point with unresolved beta2 classifies as hyperbolic", "[analysis]")
{
  const auto m = quadratic(0.2578125, 0.5625, 0.84375);
  constexpr vec3 s{0.75, 0.75, 0.75};
  REQUIRE(m.step(s) == s);
  const auto opt = options();
  label_options label_settings;
  label_settings.confirm_steps = 0;
  const auto result = analyze(m, s, opt);
  require_success(result);
  CAPTURE(result.lyapunov_exponents, *result.min_beta1, *result.min_beta2);
  CHECK(classify(result, label_settings) == regime::hyperbolic);
  REQUIRE(label_orbit(m, s, opt, label_settings).label == regime::hyperbolic);
}

TEST_CASE("The PH rule takes priority over the index-1 hyperbolic rule", "[analysis]")
{
  analysis result{};
  result.orbit_status = status::success;
  result.lyapunov_exponents = {0.69, -0.29, -0.69};
  result.min_beta1 = result.min_beta2 = 0.1;
  REQUIRE(classify(result, {}) == regime::pseudohyperbolic);
}

TEST_CASE("A NaN beta2 gap leaves the angle unresolved", "[analysis]")
{
  analysis result{};
  result.orbit_status = status::success;
  result.lyapunov_exponents = {0.4, -0.1, std::numeric_limits<double>::quiet_NaN()};
  result.min_beta2 = 0.1;
  CHECK(classify(result, {}) == regime::chaotic);
  clear_unresolved_angles(result, {});
  REQUIRE_FALSE(result.min_beta2.has_value());
}

TEST_CASE("A cubic fixed point with three expanding multipliers classifies as chaotic", "[analysis]")
{
  const auto m = cubic(4.75, -7.375, 3.75);
  constexpr vec3 s{};
  REQUIRE(m.step(s) == s);
  label_options label_settings;
  label_settings.confirm_steps = 0;
  const auto labelled = label_orbit(m, s, options(), label_settings);
  require_success(labelled.result);
  const auto &le = labelled.result.lyapunov_exponents;
  CAPTURE(le);
  // The fixed point multipliers are 2, 1.5 and 1.25. Allow 1e-10 for rounding in the measured sums.
  CHECK_THAT(le[0], Catch::Matchers::WithinAbs(std::log(2.), 1e-10));
  CHECK_THAT(le[1], Catch::Matchers::WithinAbs(std::log(1.5), 1e-10));
  CHECK_THAT(le[2], Catch::Matchers::WithinAbs(std::log(1.25), 1e-10));
  REQUIRE(labelled.label == regime::chaotic);
}

TEST_CASE("Analysis starting near a saddle is not mistaken for a fixed point", "[analysis]")
{
  const auto a = analyze(reference_maps[1], {1e-13, 1e-13, 1e-13}, analysis_options{});
  REQUIRE(a.orbit_status == status::success);
}

TEST_CASE("Analysis options validation names invalid fields", "[analysis]")
{
  analysis_options opt;
  SECTION("defaults are valid")
  {
    REQUIRE(validate(opt).empty());
    return;
  }
  std::string field;
  SECTION("negative transient")
  {
    opt.n_transient = -1;
    field = "n_transient";
  }
  SECTION("insufficient relaxation")
  {
    opt.n_relax = 9999;
    field = "n_relax";
  }
  SECTION("zero measurement length")
  {
    opt.n_steps = 0;
    field = "n_steps";
  }
  SECTION("zero segment length")
  {
    opt.segment = 0;
    field = "segment";
  }
  SECTION("window longer than measurement")
  {
    opt.window_length = opt.n_steps + 1;
    field = "window_length";
  }
  SECTION("histograms without angles")
  {
    opt.histogram_bins = 10;
    opt.angles = false;
    field = "histogram_bins";
  }
  const auto message = validate(opt);
  REQUIRE_FALSE(message.empty());
  REQUIRE(message.find(field) != std::string::npos);
}

TEST_CASE("Reference analyses classify as pseudohyperbolic", "[analysis]")
{
  for (std::uint64_t system = 0; system < reference_maps.size(); ++system)
  {
    CAPTURE(system);
    const auto a = analyze(reference_maps[system], reference_start(static_cast<map_family>(system), 0), options());
    require_success(a);
    REQUIRE(classify(a, {}) == regime::pseudohyperbolic);
  }
}

TEST_CASE("Reference angles and regimes reproduce over eight attempts", "[analysis][slow]")
{
  for (std::uint64_t system = 0; system < reference_maps.size(); ++system)
    for (std::uint64_t attempt = 0; attempt < 8; ++attempt)
    {
      CAPTURE(system, attempt);
      const auto a = analyze(reference_maps[system], reference_start(static_cast<map_family>(system), attempt), options(1000000));
      require_success(a);
      INFO(std::setprecision(17) << "beta1=" << *a.min_beta1 << ", beta2=" << *a.min_beta2);
      if (system == 0)
      {
        // Measured quadratic beta2 is 0.08418 to 0.08487; requested bounds [0.082,0.087].
        REQUIRE(*a.min_beta2 >= 0.082);
        REQUIRE(*a.min_beta2 <= 0.087);
      }
      else
      {
        // Measured twins beta2 is 0.07400 to 0.07631; requested bounds [0.072,0.078].
        REQUIRE(*a.min_beta2 >= 0.072);
        REQUIRE(*a.min_beta2 <= 0.078);
      }
      // Measured beta1 at most 1.1e-4 (quadratic) and 3.9e-5 (twins); bound 1e-3.
      REQUIRE(*a.min_beta1 < 1e-3);
      REQUIRE(classify(a, {}) == regime::pseudohyperbolic);
    }
}

TEST_CASE("Cubic Fig 9 reference has tangencies and classifies as chaotic", "[analysis][slow]")
{
  const auto m = cubic(-0.92, 0.9);
  for (std::uint64_t attempt = 0; attempt < 8; ++attempt)
  {
    CAPTURE(attempt);
    const auto a = analyze(m, reference_start(map_family::cubic, attempt), options(1000000));
    require_success(a);
    INFO(std::setprecision(17) << "beta2=" << *a.min_beta2);
    // The map parameters come from Fig. 9 of the twins paper (Chaos 2022). Measured beta2 is at most 6e-5.
    REQUIRE(*a.min_beta2 < 1e-4);
    REQUIRE(classify(a, {}) == regime::chaotic);
  }
}

TEST_CASE("Analysis samples angles at the first measured point", "[analysis]")
{
  const auto &m = reference_maps[0];
  auto s = reference_start(map_family::quadratic, 0);
  analysis_options opt;
  opt.n_steps = opt.segment = 1;
  REQUIRE(transient(m, s, opt.n_transient) == status::success);
  vec3 e_u{1. / 3., 2. / 3., 2. / 3.};
  vec3 n_cu{2. / 3., 1. / 3., -2. / 3.};
  for (std::int64_t i = 0; i < opt.n_relax; ++i)
  {
    const auto j = m.jacobian(s);
    e_u = m.apply_J(j, e_u);
    normalize(e_u);
    n_cu = m.apply_JinvT(j, n_cu);
    normalize(n_cu);
    s = m.step(s);
  }
  std::vector<jac> jacobians;
  for (std::int64_t i = 0; i <= opt.n_relax; ++i)
  {
    jacobians.push_back(m.jacobian(s));
    s = m.step(s);
  }
  vec3 e_ss{-2. / 3., 2. / 3., -1. / 3.};
  vec3 n_cs{1. / 3., 2. / 3., 2. / 3.};
  for (auto it = jacobians.rbegin(); it != jacobians.rend(); ++it)
  {
    e_ss = m.apply_Jinv(*it, e_ss);
    normalize(e_ss);
    n_cs = m.apply_JT(*it, n_cs);
    normalize(n_cs);
  }
  const double beta1 = std::asin(std::abs(dot(e_u, n_cs)));
  const double beta2 = std::asin(std::abs(dot(n_cu, e_ss)));
  const auto a = analyze(m, reference_start(map_family::quadratic, 0), opt);
  require_success(a);
  REQUIRE_FALSE(a.min_beta2_prefix.has_value());
  INFO(std::setprecision(17) << "beta1=" << *a.min_beta1 << ", expected=" << beta1 << ", beta2=" << *a.min_beta2 << ", expected=" << beta2);
  // The plain-loop reference uses the same p_0; requested sampling-index tolerance is 1e-12.
  REQUIRE(std::abs(*a.min_beta1 - beta1) < 1e-12);
  REQUIRE(std::abs(*a.min_beta2 - beta2) < 1e-12);
}

TEST_CASE("Confirmation rejects a provisional pseudohyperbolic Fig 9 orbit", "[analysis][slow]")
{
  const auto m = cubic(-0.92, 0.9);
  const auto s = reference_start(map_family::cubic, 25);
  const analysis_options opt;
  const label_options label_settings;
  const auto short_run = analyze(m, s, opt);
  require_success(short_run);
  INFO(std::setprecision(17) << "short beta2=" << *short_run.min_beta2);
  REQUIRE(classify(short_run, label_settings) == regime::pseudohyperbolic);
  const auto confirmed = label_orbit(m, s, opt, label_settings);
  require_success(confirmed.result);
  INFO(std::setprecision(17) << "confirmed beta2=" << *confirmed.result.min_beta2);
  REQUIRE(confirmed.label == regime::chaotic);
  REQUIRE_FALSE(confirmed.beta2_unresolved.has_value());
  REQUIRE_FALSE(confirmed.area_screen.has_value());
}

TEST_CASE("Confirmation preserves both reference pseudohyperbolic labels", "[analysis][slow]")
{
  for (std::uint64_t system = 0; system < reference_maps.size(); ++system)
  {
    CAPTURE(system);
    analysis_options opt;
    opt.area_windows = {250, 500, 1000, 2000};
    const auto confirmed = label_orbit(reference_maps[system], reference_start(static_cast<map_family>(system), 0), opt, {});
    require_success(confirmed.result);
    INFO(std::setprecision(17) << "confirmed beta2=" << *confirmed.result.min_beta2);
    REQUIRE(confirmed.label == regime::pseudohyperbolic);
  }
}

TEST_CASE("Disabling confirmation preserves the initial analysis exactly", "[analysis]")
{
  const auto &m = reference_maps[0];
  const auto s = reference_start(map_family::quadratic, 0);
  auto opt = options(100000);
  opt.area_windows = {250, 500, 1000, 2000};
  label_options label_settings;
  label_settings.confirm_steps = 0;
  const auto a = analyze(m, s, opt);
  const auto labelled = label_orbit(m, s, opt, label_settings);
  require_success(a);
  require_success(labelled.result);
  REQUIRE(labelled.label == classify(a, label_settings));
  CHECK(labelled.beta2_unresolved == false);
  CHECK(labelled.area_screen == area_screen::clear);
  REQUIRE(labelled.result.lyapunov_exponents == a.lyapunov_exponents);
  REQUIRE(labelled.result.min_beta1 == a.min_beta1);
  REQUIRE(labelled.result.min_beta2 == a.min_beta2);
}

TEST_CASE("A missing uniformity check makes the final label chaotic", "[analysis][ph-checks]")
{
  label_options label_settings;
  label_settings.confirm_steps = 0;
  SECTION("area windows disabled")
  {
    const auto m = reference_maps[0];
    const auto s = reference_start(map_family::quadratic, 0);
    const auto labelled = label_orbit(m, s, options(), label_settings);
    REQUIRE(classify(labelled.result, label_settings) == regime::pseudohyperbolic);
    CHECK(labelled.beta2_unresolved == false);
    CHECK(labelled.area_screen == area_screen::unresolved);
    CHECK(labelled.label == regime::chaotic);
  }
  SECTION("missing angle prefix")
  {
    // The fixed point has multipliers 2, 0.75 and 0.5. Nine steps give an empty prefix.
    const auto m = cubic(3.25, -2.875, 0.75);
    const auto labelled = label_orbit(m, {}, options(9), label_settings);
    REQUIRE(classify(labelled.result, label_settings) == regime::pseudohyperbolic);
    CHECK_FALSE(labelled.beta2_unresolved.has_value());
    CHECK(labelled.area_screen == area_screen::unresolved);
    CHECK(labelled.label == regime::chaotic);
  }
}

TEST_CASE("Pseudohyperbolic confirmation uses the custom horizon", "[analysis]")
{
  const auto &m = reference_maps[0];
  const auto s = reference_start(map_family::quadratic, 0);
  auto opt = options(100000);
  opt.histogram_bins = 1000;
  label_options label_settings;
  label_settings.confirm_steps = 200000;
  const auto confirmed = label_orbit(m, s, opt, label_settings);
  require_success(confirmed.result);
  REQUIRE(confirmed.result.beta1_histogram.has_value());
  const auto &h = *confirmed.result.beta1_histogram;
  REQUIRE(std::accumulate(h.counts.begin(), h.counts.end(), h.below) == 200000);
}

namespace
{
  constexpr std::array area_maps{quadratic(0.08544, 0.7463, 0.7), quadratic(0.1944, 0.8008, 0.5)};
  constexpr std::array area_starts{vec3{0.59763194798931096, 0.58487441928787243, 0.59223090838682602},
                                   vec3{0.62299180298290435, 0.61023427428146582, 0.61759076338041941}};
  constexpr std::array<std::int64_t, 4> area_lengths{250, 500, 1000, 2000};

  analysis_options area_options(std::int64_t steps)
  {
    auto opt = options(steps);
    opt.n_transient = 100000;
    opt.area_windows.assign(area_lengths.begin(), area_lengths.end());
    return opt;
  }
} // namespace

TEST_CASE("Area windows include ties, overlap and A(0)", "[analysis][area-windows]")
{
  const std::vector<std::int64_t> lengths{2, 3};
  analysis_detail::area_window_tracker tracker(lengths);
  constexpr std::array increments{1., -3., 1., 1., 1., 1., -1., 2.};
  for (const auto [i, increment] : increments | std::views::enumerate)
  {
    tracker.push(increment);
    const auto n = i + 1;
    if (n != 1 && n != 4 && n != 8)
      continue;
    CAPTURE(n);
    const auto stats = tracker.statistics();
    const auto argmin = tracker.argmin();
    if (n == 1)
    {
      for (std::size_t k = 0; k < lengths.size(); ++k)
      {
        CHECK(std::isnan(stats.windows[k].min_rate));
        CHECK(stats.windows[k].nonpositive == 0);
        CHECK_FALSE(argmin[k].has_value());
      }
      CHECK(stats.drawdown == 0.);
    }
    else
    {
      CHECK(stats.windows[0].min_rate == -1.);
      CHECK(stats.windows[1].min_rate == -1. / 3.);
      CHECK(stats.windows[0].nonpositive == (n == 4 ? 2 : 3));
      CHECK(stats.windows[1].nonpositive == 2);
      CHECK(argmin[0] == 2);
      CHECK(argmin[1] == 3);
      CHECK(stats.drawdown == 3.);
    }
  }

  const std::vector<std::int64_t> constant_lengths{2, 4};
  for (const auto increment : {0.25, -0.25})
  {
    CAPTURE(increment);
    analysis_detail::area_window_tracker constant(constant_lengths);
    for (int k = 0; k < 16; ++k)
      constant.push(increment);
    const auto stats = constant.statistics();
    const auto argmin = constant.argmin();
    for (std::size_t i = 0; i < constant_lengths.size(); ++i)
    {
      CHECK(stats.windows[i].min_rate == increment);
      CHECK(stats.windows[i].nonpositive == (increment < 0. ? 16 - constant_lengths[i] + 1 : 0));
      CHECK(argmin[i] == constant_lengths[i]);
    }
    CHECK(stats.drawdown == (increment < 0. ? 4. : 0.));
  }
}

TEST_CASE("Analysis reproduces reference area windows", "[analysis][area-windows]")
{
  constexpr double prefix_rates[2][4]{{6.432705805e-03, 1.235220718e-02, 1.388863814e-02, 1.527631878e-02},
                                      {-7.078439484e-03, -5.048628711e-03, -2.318679144e-03, 1.542253372e-03}};
  constexpr double final_rates[2][4]{{6.355455078e-03, 1.211372044e-02, 1.383194746e-02, 1.504482046e-02},
                                     {-7.166657878e-03, -5.048628711e-03, -2.318679144e-03, 1.542253372e-03}};
  constexpr std::int64_t prefix_counts[2][4]{{0, 0, 0, 0}, {6277, 936, 141, 0}};
  constexpr std::int64_t final_counts[2][4]{{0, 0, 0, 0}, {47139, 3253, 147, 0}};
  constexpr std::int64_t argmin[2][4]{{698854, 959472, 179216, 952142}, {591221, 25164, 11868, 8232}};
  constexpr double prefix_drawdowns[]{1.889761766, 2.760753464};
  constexpr double final_drawdowns[]{1.892252565, 2.760753464};
  constexpr double mean_rates[]{0.016905989, 0.007375894};
  auto opt = area_options(1000000);
  opt.angles = false;
  opt.diagnostics = true;
  for (std::size_t p = 0; p < area_maps.size(); ++p)
  {
    CAPTURE(p);
    const auto a = analyze(area_maps[p], area_starts[p], opt);
    REQUIRE(a.orbit_status == status::success);
    CHECK_THAT(a.lyapunov_exponents[0] + a.lyapunov_exponents[1], Catch::Matchers::WithinAbs(mean_rates[p], 5e-10));
    REQUIRE(a.area_prefix.windows.size() == area_lengths.size());
    REQUIRE(a.area_final.windows.size() == area_lengths.size());
    REQUIRE(a.diagnostics->area_rate_argmin.size() == area_lengths.size());
    for (std::size_t i = 0; i < area_lengths.size(); ++i)
    {
      CAPTURE(area_lengths[i]);
      CHECK_THAT(a.area_prefix.windows[i].min_rate, Catch::Matchers::WithinAbs(prefix_rates[p][i], 1e-11));
      CHECK_THAT(a.area_final.windows[i].min_rate, Catch::Matchers::WithinAbs(final_rates[p][i], 1e-11));
      CHECK(a.area_prefix.windows[i].nonpositive == prefix_counts[p][i]);
      CHECK(a.area_final.windows[i].nonpositive == final_counts[p][i]);
      CHECK(a.diagnostics->area_rate_argmin[i] == argmin[p][i]);
    }
    CHECK_THAT(a.area_prefix.drawdown, Catch::Matchers::WithinAbs(prefix_drawdowns[p], 1e-8));
    CHECK_THAT(a.area_final.drawdown, Catch::Matchers::WithinAbs(final_drawdowns[p], 1e-8));
  }
}

TEST_CASE("Area screen uses inclusive thresholds at the configured windows", "[analysis][area-screen]")
{
  analysis_options opt;
  opt.area_windows = {500, 1000};
  const label_options lab;
  labelled_orbit orbit{};
  orbit.result.area_prefix.windows = {{0.004, 0}, {0.125, 0}};
  orbit.result.area_final.windows = {{lab.area_rate_min, 0}, {0.09375, 0}};
  auto &final = orbit.result.area_final.windows;
  auto &prefix = orbit.result.area_prefix.windows;

  auto expected = area_screen::unresolved;
  SECTION("A nonpositive long window takes precedence")
  {
    final[1].nonpositive = 1;
    expected = area_screen::long_contraction;
  }
  SECTION("Both comparisons include equality") { expected = area_screen::clear; }
  SECTION("The rate falls just below its threshold") { final[0].min_rate = std::nextafter(lab.area_rate_min, 0.); }
  SECTION("The ratio falls just below its threshold") { final[1].min_rate = std::nextafter(final[1].min_rate, 0.); }
  SECTION("Exchanging the windows fails the ratio")
  {
    std::swap(prefix[0], prefix[1]);
    std::swap(final[0], final[1]);
  }
  label_detail::set_flags(orbit, opt, lab);
  CHECK(orbit.area_screen == expected);
}

TEST_CASE("The area screen separates the reference orbits at confirmation", "[analysis][area-screen]")
{
  const auto opt = area_options(100000);
  label_options lab;
  lab.confirm_steps = 1000000;
  for (std::size_t i = 0; i < area_maps.size(); ++i)
  {
    CAPTURE(i);
    const auto pilot = label_detail::run_analysis(area_maps[i], area_starts[i], opt, lab, label_detail::run_role::pilot);
    CHECK(pilot.label == regime::pseudohyperbolic);
    CHECK_FALSE(pilot.area_screen.has_value());
    const auto a = label_orbit(area_maps[i], area_starts[i], opt, lab);
    REQUIRE(a.n_steps == lab.confirm_steps);
    REQUIRE(classify(a.result, lab) == regime::pseudohyperbolic);
    CHECK(a.beta2_unresolved == false);
    CHECK(a.area_screen == (i == 0 ? area_screen::clear : area_screen::long_contraction));
    CHECK(a.label == (i == 0 ? regime::pseudohyperbolic : regime::chaotic));
    CHECK(a.result.area_final.windows[2].nonpositive == (i == 0 ? 0 : 147));
  }

  lab.area_rate_min = 0.1;
  const auto unresolved = label_orbit(area_maps[0], area_starts[0], opt, lab);
  CHECK(unresolved.area_screen == area_screen::unresolved);
  CHECK(unresolved.beta2_unresolved == false);
  CHECK(unresolved.label == regime::chaotic);

  auto without_angles = opt;
  without_angles.angles = false;
  const auto chaotic = label_detail::run_analysis(area_maps[0], area_starts[0], without_angles, lab, label_detail::run_role::decides_label);
  CHECK(chaotic.label == regime::chaotic);
  CHECK_FALSE(chaotic.area_screen.has_value());
}

TEST_CASE("Every sampled singular-value product bounds the area of E^cu", "[analysis][sv-windows]")
{
  constexpr std::int64_t steps = 20000;
  const auto &m = area_maps[0];
  const auto opt = area_options(steps);
  auto state = area_starts[0];
  REQUIRE(transient(m, state, opt.n_transient) == status::success);
  analysis_detail::forward_sweep forward{state};
  for (std::int64_t k = 0; k < opt.n_relax; ++k)
    forward.step(m, m.jacobian(forward.state));
  const double log_abs_B = std::log(std::abs(m.B));
  analysis_detail::area_window_tracker area(opt.area_windows);
  std::vector<double> prefix_sum(steps + 1);
  std::vector<jac> jacobians;
  for (std::int64_t k = 1; k <= steps; ++k)
  {
    const auto j = m.jacobian(forward.state);
    jacobians.push_back(j);
    const auto norms = forward.step(m, j);
    area.push(log_abs_B + std::log(norms[1]));
    prefix_sum[k] = area.sum();
  }

  for (const auto length : area_lengths)
  {
    CAPTURE(length);
    analysis_detail::sv_window_tracker tracker(length, m.B);
    const auto stride = length / 8;
    for (std::int64_t k = 1; k <= steps; ++k)
    {
      const auto window = tracker.push(jacobians[k - 1], prefix_sum[k - 1], prefix_sum[k]);
      const bool expected = k >= length && (k - length) % stride == 0;
      if (window.has_value() != expected)
      {
        CAPTURE(k);
        FAIL("A product finished at the wrong step");
      }
      if (window)
      {
        CAPTURE(k);
        const auto gain = prefix_sum[k] - prefix_sum[k - length];
        CHECK(std::bit_cast<std::uint64_t>(window->log_ecu) == std::bit_cast<std::uint64_t>(gain));
        CHECK(gain <= window->log_area + 1e-9);
      }
    }
  }
}

TEST_CASE("Point diagnostics reproduce reference singular-value window minima", "[analysis][sv-windows]")
{
  constexpr std::int64_t counts[]{3218, 1605, 793, 393};
  constexpr double ecu_rates[2][4]{{0.0065209451656633062, 0.012778649747838359, 0.014698159173548447, 0.015636735574160524},
                                   {-0.0064950953566884099, -0.0035636825295164839, 0.00012559043973921292, 0.0021970658873619298}};
  constexpr double area_rates[2][4]{{9.415184381e-03, 1.366768722e-02, 1.513252970e-02, 1.566752409e-02},
                                    {-5.155669080e-03, -2.942514020e-03, 7.345825497e-04, 2.642843609e-03}};
  constexpr double gap_rates[2][4]{{3.478626858e-01, 3.600508023e-01, 3.657257393e-01, 3.691886046e-01},
                                   {6.020872330e-01, 6.130008456e-01, 6.243624059e-01, 6.310249877e-01}};
  auto opt = area_options(100000);
  opt.diagnostics = true;
  opt.segment = 30001;
  for (std::size_t p = 0; p < area_maps.size(); ++p)
  {
    CAPTURE(p);
    const auto a = analyze(area_maps[p], area_starts[p], opt);
    REQUIRE(a.orbit_status == status::success);
    const auto &checkpoints = a.diagnostics->checkpoints;
    REQUIRE(checkpoints.back().steps == 100000);
    for (const auto &checkpoint : checkpoints)
    {
      CAPTURE(checkpoint.steps);
      REQUIRE(checkpoint.sv_windows.size() == area_lengths.size());
      for (std::size_t i = 0; i < area_lengths.size(); ++i)
      {
        const auto length = area_lengths[i];
        const auto &s = checkpoint.sv_windows[i];
        CAPTURE(length);
        CHECK(s.count == (checkpoint.steps < length ? 0 : 1 + (checkpoint.steps - length) / (length / 8)));
        if (s.count == 0)
        {
          CHECK(std::isnan(s.min_ecu_rate));
          CHECK(std::isnan(s.min_area_rate));
          CHECK(std::isnan(s.min_gap_rate));
        }
        else
        {
          CHECK(checkpoint.area.windows[i].min_rate <= s.min_ecu_rate);
          CHECK(s.min_ecu_rate <= s.min_area_rate + 1e-9);
          CHECK(s.min_gap_rate >= 0.);
        }
      }
    }
    for (std::size_t i = 0; i < area_lengths.size(); ++i)
    {
      CAPTURE(area_lengths[i]);
      const auto &s = checkpoints.back().sv_windows[i];
      CHECK(s.count == counts[i]);
      CHECK_THAT(s.min_ecu_rate, Catch::Matchers::WithinAbs(ecu_rates[p][i], 1e-12));
      CHECK_THAT(s.min_area_rate, Catch::Matchers::WithinAbs(area_rates[p][i], 1e-9));
      CHECK_THAT(s.min_gap_rate, Catch::Matchers::WithinAbs(gap_rates[p][i], 1e-9));
    }
    if (p == 1)
    {
      CHECK(checkpoints.back().sv_windows[2].min_area_rate > 0.);
      CHECK_THAT(a.area_final.windows[2].min_rate, Catch::Matchers::WithinAbs(-2.318679144e-03, 1e-11));
    }
  }
}

TEST_CASE("Point diagnostics clamp the zero gap of the origin", "[analysis][sv-windows]")
{
  auto opt = options(5000);
  opt.angles = false;
  opt.diagnostics = true;
  opt.area_windows = {500};
  // J^500 = B^166 J^2, so the two smaller singular values are equal.
  const auto a = analyze(quadratic(0., 0., 0.7), {}, opt);
  REQUIRE(a.orbit_status == status::success);
  const auto &stats = a.diagnostics->checkpoints.back().sv_windows.front();
  REQUIRE(stats.count > 0);
  CHECK(stats.min_gap_rate == 0.);
}
