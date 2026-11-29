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
    label_options label_settings;
    label_settings.confirm_steps = 1000000;
    const auto a = label_orbit(m, s, opt, label_settings);
    const auto b = label_orbit(m, {-s[0], -s[1], -s[2]}, opt, label_settings);
    REQUIRE(a.label == regime::pseudohyperbolic);
    REQUIRE(b.label == a.label);
    REQUIRE(a.n_steps == label_settings.confirm_steps);
    REQUIRE(b.n_steps == a.n_steps);
    REQUIRE(a.area_checks.size() == label_settings.area_margin_fractions.size());
    REQUIRE(b.area_checks.size() == a.area_checks.size());
    const auto bits = [](double x) { return std::bit_cast<std::uint64_t>(x); };
    for (std::size_t i = 0; i < a.area_checks.size(); ++i)
    {
      CAPTURE(i);
      REQUIRE(a.area_checks[i].has_value());
      REQUIRE(b.area_checks[i].has_value());
      CHECK(bits(a.area_checks[i]->margin) == bits(b.area_checks[i]->margin));
      CHECK(a.area_checks[i]->gap == b.area_checks[i]->gap);
    }
    REQUIRE(a.result.min_beta2_prefix.has_value());
    REQUIRE(b.result.min_beta2_prefix.has_value());
    CHECK(bits(*a.result.min_beta2_prefix) == bits(*b.result.min_beta2_prefix));
    REQUIRE(a.beta2_unresolved.has_value());
    REQUIRE(a.area_drift.has_value());
    CHECK(a.beta2_unresolved == b.beta2_unresolved);
    CHECK(a.area_drift == b.area_drift);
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

TEST_CASE("Area record gaps count strict records and the open gap", "[analysis][area-gaps]")
{
  constexpr std::array increments{1., -3., 1., 1., 1., 1., -1., 2.};
  analysis_detail::area_gap_tracker zero(0.), margin(0.5), tie(0.25);
  for (std::int64_t k = 1; k <= std::ssize(increments); ++k)
  {
    zero.push(increments[k - 1], k);
    margin.push(increments[k - 1], k);
    tie.push(0.25, k);
    REQUIRE(tie.gap(k) == k);
    if (k == 4)
      REQUIRE(zero.gap(k) == 3);
  }
  REQUIRE(zero.gap(8) == 5);
  REQUIRE(margin.gap(8) == 7);

  // Each tiny increment makes a record, even though 1.0 + 0x1p-54 rounds to 1.0.
  analysis_detail::area_gap_tracker tiny(0.);
  tiny.push(1.0, 1);
  tiny.push(0x1p-54, 2);
  tiny.push(0x1p-54, 3);
  REQUIRE(tiny.gap(3) == 1);
}

TEST_CASE("Analysis reproduces reference area record gaps", "[analysis][area-gaps]")
{
  auto opt = options(100000);
  opt.n_transient = 100000;
  opt.n_relax = 10000;
  SECTION("B = 0.5")
  {
    opt.area_margins = {0.0};
    const auto a = analyze(quadratic(0.1912, 0.8008, 0.5), {0.613, 0.614, 0.612}, opt);
    REQUIRE(a.orbit_status == status::success);
    REQUIRE(a.area_gaps.size() == 1);
    CHECK(a.area_gaps.front().prefix == 139);
    CHECK(a.area_gaps.front().final == 193);
  }
  SECTION("B = 0.7")
  {
    const auto m = quadratic(-0.02, 0.85, 0.7);
    constexpr vec3 s{0.511, 0.512, 0.510};
    opt.area_margins = {0.0, 0.003};
    const auto a = analyze(m, s, opt);
    REQUIRE(a.orbit_status == status::success);
    REQUIRE(a.area_gaps.size() == 2);
    CHECK(a.area_gaps[0].prefix == 86);
    CHECK(a.area_gaps[0].final == 86);
    CHECK(a.area_gaps[1].prefix == 88);
    CHECK(a.area_gaps[1].final == 90);
  }
}

TEST_CASE("Area gaps preserve analysis bits and respect segment boundaries", "[analysis][area-gaps]")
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
    REQUIRE(opt.area_margins.empty());
    const auto off = analyze(m, s, opt);
    opt.area_margins = {0., 0.003};
    const auto on = analyze(m, s, opt);
    REQUIRE(off.area_gaps.empty());
    REQUIRE(on.area_gaps.size() == opt.area_margins.size());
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

    opt.sv_gap_product_steps = 50;
    const auto with_sv = analyze(m, s, opt);
    check_bits(on, with_sv);
    REQUIRE(on.area_gaps == with_sv.area_gaps);
    REQUIRE_FALSE(on.sv_gap_min_prefix.has_value());
    REQUIRE_FALSE(on.sv_gap_min_final.has_value());
    REQUIRE(with_sv.sv_gap_min_prefix.has_value());
    REQUIRE(with_sv.sv_gap_min_final.has_value());

    // Check segment boundaries before the prefix and inside a Jacobian product.
    for (const auto segment : {7000, 7001})
    {
      CAPTURE(segment);
      opt.segment = segment;
      const auto split = analyze(m, s, opt);
      REQUIRE(split.orbit_status == status::success);
      REQUIRE(split.area_gaps == on.area_gaps);
      REQUIRE(split.sv_gap_min_prefix == with_sv.sv_gap_min_prefix);
      REQUIRE(split.sv_gap_min_final == with_sv.sv_gap_min_final);
    }
  }
  SECTION("prefix with no records")
  {
    // At the origin this map has ||J^-T|| = 1/B, so no area increment can make a record.
    auto opt = options(19);
    opt.area_margins = {0.0};
    const auto a = analyze(quadratic(0., 0., 0.125), {}, opt);
    REQUIRE(a.orbit_status == status::success);
    REQUIRE(a.area_gaps == std::vector{area_gap{1, 19}});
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
  opt.area_margins = {0., 0.002};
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
  for (std::size_t k = 0; k < opt.area_margins.size(); ++k)
  {
    CHECK(prefix.area_gaps[k] == full.area_gaps[k].prefix);
    CHECK(final.area_gaps[k] == full.area_gaps[k].final);
  }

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
    for (std::size_t k = 0; k < opt.area_margins.size(); ++k)
      CHECK(checkpoint.area_gaps[k] == shorter.area_gaps[k].final);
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
  opt.area_margins = {0.};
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
  CHECK(data.checkpoints.front().area_gaps == std::vector<std::int64_t>{0});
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
  opt.area_margins = {0.0};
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
  REQUIRE(a.area_gaps.empty());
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
  REQUIRE_FALSE(confirmed.area_drift.has_value());
}

TEST_CASE("Confirmation preserves both reference pseudohyperbolic labels", "[analysis][slow]")
{
  for (std::uint64_t system = 0; system < reference_maps.size(); ++system)
  {
    CAPTURE(system);
    const auto confirmed =
        label_orbit(reference_maps[system], reference_start(static_cast<map_family>(system), 0), analysis_options{}, label_options{});
    require_success(confirmed.result);
    INFO(std::setprecision(17) << "confirmed beta2=" << *confirmed.result.min_beta2);
    REQUIRE(confirmed.label == regime::pseudohyperbolic);
  }
}

TEST_CASE("Disabling confirmation preserves the initial analysis exactly", "[analysis]")
{
  const auto &m = reference_maps[0];
  const auto s = reference_start(map_family::quadratic, 0);
  const auto opt = options(100000);
  label_options label_settings;
  label_settings.confirm_steps = 0;
  label_settings.area_margin_decide = 0.;
  const auto a = analyze(m, s, opt);
  const auto labelled = label_orbit(m, s, opt, label_settings);
  require_success(a);
  require_success(labelled.result);
  REQUIRE(labelled.label == classify(a, label_settings));
  CHECK(labelled.beta2_unresolved == false);
  CHECK(labelled.area_drift == false);
  REQUIRE(labelled.result.lyapunov_exponents == a.lyapunov_exponents);
  REQUIRE(labelled.result.min_beta1 == a.min_beta1);
  REQUIRE(labelled.result.min_beta2 == a.min_beta2);
}

TEST_CASE("A missing uniformity check makes the final label chaotic", "[analysis][ph-checks]")
{
  label_options label_settings;
  label_settings.confirm_steps = 0;
  SECTION("missing area margin")
  {
    const auto m = reference_maps[0];
    const auto s = reference_start(map_family::quadratic, 0);
    const auto labelled = label_orbit(m, s, options(), label_settings);
    REQUIRE(classify(labelled.result, label_settings) == regime::pseudohyperbolic);
    CHECK(labelled.beta2_unresolved == false);
    CHECK_FALSE(labelled.area_drift.has_value());
    CHECK(labelled.label == regime::chaotic);
  }
  SECTION("missing angle prefix")
  {
    // The fixed point has multipliers 2, 0.75 and 0.5. Nine steps give an empty prefix.
    const auto m = cubic(3.25, -2.875, 0.75);
    label_settings.area_margin_decide = 0.;
    const auto labelled = label_orbit(m, {}, options(9), label_settings);
    REQUIRE(classify(labelled.result, label_settings) == regime::pseudohyperbolic);
    CHECK_FALSE(labelled.beta2_unresolved.has_value());
    CHECK(labelled.area_drift == false);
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

TEST_CASE("Area drift distinguishes the confirmed quadratic reference orbits", "[analysis][ph-checks]")
{
  auto opt = options(100000);
  opt.n_transient = 100000;
  label_options label_settings;
  label_settings.confirm_steps = 1000000;
  const auto check = [&](const auto &m, vec3 s, const std::array<std::int64_t, 3> &drifts, bool drift)
  {
    const auto initial = analyze(m, s, opt);
    const auto abar = initial.lyapunov_exponents[0] + initial.lyapunov_exponents[1];
    const auto confirmed = label_orbit(m, s, opt, label_settings);
    CHECK(confirmed.label == (drift ? regime::chaotic : regime::pseudohyperbolic));
    REQUIRE(confirmed.n_steps == label_settings.confirm_steps);
    REQUIRE(confirmed.area_checks.size() == drifts.size());
    for (std::size_t i = 0; i < drifts.size(); ++i)
    {
      CAPTURE(i);
      const auto &area = confirmed.area_checks[i];
      REQUIRE(area.has_value());
      CHECK(area->margin == label_settings.area_margin_fractions[i] * abar);
      CHECK(area->gap.final - area->gap.prefix == drifts[i]);
    }
    CHECK(confirmed.beta2_unresolved == false);
    CHECK(confirmed.area_drift == drift);
  };
  SECTION("B = 0.7") { check(quadratic(-0.02, 0.85, 0.7), {0.511, 0.512, 0.510}, {0, 0, 0}, false); }
  SECTION("B = 0.5")
  {
    const auto m = quadratic(0.1912, 0.8008, 0.5);
    constexpr vec3 s{0.613, 0.614, 0.612};
    check(m, s, {50, 36, 36}, true);
    // A threshold at the zero-margin drift distinguishes both the index and the inclusive comparison.
    label_settings.area_margin_decide = 0.0;
    label_settings.area_drift_min = 50;
    const auto confirmed = label_orbit(m, s, opt, label_settings);
    CHECK(confirmed.area_drift == true);
    CHECK(confirmed.label == regime::chaotic);
  }
}
