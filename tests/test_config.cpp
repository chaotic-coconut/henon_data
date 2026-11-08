#include "config.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <string>
#include <string_view>

namespace
{
  using namespace henon_data;
  constexpr std::string_view base = R"([map]
family = "quadratic"
B = 0.7
[grid]
x = { name = "M1", min = -0.06, max = 0.02, n = 20 }
y = { name = "M2", min = 0.80, max = 0.90, n = 20 }
attempts = 2
delta = 0.01
[analysis]
n_transient = 10000
n_relax = 10000
n_steps = 100000
segment = 1000000
angles = true
histogram_bins = 0
window_length = 4096
[labels]
le_zero = 1e-3
beta_min = 1e-4
confirm_steps = 1000000
[output]
directory = "data/quad_test"
chunk_pixels = 100
)";

  std::string changed(std::string_view from, std::string_view to)
  {
    std::string text(base);
    const auto pos = text.find(from);
    REQUIRE(pos != std::string::npos);
    text.replace(pos, from.size(), to);
    return text;
  }
} // namespace

TEST_CASE("Configuration parses every required field and preserves the input", "[config]")
{
  const auto c = parse_config(base);
  REQUIRE(c.family == "quadratic");
  REQUIRE(c.B == 0.7);
  REQUIRE(c.x.name == "M1");
  REQUIRE(c.x.min == -0.06);
  REQUIRE(c.x.max == 0.02);
  REQUIRE(c.x.n == 20);
  REQUIRE(c.y.name == "M2");
  REQUIRE(c.y.min == 0.80);
  REQUIRE(c.y.max == 0.90);
  REQUIRE(c.y.n == 20);
  REQUIRE(c.attempts == 2);
  REQUIRE(c.delta == 0.01);
  REQUIRE(c.analysis.n_transient == 10000);
  REQUIRE(c.analysis.n_relax == 10000);
  REQUIRE(c.analysis.n_steps == 100000);
  REQUIRE(c.analysis.segment == 1000000);
  REQUIRE(c.analysis.angles);
  REQUIRE(c.analysis.histogram_bins == 0);
  REQUIRE(c.analysis.window_length == 4096);
  REQUIRE(c.labels.le_zero == 1e-3);
  REQUIRE(c.labels.beta_min == 1e-4);
  REQUIRE(c.labels.confirm_steps == 1000000);
  REQUIRE(c.directory == "data/quad_test");
  REQUIRE(c.chunk_pixels == 100);
  REQUIRE(c.text == base);
}

TEST_CASE("Configuration accepts an integer for a floating-point key", "[config]")
{
  const auto c = parse_config(changed("B = 0.7", "B = 1"));
  REQUIRE(c.B == 1.0);
}

TEST_CASE("Configuration rejects invalid keys types and values", "[config]")
{
  struct invalid_case
  {
    std::string_view from, to, message;
  };
  const invalid_case cases[] = {
      {"attempts = 2\n", "", "grid.attempts"},
      {"[analysis]", "[analysis]\nn_step = 100000", "analysis.n_step"},
      {"n_steps = 100000", "n_steps = 1e5", "analysis.n_steps"},
      {"family = \"quadratic\"", "family = \"lorenz\"", "map.family"},
      {"name = \"M1\"", "name = \"A\"", "grid.x.name"},
      {"name = \"M2\"", "name = \"M1\"", "grid.y.name"},
      {"n = 20", "n = 1", "grid.x.n"},
      {"max = 0.02", "max = -0.06", "grid.x.max"},
      {"attempts = 2", "attempts = 0", "grid.attempts"},
      {"delta = 0.01", "delta = 0", "grid.delta"},
      {"B = 0.7", "B = 0", "map.B"},
      {"chunk_pixels = 100", "chunk_pixels = 0", "output.chunk_pixels"},
      {"n_relax = 10000", "n_relax = 9999", "n_relax must be >= 10000"},
      {"confirm_steps = 1000000", "confirm_steps = 50000", "labels.confirm_steps"},
  };
  for (const auto &c : cases)
  {
    CAPTURE(c.from, c.to);
    REQUIRE_THROWS_MATCHES(parse_config(changed(c.from, c.to)), std::runtime_error,
                           Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(std::string(c.message))));
  }
}

TEST_CASE("Axis interpolation preserves both endpoints exactly", "[config]")
{
  const auto c = parse_config(base);
  for (const auto &a : {c.x, c.y})
  {
    REQUIRE(axis_value(a, 0) == a.min);
    REQUIRE(axis_value(a, a.n - 1) == a.max);
  }
}
