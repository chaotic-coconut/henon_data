#include "config.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>

namespace
{
  using namespace henon_data;
  constexpr std::string_view base = R"([map]
family = "quadratic"
B = 0.7
[grid]
x = { name = "M1", min = -0.06, max = 0.02, n = 20 }
y = { name = "M2", min = 0.80, max = 0.90, n = 17 }
attempts = 2
delta = 0.01
[analysis]
n_transient = 20000
n_relax = 10000
n_steps = 100000
segment = 1000000
angles = true
histogram_bins = 0
window_length = 4096
[labels]
le_zero = 1e-3
beta_min = 1e-4
confirm_steps = 3000000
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
  REQUIRE(c.y.n == 17);
  REQUIRE(c.attempts == 2);
  REQUIRE(c.delta == 0.01);
  REQUIRE(c.analysis.n_transient == 20000);
  REQUIRE(c.analysis.n_relax == 10000);
  REQUIRE(c.analysis.n_steps == 100000);
  REQUIRE(c.analysis.segment == 1000000);
  REQUIRE(c.analysis.angles);
  REQUIRE(c.analysis.histogram_bins == 0);
  REQUIRE(c.analysis.window_length == 4096);
  REQUIRE(c.labels.le_zero == 1e-3);
  REQUIRE(c.labels.beta_min == 1e-4);
  REQUIRE(c.labels.confirm_steps == 3000000);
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
      {"confirm_steps = 3000000", "confirm_steps = 50000", "labels.confirm_steps"},
  };
  for (const auto &c : cases)
  {
    CAPTURE(c.from, c.to);
    REQUIRE_THROWS_MATCHES(parse_config(changed(c.from, c.to)), std::runtime_error,
                           Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(std::string(c.message))));
  }
  for (const auto table : {"output.extra", "extra"})
  {
    CAPTURE(table);
    const auto text = std::string(base) + "[" + table + "]\nvalue = 1";
    REQUIRE_THROWS_MATCHES(parse_config(text), std::runtime_error,
                           Catch::Matchers::MessageMatches(Catch::Matchers::ContainsSubstring(table)));
  }
}

TEST_CASE("Loading configuration preserves CRLF bytes exactly", "[config]")
{
  std::string bytes;
  for (const char c : base)
  {
    if (c == '\n')
      bytes += '\r';
    bytes += c;
  }
  struct temporary_file
  {
    std::filesystem::path path;
    ~temporary_file()
    {
      std::error_code error;
      std::filesystem::remove(path, error);
    }
  };
  const temporary_file file{std::filesystem::temp_directory_path() /
                            ("henon_data-config-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".toml")};
  std::ofstream output(file.path, std::ios::binary | std::ios::noreplace);
  REQUIRE(output.is_open());
  output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
  output.close();
  REQUIRE(output.good());
  const auto c = load_config(file.path);
  REQUIRE(c.text == bytes);
  REQUIRE(std::filesystem::remove(file.path));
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
