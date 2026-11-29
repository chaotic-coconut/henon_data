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
#include <vector>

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
n_relax = 15000
n_steps = 100000
segment = 500000
angles = true
histogram_bins = 64
window_length = 4096
[labels]
le_zero = 2e-3
beta_min = 5e-5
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
  REQUIRE(c.family == map_family::quadratic);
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
  REQUIRE(c.analysis.n_relax == 15000);
  REQUIRE(c.analysis.n_steps == 100000);
  REQUIRE(c.analysis.segment == 500000);
  REQUIRE(c.analysis.angles);
  REQUIRE(c.analysis.histogram_bins == 64);
  REQUIRE(c.analysis.window_length == 4096);
  REQUIRE(c.analysis.sv_gap_product_steps == 0);
  REQUIRE(c.labels.le_zero == 2e-3);
  REQUIRE(c.labels.beta_min == 5e-5);
  REQUIRE(c.labels.confirm_steps == 3000000);
  REQUIRE(c.analysis.area_windows == std::vector<std::int64_t>{250, 500, 1000, 2000});
  REQUIRE(c.labels.area_rate_window == 500);
  REQUIRE(c.labels.area_rate_min == 1e-3);
  REQUIRE(c.labels.area_long_window == 1000);
  REQUIRE(c.labels.area_keep_ratio == 0.75);
  REQUIRE(c.labels.beta2_fall_ratio == 0.8);
  REQUIRE(c.directory == "data/quad_test");
  REQUIRE(c.chunk_pixels == 100);
  REQUIRE(c.text == base);
}

TEST_CASE("Configuration accepts an integer for a floating-point key", "[config]")
{
  const auto c = parse_config(changed("delta = 0.01", "delta = 1"));
  REQUIRE(c.delta == 1.0);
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
      {"angles = true", "angles = 1", "analysis.angles"},
      {"[analysis]", "[analysis]\nsv_gap_product_steps = 1", "sv_gap_product_steps"},
      {"[analysis]", "[analysis]\nsv_gap_product_steps = 10001", "sv_gap_product_steps"},
      {"family = \"quadratic\"", "family = \"lorenz\"", "map.family"},
      {"name = \"M1\"", "name = \"A\"", "grid.x.name"},
      {"name = \"M2\"", "name = \"M1\"", "grid.y.name"},
      {"n = 20", "n = 1", "grid.x.n"},
      {"max = 0.02", "max = -0.06", "grid.x.max"},
      {"attempts = 2", "attempts = 0", "grid.attempts"},
      {"delta = 0.01", "delta = 0", "grid.delta"},
      {"B = 0.7", "B = 0", "map.B"},
      {"B = 0.7", "B = 1e-7", "map.B"},
      {"B = 0.7", "B = 1", "map.B must be finite with 1e-6 <= abs(B) < 1"},
      {"B = 0.7", "B = -1.5", "map.B must be finite with 1e-6 <= abs(B) < 1"},
      {"chunk_pixels = 100", "chunk_pixels = 0", "output.chunk_pixels"},
      {"n_relax = 15000", "n_relax = 9999", "n_relax must be >= 10000"},
      {"confirm_steps = 3000000", "confirm_steps = 50000", "labels.confirm_steps"},
      {"[analysis]", "[analysis]\narea_windows = [500, 250, 1000]", "area_windows"},
      {"[analysis]", "[analysis]\narea_windows = [1, 500, 1000]", "area_windows"},
      {"[analysis]", "[analysis]\narea_windows = [500, 1000, 10001]", "area_windows"},
      {"[analysis]", "[analysis]\narea_windows = [500.0, 1000.0]", "area_windows"},
      {"[labels]", "[labels]\narea_rate_window = 700", "labels.area_rate_window"},
      {"[labels]", "[labels]\narea_long_window = 700", "labels.area_long_window"},
      {"[labels]", "[labels]\narea_rate_min = -1", "labels.area_rate_min"},
      {"[labels]", "[labels]\narea_rate_min = inf", "labels.area_rate_min"},
      {"[labels]", "[labels]\narea_keep_ratio = 0", "labels.area_keep_ratio"},
      {"[labels]", "[labels]\narea_keep_ratio = 1.5", "labels.area_keep_ratio"},
      {"[labels]", "[labels]\narea_margins = [0, 0.25]", "Unknown key: labels.area_margins"},
      {"[labels]", "[labels]\narea_margin_decide = 0", "Unknown key: labels.area_margin_decide"},
      {"[labels]", "[labels]\narea_drift_min = 3", "Unknown key: labels.area_drift_min"},
      {"[labels]", "[labels]\nbeta2_fall_ratio = 0", "labels.beta2_fall_ratio"},
      {"[labels]", "[labels]\nbeta2_fall_ratio = 1.5", "labels.beta2_fall_ratio"},
      {"n = 20", "n = 2147483649", "supported integer sizes"},
      {"n = 17", "n = 2147483649", "supported integer sizes"},
      {"attempts = 2", "attempts = 2147483649", "supported integer sizes"},
      {"histogram_bins = 64", "histogram_bins = 2147483648", "supported integer sizes"},
  };
  for (const auto &c : cases)
  {
    CAPTURE(c.from, c.to);
    CHECK_THROWS_MATCHES(parse_config(changed(c.from, c.to)), std::runtime_error,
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

TEST_CASE("Configuration accepts custom area windows without confirmation", "[config]")
{
  auto text = changed("[analysis]", "[analysis]\narea_windows = [100, 300]");
  text.replace(text.find("[labels]"), 8,
               "[labels]\narea_rate_window = 100\narea_long_window = 300\narea_rate_min = 0\narea_keep_ratio = 1");
  text.replace(text.find("confirm_steps = 3000000"), 23, "confirm_steps = 0");
  const auto cfg = parse_config(text);
  CHECK(cfg.labels.confirm_steps == 0);
  CHECK(cfg.analysis.area_windows == std::vector<std::int64_t>{100, 300});
  CHECK(cfg.labels.area_rate_window == 100);
  CHECK(cfg.labels.area_long_window == 300);
  CHECK(cfg.labels.area_rate_min == 0.);
  CHECK(cfg.labels.area_keep_ratio == 1.);
}

TEST_CASE("Configuration rejects values outside the escape bounds", "[config]")
{
  SECTION("quadratic axis ends above one")
  {
    const auto text = changed("max = 0.90", "max = 1.01");
    REQUIRE_THROWS_MATCHES(parse_config(text), std::runtime_error,
                           Catch::Matchers::Message("quadratic grid requires abs(M1) <= 1 and abs(M2) <= 1"));
  }
  SECTION("cubic endpoint magnitudes exceed the combined bound")
  {
    const auto text = R"([map]
family = "cubic"
B = 0.7
[grid]
x = { name = "A", min = -2.5, max = -0.6, n = 20 }
y = { name = "C", min = 0.8, max = 0.9, n = 17 }
)" + std::string(base.substr(base.find("attempts = 2")));
    REQUIRE_THROWS_MATCHES(parse_config(text), std::runtime_error,
                           Catch::Matchers::Message("cubic grid requires max abs(A) + max abs(C) + abs(B) <= 4"));
  }
  SECTION("start box delta exceeds one")
  {
    const auto text = changed("delta = 0.01", "delta = 1.5");
    REQUIRE_THROWS_MATCHES(parse_config(text), std::runtime_error, Catch::Matchers::Message("grid.delta must be in (0, 1]"));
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

TEST_CASE("Configuration accepts angles disabled with histograms disabled", "[config]")
{
  auto text = changed("angles = true", "angles = false");
  constexpr std::string_view bins = "histogram_bins = 64";
  const auto pos = text.find(bins);
  REQUIRE(pos != std::string::npos);
  text.replace(pos, bins.size(), "histogram_bins = 0");
  const auto c = parse_config(text);
  REQUIRE(c.analysis.angles == false);
  REQUIRE(c.analysis.histogram_bins == 0);
}

TEST_CASE("Cubic configuration accepts both axis name orders", "[config]")
{
  auto text = changed("family = \"quadratic\"", "family = \"cubic\"");
  const auto replace = [&](std::string_view from, std::string_view to)
  {
    const auto pos = text.find(from);
    REQUIRE(pos != std::string::npos);
    text.replace(pos, from.size(), to);
  };
  replace("x = { name = \"M1\", min = -0.06, max = 0.02, n = 20 }", "x = { name = \"A\", min = -1.0, max = -0.8, n = 20 }");
  replace("y = { name = \"M2\", min = 0.80, max = 0.90, n = 17 }", "y = { name = \"C\", min = 0.8, max = 1.0, n = 17 }");
  const auto check = [](const config &c, std::string_view x_name, std::string_view y_name)
  {
    REQUIRE(c.family == map_family::cubic);
    REQUIRE(c.x.name == x_name);
    REQUIRE(c.x.min == -1.0);
    REQUIRE(c.x.max == -0.8);
    REQUIRE(c.x.n == 20);
    REQUIRE(c.y.name == y_name);
    REQUIRE(c.y.min == 0.8);
    REQUIRE(c.y.max == 1.0);
    REQUIRE(c.y.n == 17);
  };
  check(parse_config(text), "A", "C");
  replace("x = { name = \"A\"", "x = { name = \"C\"");
  replace("y = { name = \"C\"", "y = { name = \"A\"");
  check(parse_config(text), "C", "A");
}
