#include "generator.hpp"
#include "point.hpp"

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_exception.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/reader.h>
#include <parquet/file_reader.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <numeric>
#include <sstream>
#include <string_view>
#include <system_error>

namespace
{
  using namespace henon_data;

  struct temporary_directory
  {
    std::filesystem::path path;
    ~temporary_directory()
    {
      std::error_code error;
      std::filesystem::remove_all(path, error);
    }
  };

  template <class T>
  T unwrap(arrow::Result<T> result)
  {
    REQUIRE(result.ok());
    return std::move(result).ValueOrDie();
  }

  std::shared_ptr<arrow::Table> read_table(const std::filesystem::path &path)
  {
    auto input = unwrap(arrow::io::ReadableFile::Open(path.string()));
    auto reader = unwrap(parquet::arrow::OpenFile(input, arrow::default_memory_pool()));
    REQUIRE(reader->parquet_reader()->metadata()->num_row_groups() == 1);
    auto table = unwrap(reader->ReadTable());
    REQUIRE(table->ValidateFull().ok());
    return unwrap(table->CombineChunks());
  }

  template <class Array>
  std::shared_ptr<Array> column(const std::shared_ptr<arrow::Table> &table, const std::string &name)
  {
    const auto c = table->GetColumnByName(name);
    REQUIRE(c);
    REQUIRE(c->num_chunks() == 1);
    const auto a = std::dynamic_pointer_cast<Array>(c->chunk(0));
    REQUIRE(a);
    return a;
  }

  std::string small_config(const std::filesystem::path &directory, int attempts = 2, int confirm_steps = 0, int sv_gap_product_steps = 0)
  {
    constexpr int n_steps = 100000;
    std::ostringstream text;
    text << R"([map]
family = "quadratic"
B = 0.7
[grid]
x = { name = "M1", min = -0.03, max = -0.01, n = 2 }
y = { name = "M2", min = 0.84, max = 0.86, n = 2 }
attempts = )"
         << attempts << R"(
delta = 0.01
[analysis]
n_transient = 10000
n_relax = 10000
n_steps = )"
         << n_steps << R"(
segment = 1000000
angles = true
histogram_bins = 10
window_length = 64
)";
    if (sv_gap_product_steps != 0)
      text << "sv_gap_product_steps = " << sv_gap_product_steps << '\n';
    text << R"([labels]
le_zero = 1e-3
beta_min = 1e-4
confirm_steps = )"
         << confirm_steps << '\n';
    text << R"([output]
directory = ")"
         << directory.generic_string() << R"("
chunk_pixels = 3
)";
    return text.str();
  }

  config horizon_config(const std::filesystem::path &directory, std::int64_t n_steps, std::int64_t confirm_steps, bool angles = true)
  {
    return parse_config(std::format(R"([map]
family = "quadratic"
B = 0.7
[grid]
x = {{ name = "M1", min = -0.02, max = -0.01, n = 2 }}
y = {{ name = "M2", min = 0.85, max = 0.86, n = 2 }}
attempts = 1
delta = 0.01
[analysis]
n_transient = 100000
n_relax = 10000
n_steps = {}
segment = 1000000
angles = {}
histogram_bins = 0
window_length = 64
[labels]
le_zero = 1e-3
beta_min = 1e-4
confirm_steps = {}
beta2_fall_ratio = 1
[output]
directory = "{}"
chunk_pixels = 4
)",
                                    n_steps, angles, confirm_steps, directory.generic_string()));
  }

  std::shared_ptr<arrow::Table> read_horizon_point(const std::filesystem::path &run_dir, std::int64_t steps,
                                                   const std::filesystem::path &out_dir, const build_info &build, std::ostream &progress,
                                                   regime expected_label = regime::pseudohyperbolic)
  {
    write_point(run_dir, 0, 0, 0, steps, 64, 0, out_dir, build, progress);
    const auto points = read_table(out_dir / "points.parquet");
    REQUIRE(points->num_rows() == 1);
    CHECK(column<arrow::UInt8Array>(points, "regime")->Value(0) == std::to_underlying(expected_label));
    CHECK(column<arrow::DoubleArray>(points, "min_beta2_prefix")->IsValid(0));
    CHECK(column<arrow::Int64Array>(points, "area_nonpos_prefix_1000")->IsValid(0));
    CHECK(column<arrow::Int64Array>(points, "area_nonpos_final_1000")->IsValid(0));
    return points;
  }

  void require_null_flags(const std::shared_ptr<arrow::Table> &points)
  {
    CHECK(column<arrow::BooleanArray>(points, "beta2_unresolved")->IsNull(0));
    CHECK(column<arrow::UInt8Array>(points, "area_screen")->IsNull(0));
  }
} // namespace

TEST_CASE("Generator maps parameters by axis name in either order", "[generator]")
{
  config cfg{};
  cfg.B = 0.7;
  cfg.family = map_family::quadratic;
  cfg.x.name = "M1";
  cfg.y.name = "M2";
  auto m = map_at(cfg, -0.02, 0.85);
  REQUIRE(m.M1 == -0.02);
  REQUIRE(m.M2 == 0.85);
  REQUIRE(m.B == 0.7);
  std::swap(cfg.x.name, cfg.y.name);
  m = map_at(cfg, 0.85, -0.02);
  REQUIRE(m.M1 == -0.02);
  REQUIRE(m.M2 == 0.85);
  cfg.family = map_family::cubic;
  cfg.x.name = "A";
  cfg.y.name = "C";
  m = map_at(cfg, -0.9, 0.9);
  REQUIRE(m.A == -0.9);
  REQUIRE(m.M2 == 0.9);
  REQUIRE(m.B == 0.7);
  std::swap(cfg.x.name, cfg.y.name);
  m = map_at(cfg, 0.9, -0.9);
  REQUIRE(m.A == -0.9);
  REQUIRE(m.M2 == 0.9);
}

TEST_CASE("Generator centers use the larger quadratic fixed point and the cubic origin", "[generator]")
{
  config cfg{};
  cfg.family = map_family::quadratic;
  const auto s = center(cfg, quadratic(-0.02, 0.85));
  for (double c : s)
  {
    // Reference fixed point rounded to seven decimal places; requested tolerance is 1e-6.
    REQUIRE_THAT(c, Catch::Matchers::WithinAbs(0.5108495, 1e-6));
  }
  const auto without_fixed_point = quadratic(-1., 0.85, 0.7);
  REQUIRE_FALSE(quadratic_fixed_point(without_fixed_point).has_value());
  CHECK_THAT(center(cfg, without_fixed_point)[2], Catch::Matchers::WithinAbs(0.275, 1e-15));
  cfg.family = map_family::cubic;
  REQUIRE(center(cfg, cubic(-0.9, 0.9)) == vec3{});
}

TEST_CASE("Generator example configurations load", "[generator]")
{
  const auto root = std::filesystem::path(__FILE__).parent_path().parent_path();
  std::size_t loaded = 0;
  for (const auto &entry : std::filesystem::directory_iterator(root / "configs"))
    if (entry.is_regular_file() && entry.path().extension() == ".toml")
    {
      CAPTURE(entry.path());
      REQUIRE_NOTHROW(load_config(entry.path()));
      ++loaded;
    }
  REQUIRE(loaded > 0);
}

TEST_CASE("Generator writes deterministic resumable Parquet chunks", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-generator-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const auto make_config = [](const std::filesystem::path &directory, int attempts = 2)
  {
    auto text = small_config(directory, attempts, 200000);
    text.insert(text.find("[output]"), "beta2_fall_ratio = 0.9875\n");
    return parse_config(text);
  };
  const auto cfg = make_config(root / "first");
  const build_info build{"test-hash", "test-compiler", "Release"};
  std::ostringstream progress;
  const auto summary = run(cfg, build, progress);
  REQUIRE(summary.chunks_total == 2);
  REQUIRE(summary.chunks_computed == 2);
  REQUIRE(summary.chunks_skipped == 0);
  REQUIRE(std::accumulate(summary.regime_counts.begin(), summary.regime_counts.end(), std::int64_t{}) == 8);
  REQUIRE_FALSE(progress.str().empty());
  std::array<std::shared_ptr<arrow::Table>, 2> points;
  std::int64_t total_rows = 0;
  bool saw_confirmation = false, saw_short_run = false, saw_rejected_confirmation = false, saw_failed_uniformity = false;
  for (std::size_t chunk = 0; chunk < 2; ++chunk)
  {
    const auto filename = chunk == 0 ? "part-00000.parquet" : "part-00001.parquet";
    auto p = read_table(root / "first/points" / filename);
    auto w = read_table(root / "first/windows" / filename);
    points[chunk] = p;
    total_rows += p->num_rows();
    for (const auto name :
         {"i",   "j",   "attempt", "M1",        "M2",        "seed",    "x0",          "y0",          "z0",         "status",    "regime",
          "le1", "le2", "le3",     "min_beta1", "min_beta2", "n_steps", "beta1_below", "beta2_below", "beta1_hist", "beta2_hist"})
      REQUIRE(p->GetColumnByName(name));
    for (const auto name : {"i", "j", "attempt", "regime", "x0", "y0", "z0", "series"})
      REQUIRE(w->GetColumnByName(name));
    for (const auto &table : {p, w})
    {
      const auto md = table->schema()->metadata();
      REQUIRE(md);
      REQUIRE(unwrap(md->Get("config_toml")) == cfg.text);
      REQUIRE(unwrap(md->Get("git_hash")) == build.git_hash);
      REQUIRE(unwrap(md->Get("compiler")) == build.compiler);
      REQUIRE(unwrap(md->Get("build_type")) == build.build_type);
      REQUIRE(unwrap(md->Get("regime_names")) == "0:escaped,1:regular,2:chaotic,3:pseudohyperbolic,4:hyperbolic");
      REQUIRE(unwrap(md->Get("status_names")) == "0:success,1:escaped");
      REQUIRE(unwrap(md->Get("area_screen_names")) == "0:clear,1:unresolved,2:long_contraction");
      REQUIRE(unwrap(md->Get("ph_checks")) == R"({"area_windows":[250,500,1000,2000],"area_rate_window":500,"area_rate_min":0.001,)"
                                              R"("area_long_window":1000,"area_keep_ratio":0.75,"beta2_fall_ratio":0.9875,)"
                                              R"("sv_gap_product_steps":0})");
    }
    const auto statuses = column<arrow::UInt8Array>(p, "status");
    const auto regimes = column<arrow::UInt8Array>(p, "regime");
    const auto steps = column<arrow::Int64Array>(p, "n_steps");
    const auto le1 = column<arrow::DoubleArray>(p, "le1");
    const auto le2 = column<arrow::DoubleArray>(p, "le2");
    const auto le3 = column<arrow::DoubleArray>(p, "le3");
    const auto beta1 = column<arrow::DoubleArray>(p, "min_beta1");
    const auto beta2 = column<arrow::DoubleArray>(p, "min_beta2");
    const auto beta2_prefix = column<arrow::DoubleArray>(p, "min_beta2_prefix");
    const auto beta2_unresolved = column<arrow::BooleanArray>(p, "beta2_unresolved");
    const auto screen = column<arrow::UInt8Array>(p, "area_screen");
    CHECK_FALSE(p->GetColumnByName("area_drift"));
    for (const auto &field : p->schema()->fields())
    {
      CHECK_FALSE(field->name().starts_with("area_eps_"));
      CHECK_FALSE(field->name().starts_with("area_gap_"));
    }
    CHECK(column<arrow::DoubleArray>(p, "sv_gap_min_prefix")->null_count() == p->num_rows());
    CHECK(column<arrow::DoubleArray>(p, "sv_gap_min_final")->null_count() == p->num_rows());
    const auto below = column<arrow::UInt64Array>(p, "beta1_below");
    const auto hist = column<arrow::FixedSizeListArray>(p, "beta1_hist");
    const auto counts = std::dynamic_pointer_cast<arrow::UInt64Array>(hist->values());
    REQUIRE(counts);
    REQUIRE(hist->value_length() == 10);
    const auto series = column<arrow::FixedSizeListArray>(w, "series");
    REQUIRE(series->value_length() == 64);
    REQUIRE(series->value_type()->id() == arrow::Type::FLOAT);
    std::int64_t successes = 0;
    for (std::int64_t row = 0; row < p->num_rows(); ++row)
    {
      REQUIRE(regimes->Value(row) <= 4);
      const auto n_steps = steps->Value(row);
      const bool success = statuses->Value(row) == static_cast<std::uint8_t>(status::success);
      const bool confirmed = n_steps == cfg.labels.confirm_steps;
      REQUIRE((n_steps == cfg.analysis.n_steps || confirmed));
      const auto label = static_cast<regime>(regimes->Value(row));
      analysis measured{};
      measured.orbit_status = static_cast<status>(statuses->Value(row));
      measured.lyapunov_exponents = {le1->Value(row), le2->Value(row), le3->Value(row)};
      measured.min_beta1 = beta1->Value(row);
      measured.min_beta2 = beta2->Value(row);
      const bool passed_ph_rule = classify(measured, cfg.labels) == regime::pseudohyperbolic;
      const bool checks_apply = confirmed && passed_ph_rule;
      saw_confirmation |= confirmed && label == regime::pseudohyperbolic;
      saw_short_run |= success && !confirmed;
      saw_rejected_confirmation |= confirmed && !passed_ph_rule && label == regime::chaotic;
      CHECK(beta2_prefix->IsNull(row) == std::isnan(beta2->Value(row)));
      REQUIRE(beta2_unresolved->IsValid(row) == checks_apply);
      REQUIRE(screen->IsValid(row) == checks_apply);
      if (checks_apply)
      {
        REQUIRE(beta2_prefix->IsValid(row));
        CHECK(beta2_unresolved->Value(row) ==
              (std::sin(beta2->Value(row)) < cfg.labels.beta2_fall_ratio * std::sin(beta2_prefix->Value(row))));
        CHECK(screen->Value(row) <= std::to_underlying(area_screen::long_contraction));
        const bool failed_uniformity = beta2_unresolved->Value(row) || screen->Value(row) != std::to_underlying(area_screen::clear);
        CHECK(label == (failed_uniformity ? regime::chaotic : regime::pseudohyperbolic));
        saw_failed_uniformity |= failed_uniformity;
      }
      for (const auto length : cfg.analysis.area_windows)
      {
        CAPTURE(length);
        const auto rate_prefix = column<arrow::DoubleArray>(p, std::format("area_rate_min_prefix_{}", length));
        const auto rate_final = column<arrow::DoubleArray>(p, std::format("area_rate_min_final_{}", length));
        const auto count_prefix = column<arrow::Int64Array>(p, std::format("area_nonpos_prefix_{}", length));
        const auto count_final = column<arrow::Int64Array>(p, std::format("area_nonpos_final_{}", length));
        CHECK(rate_prefix->IsValid(row) == success);
        CHECK(rate_final->IsValid(row) == success);
        CHECK(count_prefix->IsValid(row) == success);
        CHECK(count_final->IsValid(row) == success);
        if (success)
        {
          CHECK(rate_final->Value(row) <= rate_prefix->Value(row));
          CHECK(count_final->Value(row) >= count_prefix->Value(row));
        }
      }
      const auto drawdown_prefix = column<arrow::DoubleArray>(p, "area_drawdown_prefix");
      const auto drawdown_final = column<arrow::DoubleArray>(p, "area_drawdown_final");
      CHECK(drawdown_prefix->IsValid(row) == success);
      CHECK(drawdown_final->IsValid(row) == success);
      if (success)
        CHECK(drawdown_final->Value(row) >= drawdown_prefix->Value(row));
      if (success)
      {
        auto samples = below->Value(row);
        for (std::int64_t k = 0; k < hist->value_length(); ++k)
          samples += counts->Value(hist->value_offset(row) + k);
        const bool resolved = le1->Value(row) - le2->Value(row) > label_options{}.le_zero;
        REQUIRE(samples == (resolved ? static_cast<std::uint64_t>(n_steps) : std::uint64_t{0}));
        REQUIRE(std::isnan(beta1->Value(row)) == !resolved);
        REQUIRE(column<arrow::Int32Array>(w, "i")->Value(successes) == column<arrow::Int32Array>(p, "i")->Value(row));
        REQUIRE(column<arrow::Int32Array>(w, "j")->Value(successes) == column<arrow::Int32Array>(p, "j")->Value(row));
        REQUIRE(column<arrow::Int32Array>(w, "attempt")->Value(successes) == column<arrow::Int32Array>(p, "attempt")->Value(row));
        CHECK(column<arrow::UInt8Array>(w, "regime")->Value(successes) == regimes->Value(row));
        ++successes;
      }
    }
    REQUIRE(w->num_rows() == successes);
  }
  REQUIRE(total_rows == 8);
  REQUIRE(saw_confirmation);
  REQUIRE(saw_short_run);
  REQUIRE(saw_rejected_confirmation);
  REQUIRE(saw_failed_uniformity);
  for (const auto &entry : std::filesystem::recursive_directory_iterator(root))
    REQUIRE(entry.path().extension() != ".tmp");
  const auto resumed = run(cfg, build, progress);
  REQUIRE(resumed.chunks_computed == 0);
  REQUIRE(resumed.chunks_skipped == 2);
  REQUIRE_THROWS_AS(run(make_config(root / "first", 1), build, progress), std::runtime_error);
  const auto cfg2 = make_config(root / "second");
  REQUIRE(run(cfg2, build, progress).chunks_computed == 2);
  for (std::size_t chunk = 0; chunk < 2; ++chunk)
  {
    const auto filename = chunk == 0 ? "part-00000.parquet" : "part-00001.parquet";
    const auto other = read_table(root / "second/points" / filename);
    REQUIRE(points[chunk]->Equals(*other, false, arrow::EqualOptions::Defaults().nans_equal(true)));
  }
}

TEST_CASE("Generator recomputes a chunk whose windows file is missing", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-resume-windows-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const auto cfg = parse_config(small_config(root));
  const build_info build{"a", "test-compiler", "Release"};
  std::ostringstream progress;
  REQUIRE(run(cfg, build, progress).chunks_computed == 2);
  const auto windows = root / "windows/part-00000.parquet";
  REQUIRE(std::filesystem::remove(windows));
  const auto resumed = run(cfg, build, progress);
  REQUIRE(resumed.chunks_computed == 1);
  REQUIRE(resumed.chunks_skipped == 1);
  REQUIRE(std::filesystem::exists(windows));
}

TEST_CASE("Generator refuses to resume chunks written by a different build", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-resume-build-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const auto cfg = parse_config(small_config(root));
  std::ostringstream progress;
  REQUIRE(run(cfg, {"a", "test-compiler", "Release"}, progress).chunks_computed == 2);
  const auto message =
      (root / "points/part-00000.parquet").string() + " was written by a different config or build; use a new output directory";
  REQUIRE_THROWS_MATCHES(run(cfg, {"b", "test-compiler", "Release"}, progress), std::runtime_error, Catch::Matchers::Message(message));
}

TEST_CASE("Generator refuses foreign windows metadata during resume", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-resume-foreign-windows-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const auto cfg = parse_config(small_config(root / "a"));
  const auto other = parse_config(small_config(root / "b"));
  std::ostringstream progress;
  REQUIRE(run(cfg, {"a", "test-compiler", "Release"}, progress).chunks_computed == 2);
  REQUIRE(run(other, {"b", "test-compiler", "Release"}, progress).chunks_computed == 2);
  const auto windows = root / "a/windows/part-00000.parquet";
  std::filesystem::copy_file(root / "b/windows/part-00000.parquet", windows, std::filesystem::copy_options::overwrite_existing);
  const auto message = windows.string() + " was written by a different config or build; use a new output directory";
  REQUIRE_THROWS_MATCHES(run(cfg, {"a", "test-compiler", "Release"}, progress), std::runtime_error, Catch::Matchers::Message(message));
}

TEST_CASE("Generator refuses files with the wrong chunk identity on resume", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-resume-identity-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const auto cfg = parse_config(small_config(root));
  const build_info build{"a", "test-compiler", "Release"};
  std::ostringstream progress;
  REQUIRE(run(cfg, build, progress).chunks_computed == 2);
  constexpr auto overwrite = std::filesystem::copy_options::overwrite_existing;

  SECTION("chunk 0 replaces chunk 1")
  {
    for (const auto kind : {"points", "windows"})
      REQUIRE(std::filesystem::copy_file(root / kind / "part-00000.parquet", root / kind / "part-00001.parquet", overwrite));
    const auto points = root / "points/part-00001.parquet";
    const auto message = points.string() + " has mismatched chunk_index metadata: expected 1, got 0";
    REQUIRE_THROWS_MATCHES(run(cfg, build, progress), std::runtime_error, Catch::Matchers::Message(message));
  }

  SECTION("points replace windows in the same chunk")
  {
    const auto windows = root / "windows/part-00000.parquet";
    REQUIRE(std::filesystem::copy_file(root / "points/part-00000.parquet", windows, overwrite));
    const auto message = windows.string() + " has mismatched table_kind metadata: expected windows, got points";
    REQUIRE_THROWS_MATCHES(run(cfg, build, progress), std::runtime_error, Catch::Matchers::Message(message));
  }
}

TEST_CASE("Generator rejects a directory at an expected chunk file path", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-resume-directory-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const auto cfg = parse_config(small_config(root));
  const build_info build{"a", "test-compiler", "Release"};
  std::ostringstream progress;
  REQUIRE(run(cfg, build, progress).chunks_computed == 2);
  const auto points = root / "points/part-00001.parquet";
  REQUIRE(std::filesystem::remove(points));
  REQUIRE(std::filesystem::create_directory(points));
  const auto message = points.string() + " is not a validated regular chunk file";
  REQUIRE_THROWS_MATCHES(run(cfg, build, progress), std::runtime_error, Catch::Matchers::Message(message));
}

TEST_CASE("Generator validates later chunks before recomputing an incomplete chunk", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-resume-preflight-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const auto cfg = parse_config(small_config(root));
  std::ostringstream progress;
  REQUIRE(run(cfg, {"a", "test-compiler", "Release"}, progress).chunks_computed == 2);
  const auto windows = root / "windows/part-00000.parquet";
  REQUIRE(std::filesystem::remove(windows));
  SECTION("existing config") {}
  SECTION("missing config") { REQUIRE(std::filesystem::remove(root / "config.toml")); }
  const bool had_config = std::filesystem::exists(root / "config.toml");
  REQUIRE_THROWS_AS(run(cfg, {"b", "test-compiler", "Release"}, progress), std::runtime_error);
  REQUIRE_FALSE(std::filesystem::exists(windows));
  REQUIRE(std::filesystem::exists(root / "config.toml") == had_config);
  REQUIRE_FALSE(std::filesystem::exists(root / "config.toml.tmp"));
}

TEST_CASE("Generator allows fresh dirty builds but refuses their resume", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-resume-dirty-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const auto cfg = parse_config(small_config(root));
  const build_info build{"abc-dirty", "test-compiler", "Release"};
  std::ostringstream progress;
  REQUIRE(run(cfg, build, progress).chunks_computed == 2);
  const auto message = "build abc-dirty is not a clean commit and cannot resume; delete " + cfg.directory + " or commit and rebuild";
  REQUIRE_THROWS_MATCHES(run(cfg, build, progress), std::runtime_error, Catch::Matchers::Message(message));
}

TEST_CASE("Generator refuses a changed chunk layout without the config file", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-resume-layout-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  auto text = small_config(root);
  const auto pos = text.find("chunk_pixels = 3");
  REQUIRE(pos != std::string::npos);
  text.replace(pos, std::string_view("chunk_pixels = 3").size(), "chunk_pixels = 1");
  const build_info build{"a", "test-compiler", "Release"};
  std::ostringstream progress;
  REQUIRE(run(parse_config(text), build, progress).chunks_computed == 4);
  REQUIRE(std::filesystem::remove(root / "config.toml"));
  const auto files = [&]
  {
    std::vector<std::filesystem::path> paths;
    for (const auto &folder : {root / "points", root / "windows"})
      for (const auto &entry : std::filesystem::directory_iterator(folder))
        paths.push_back(entry.path());
    std::ranges::sort(paths);
    return paths;
  };
  const auto before = files();
  text.replace(pos, std::string_view("chunk_pixels = 1").size(), "chunk_pixels = 4");
  REQUIRE_THROWS_AS(run(parse_config(text), build, progress), std::runtime_error);
  REQUIRE(files() == before);
  REQUIRE_FALSE(std::filesystem::exists(root / "config.toml"));
  REQUIRE_FALSE(std::filesystem::exists(root / "config.toml.tmp"));
}

TEST_CASE("Point recomputation reproduces stored tasks and supplies extra histograms", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-point-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const auto cfg = parse_config(small_config(root, 2, 200000, 50));
  const build_info build{"test-hash", "test-compiler", "Release"};
  std::ostringstream progress;
  REQUIRE(run(cfg, build, progress).chunks_computed == 2);
  const auto equal_double = [](double actual, double expected)
  {
    CAPTURE(actual, expected);
    REQUIRE((actual == expected || (std::isnan(actual) && std::isnan(expected))));
  };
  bool checked_histograms = false;
  std::int64_t checked_rows = 0;
  for (const auto filename : {"part-00000.parquet", "part-00001.parquet"})
  {
    const auto points = read_table(root / "points" / filename);
    const auto windows = read_table(root / "windows" / filename);
    std::int64_t window_row = 0;
    for (std::int64_t row = 0; row < points->num_rows(); ++row)
    {
      const auto i = column<arrow::Int32Array>(points, "i")->Value(row);
      const auto j = column<arrow::Int32Array>(points, "j")->Value(row);
      const auto attempt = column<arrow::Int32Array>(points, "attempt")->Value(row);
      const auto steps = column<arrow::Int64Array>(points, "n_steps")->Value(row);
      CAPTURE(filename, row, i, j, attempt);
      const auto task = recompute_point(cfg, i, j, attempt, steps, cfg.analysis.window_length, 0);
      const auto &a = task.labelled.result;
      REQUIRE(task.labelled.n_steps == steps);
      REQUIRE(task.seed == column<arrow::UInt64Array>(points, "seed")->Value(row));
      REQUIRE(std::to_underlying(a.orbit_status) == column<arrow::UInt8Array>(points, "status")->Value(row));
      REQUIRE(std::to_underlying(task.labelled.label) == column<arrow::UInt8Array>(points, "regime")->Value(row));
      for (const auto [c, name] : std::array{"le1", "le2", "le3"} | std::views::enumerate)
        equal_double(a.lyapunov_exponents[c], column<arrow::DoubleArray>(points, name)->Value(row));
      constexpr double nan = std::numeric_limits<double>::quiet_NaN();
      equal_double(a.min_beta1.value_or(nan), column<arrow::DoubleArray>(points, "min_beta1")->Value(row));
      equal_double(a.min_beta2.value_or(nan), column<arrow::DoubleArray>(points, "min_beta2")->Value(row));
      REQUIRE_FALSE(a.beta1_histogram.has_value());
      REQUIRE_FALSE(a.beta2_histogram.has_value());
      if (a.orbit_status == status::success)
      {
        REQUIRE(column<arrow::Int32Array>(windows, "i")->Value(window_row) == i);
        REQUIRE(column<arrow::Int32Array>(windows, "j")->Value(window_row) == j);
        REQUIRE(column<arrow::Int32Array>(windows, "attempt")->Value(window_row) == attempt);
        const auto series = column<arrow::FixedSizeListArray>(windows, "series");
        const auto values = std::dynamic_pointer_cast<arrow::FloatArray>(series->values());
        REQUIRE(values);
        REQUIRE(a.window.size() == static_cast<std::size_t>(series->value_length()));
        for (std::int64_t k = 0; k < series->value_length(); ++k)
          REQUIRE(a.window[static_cast<std::size_t>(k)] == values->Value(series->value_offset(window_row) + k));
        ++window_row;
      }
      else
        REQUIRE(a.window.empty());
      if (!checked_histograms && task.labelled.label == regime::pseudohyperbolic && steps == cfg.labels.confirm_steps)
      {
        const auto requested_window = 2 * cfg.analysis.window_length;
        const auto out_dir = root / "extra";
        auto point_build = build;
        point_build.git_hash = "point-hash";
        std::ostringstream warnings;
        write_point(root, i, j, attempt, steps, requested_window, 50, out_dir, point_build, warnings);
        REQUIRE(warnings.str().find(build.git_hash) != std::string::npos);
        REQUIRE(warnings.str().find(point_build.git_hash) != std::string::npos);
        const auto extra_points = read_table(out_dir / "points.parquet");
        const auto extra_windows = read_table(out_dir / "windows.parquet");
        const auto diagnostics = read_table(out_dir / "diagnostics.parquet");
        REQUIRE(extra_points->num_rows() == 1);
        REQUIRE(extra_windows->num_rows() == 1);
        REQUIRE(diagnostics->num_rows() == 1);
        CHECK(diagnostics->num_columns() == 40);
        CHECK(column<arrow::Int32Array>(diagnostics, "i")->Value(0) == i);
        CHECK(column<arrow::Int32Array>(diagnostics, "j")->Value(0) == j);
        CHECK(column<arrow::Int32Array>(diagnostics, "attempt")->Value(0) == attempt);
        REQUIRE(diagnostics->schema()->metadata());
        REQUIRE(extra_points->schema()->metadata());
        CHECK(diagnostics->schema()->metadata()->Equals(*extra_points->schema()->metadata()));
        for (const auto name : {"area_increment", "stretch_u", "sin_beta1", "sin_beta2"})
        {
          CAPTURE(name);
          const auto series = column<arrow::ListArray>(diagnostics, name);
          CHECK(series->value_length(0) == requested_window);
          CHECK(series->values()->type_id() == arrow::Type::FLOAT);
        }
        const auto blocks = column<arrow::ListArray>(diagnostics, "sv_gap_blocks");
        CHECK(blocks->value_length(0) == requested_window / cfg.analysis.sv_gap_product_steps);
        const auto checkpoint_steps = column<arrow::ListArray>(diagnostics, "checkpoint_steps");
        constexpr std::array<std::int64_t, 8> expected_steps{1000, 2000, 5000, 10000, 20000, 50000, 100000, 200000};
        REQUIRE(checkpoint_steps->value_length(0) == std::ssize(expected_steps));
        const auto step_values = std::dynamic_pointer_cast<arrow::Int64Array>(checkpoint_steps->values());
        REQUIRE(step_values);
        for (const auto [index, step] : expected_steps | std::views::enumerate)
          CHECK(step_values->Value(index) == step);
        for (const auto name : {"le1", "le2", "le3", "min_beta1", "min_beta2", "sv_gap_min"})
        {
          CAPTURE(name);
          const auto list = column<arrow::ListArray>(diagnostics, std::string("checkpoint_") + name);
          REQUIRE(list->value_length(0) == std::ssize(expected_steps));
          const auto values = std::dynamic_pointer_cast<arrow::DoubleArray>(list->values());
          REQUIRE(values);
          const auto point_name = std::string_view(name) == "sv_gap_min" ? "sv_gap_min_final" : name;
          equal_double(values->Value(std::ssize(expected_steps) - 1), column<arrow::DoubleArray>(extra_points, point_name)->Value(0));
        }
        for (const auto &field : diagnostics->schema()->fields())
          CHECK_FALSE(field->name().starts_with("checkpoint_area_gap_"));
        for (const auto [index, length] : cfg.analysis.area_windows | std::views::enumerate)
        {
          CAPTURE(length);
          const auto rates = column<arrow::ListArray>(diagnostics, std::format("checkpoint_area_rate_min_{}", length));
          const auto counts = column<arrow::ListArray>(diagnostics, std::format("checkpoint_area_nonpos_{}", length));
          REQUIRE(rates->value_length(0) == std::ssize(expected_steps));
          REQUIRE(counts->value_length(0) == std::ssize(expected_steps));
          const auto rate_values = std::dynamic_pointer_cast<arrow::DoubleArray>(rates->values());
          const auto count_values = std::dynamic_pointer_cast<arrow::Int64Array>(counts->values());
          REQUIRE(rate_values);
          REQUIRE(count_values);
          if (length > expected_steps.front())
          {
            CHECK(std::isnan(rate_values->Value(0)));
            CHECK(count_values->Value(0) == 0);
          }
          CHECK(rate_values->Value(std::ssize(expected_steps) - 1) ==
                column<arrow::DoubleArray>(extra_points, std::format("area_rate_min_final_{}", length))->Value(0));
          CHECK(count_values->Value(std::ssize(expected_steps) - 1) ==
                column<arrow::Int64Array>(extra_points, std::format("area_nonpos_final_{}", length))->Value(0));
          const auto argmin = column<arrow::Int64Array>(diagnostics, std::format("area_rate_argmin_{}", length));
          REQUIRE(argmin->IsValid(0));
          CHECK(argmin->Value(0) >= length);
          CHECK(argmin->Value(0) <= steps);
          for (const auto &[name, member] : {
                   std::pair{"checkpoint_sv_area_rate_min", &sv_window_statistics::min_area_rate},
                   std::pair{"checkpoint_sv_gap_rate_min", &sv_window_statistics::min_gap_rate},
                   std::pair{"checkpoint_sv_ecu_rate_min", &sv_window_statistics::min_ecu_rate},
               })
          {
            const auto list = column<arrow::ListArray>(diagnostics, std::format("{}_{}", name, length));
            REQUIRE(list->value_length(0) == std::ssize(expected_steps));
            const auto values = std::dynamic_pointer_cast<arrow::DoubleArray>(list->values());
            REQUIRE(values);
            for (const auto [c, checkpoint] : a.diagnostics->checkpoints | std::views::enumerate)
              equal_double(values->Value(c), checkpoint.sv_windows[index].*member);
          }
        }
        const auto drawdown = column<arrow::ListArray>(diagnostics, "checkpoint_area_drawdown");
        REQUIRE(drawdown->value_length(0) == std::ssize(expected_steps));
        const auto drawdown_values = std::dynamic_pointer_cast<arrow::DoubleArray>(drawdown->values());
        REQUIRE(drawdown_values);
        CHECK(drawdown_values->Value(std::ssize(expected_steps) - 1) ==
              column<arrow::DoubleArray>(extra_points, "area_drawdown_final")->Value(0));
        for (const auto name : {"beta1_hist", "beta2_hist"})
        {
          const auto hist = column<arrow::FixedSizeListArray>(extra_points, name);
          REQUIRE(hist->value_length() == 50);
          REQUIRE(hist->values()->length() == 50);
        }
        REQUIRE(column<arrow::FixedSizeListArray>(extra_windows, "series")->value_length() == requested_window);
        REQUIRE(column<arrow::Int64Array>(extra_points, "n_steps")->Value(0) == steps);
        REQUIRE(column<arrow::DoubleArray>(extra_points, "sv_gap_min_prefix")->IsValid(0));
        REQUIRE(column<arrow::DoubleArray>(extra_points, "sv_gap_min_final")->IsValid(0));
        const auto first_check = points->schema()->GetFieldIndex("min_beta2_prefix");
        REQUIRE(first_check >= 0);
        for (int c = first_check; c < points->num_columns(); ++c)
        {
          const auto &name = points->field(c)->name();
          CAPTURE(name);
          const auto extra_column = extra_points->GetColumnByName(name);
          REQUIRE(extra_column);
          REQUIRE(extra_column->Equals(points->column(c)->Slice(row, 1)));
        }
        std::ostringstream request;
        request << "i=" << i << ",j=" << j << ",attempt=" << attempt << ",n_steps=" << steps << ",window_length=" << requested_window
                << ",histogram_bins=50,angles=true";
        for (const auto &table : {extra_points, extra_windows})
        {
          const auto metadata = table->schema()->metadata();
          REQUIRE(metadata);
          REQUIRE(unwrap(metadata->Get("point_request")) == request.str());
          REQUIRE(unwrap(metadata->Get("config_toml")) == cfg.text);
        }
        checked_histograms = true;
      }
      ++checked_rows;
    }
    REQUIRE(window_row == windows->num_rows());
  }
  REQUIRE(checked_rows == 8);
  REQUIRE(checked_histograms);

  using Catch::Matchers::ContainsSubstring;
  using Catch::Matchers::MessageMatches;
  using Catch::Matchers::StartsWith;
  const auto rejected = root / "rejected";
  const auto missing = root / "missing";
  REQUIRE(std::filesystem::create_directories(missing / "points"));
  REQUIRE(std::filesystem::copy_file(root / "config.toml", missing / "config.toml"));
  const auto metadata = make_metadata(cfg, build);
  REQUIRE(metadata->Delete("ph_checks").ok());
  output_detail::write_file(missing / "points/part-00000.parquet", *output_detail::points_batch(cfg, {}, metadata), false);
  CHECK_THROWS_MATCHES(write_point(missing, 0, 0, 0, cfg.analysis.n_steps, cfg.analysis.window_length, 0, rejected, build, progress),
                       std::runtime_error, MessageMatches(StartsWith("incompatible run:") && ContainsSubstring("<missing>")));

  auto changed = cfg.text;
  changed.insert(changed.find("[output]"), "area_rate_min = 0.002\n");
  {
    std::ofstream config_file(root / "config.toml");
    config_file << changed;
    REQUIRE(config_file.good());
  }
  CHECK_THROWS_MATCHES(write_point(root, 0, 0, 0, cfg.analysis.n_steps, cfg.analysis.window_length, 0, rejected, build, progress),
                       std::runtime_error,
                       MessageMatches(StartsWith("incompatible run:") && ContainsSubstring("0.001") && ContainsSubstring("0.002")));
  CHECK_FALSE(std::filesystem::exists(rejected));
}

TEST_CASE("Point flags follow the label horizon", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-point-horizon-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const build_info build{"test-hash", "test-compiler", "Release"};
  std::ostringstream progress;
  const auto direct_dir = root / "direct";
  const auto direct_cfg = horizon_config(direct_dir, 1000000, 0);
  const auto input = make_task(direct_cfg, 0, 0, 0);
  const auto direct = label_orbit(input.m, input.s0, direct_cfg.analysis, direct_cfg.labels);
  CHECK(direct.label == regime::chaotic);
  CHECK(direct.area_screen.has_value());
  CHECK(direct.beta2_unresolved == true);

  const auto confirmed_dir = root / "confirmed";
  const auto confirmed_cfg = horizon_config(confirmed_dir, 100000, 1000000);
  REQUIRE(run(confirmed_cfg, build, progress).chunks_computed == 1);
  REQUIRE(run(direct_cfg, build, progress).chunks_computed == 1);
  const auto direct_point = read_horizon_point(direct_dir, 1000000, root / "direct-point", build, progress, regime::chaotic);
  const auto direct_beta2_unresolved = column<arrow::BooleanArray>(direct_point, "beta2_unresolved");
  REQUIRE(direct_beta2_unresolved->IsValid(0));
  CHECK(direct_beta2_unresolved->Value(0));
  const auto stored_direct = read_table(direct_dir / "points/part-00000.parquet")->Slice(0, 1);
  CHECK(direct_point->Equals(*stored_direct, false, arrow::EqualOptions::Defaults().nans_equal(true)));

  require_null_flags(read_horizon_point(confirmed_dir, 500000, root / "partial-point", build, progress));

  const auto stored_confirmation = read_table(confirmed_dir / "points/part-00000.parquet");
  const auto replay = read_horizon_point(confirmed_dir, 1000000, root / "confirmed-point", build, progress, regime::chaotic);
  CHECK(replay->Equals(*stored_confirmation->Slice(0, 1), false, arrow::EqualOptions::Defaults().nans_equal(true)));
}

TEST_CASE("Point flags are null when generation runs with angles off", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-point-angles-off-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const build_info build{"test-hash", "test-compiler", "Release"};
  std::ostringstream progress;
  for (const bool confirmation_on : {true, false})
  {
    CAPTURE(confirmation_on);
    const auto no_angles_dir = root / (confirmation_on ? "no-angles-confirmation" : "no-angles-direct");
    const auto no_angles_cfg = horizon_config(no_angles_dir, confirmation_on ? 100000 : 1000000, confirmation_on ? 1000000 : 0, false);
    REQUIRE(run(no_angles_cfg, build, progress).chunks_computed == 1);
    const auto stored = read_table(no_angles_dir / "points/part-00000.parquet");
    CHECK(column<arrow::Int64Array>(stored, "n_steps")->Value(0) == no_angles_cfg.analysis.n_steps);
    CHECK(column<arrow::UInt8Array>(stored, "regime")->Value(0) == std::to_underlying(regime::chaotic));
    require_null_flags(read_horizon_point(no_angles_dir, 1000000, no_angles_dir / "point", build, progress));
  }
}

TEST_CASE("Points Parquet preserves both flag values and nulls", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-point-flags-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  const auto cfg = parse_config(small_config(root));
  std::array<output_detail::task_result, 3> rows{};
  for (auto &row : rows)
  {
    row.labelled.result.area_prefix.windows.resize(cfg.analysis.area_windows.size());
    row.labelled.result.area_final.windows.resize(cfg.analysis.area_windows.size());
  }
  rows[0].labelled.beta2_unresolved = true;
  rows[0].labelled.area_screen = area_screen::clear;
  rows[1].labelled.beta2_unresolved = false;
  rows[1].labelled.area_screen = area_screen::long_contraction;
  const auto path = root / "points.parquet";
  const auto metadata = make_metadata(cfg, {"test", "test", "Release"});
  output_detail::write_file(path, *output_detail::points_batch(cfg, rows, metadata), false);
  const auto points = read_table(path);
  REQUIRE(points->num_rows() == 3);
  const auto check = [&](const std::string &name, bool first)
  {
    CAPTURE(name);
    const auto flags = column<arrow::BooleanArray>(points, name);
    REQUIRE(flags->IsValid(0));
    REQUIRE(flags->IsValid(1));
    CHECK(flags->Value(0) == first);
    CHECK(flags->Value(1) == !first);
    CHECK(flags->IsNull(2));
  };
  check("beta2_unresolved", true);
  const auto screen = column<arrow::UInt8Array>(points, "area_screen");
  REQUIRE(screen->IsValid(0));
  REQUIRE(screen->IsValid(1));
  CHECK(screen->Value(0) == 0);
  CHECK(screen->Value(1) == 2);
  CHECK(screen->IsNull(2));
}

TEST_CASE("Point recomputation rejects invalid indices and analysis options", "[generator]")
{
  auto cfg = parse_config(small_config("unused"));
  for (const auto indices :
       std::array<std::array<std::int64_t, 3>, 6>{{{-1, 0, 0}, {2, 0, 0}, {0, -1, 0}, {0, 2, 0}, {0, 0, -1}, {0, 0, 2}}})
    REQUIRE_THROWS_AS(recompute_point(cfg, indices[0], indices[1], indices[2], 100000, 64, 0), std::out_of_range);
  REQUIRE_THROWS_AS(recompute_point(cfg, 0, 0, 0, 0, 0, 0), std::runtime_error);
  REQUIRE_THROWS_WITH(recompute_point(cfg, 0, 0, 0, -10, 0, 0), "n_steps must be > 0");
  REQUIRE_THROWS_AS(recompute_point(cfg, 0, 0, 0, 100000, 100001, 0), std::runtime_error);
  REQUIRE_THROWS_WITH(recompute_point(cfg, 0, 0, 0, 19999, 64, 0),
                      "n_steps must be at least 10 * the largest area_windows entry of the stored config");
  cfg.analysis.sv_gap_product_steps = 50;
  REQUIRE_THROWS_WITH(recompute_point(cfg, 0, 0, 0, 400, 64, 0), "n_steps must be at least 10 * sv_gap_product_steps of the stored config");
}

TEST_CASE("Point output writes an empty windows table for an escaped orbit", "[generator]")
{
  const auto root = std::filesystem::temp_directory_path() /
                    ("henon-point-escaped-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
  REQUIRE(std::filesystem::create_directory(root));
  const temporary_directory cleanup{root};
  auto cfg = parse_config(small_config(root));
  cfg.x.min = -0.12;
  cfg.y.min = 0.98;
  cfg.analysis.histogram_bins = 0;
  const std::array rows{recompute_point(cfg, 0, 0, 0, 100000, cfg.analysis.window_length, 0)};
  REQUIRE(rows[0].labelled.result.orbit_status == status::escaped);
  CHECK_FALSE(rows[0].labelled.area_screen.has_value());
  const auto metadata = make_metadata(cfg, {"test", "test", "Release"});
  output_detail::write_file(root / "points.parquet", *output_detail::points_batch(cfg, rows, metadata), false);
  output_detail::write_file(root / "windows.parquet", *output_detail::windows_batch(cfg, rows, metadata), true);
  const auto points = read_table(root / "points.parquet");
  REQUIRE(points->num_rows() == 1);
  for (const auto length : cfg.analysis.area_windows)
  {
    CHECK(column<arrow::DoubleArray>(points, std::format("area_rate_min_prefix_{}", length))->IsNull(0));
    CHECK(column<arrow::Int64Array>(points, std::format("area_nonpos_final_{}", length))->IsNull(0));
  }
  CHECK(column<arrow::DoubleArray>(points, "area_drawdown_final")->IsNull(0));
  CHECK(column<arrow::UInt8Array>(points, "area_screen")->IsNull(0));
  REQUIRE(read_table(root / "windows.parquet")->num_rows() == 0);
}
