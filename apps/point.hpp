#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <ostream>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>

#include "generator.hpp"

namespace henon_data
{
  inline output_detail::task_result recompute_point(const config &cfg, std::int64_t i, std::int64_t j, std::int64_t attempt,
                                                    std::int64_t n_steps, std::int64_t window_length, std::size_t histogram_bins)
  {
    if (i < 0 || i >= cfg.x.n)
      throw std::out_of_range("i is outside the grid");
    if (j < 0 || j >= cfg.y.n)
      throw std::out_of_range("j is outside the grid");
    if (attempt < 0 || attempt >= cfg.attempts)
      throw std::out_of_range("attempt is outside the grid");
    auto opt = cfg.analysis;
    opt.n_steps = n_steps;
    opt.window_length = window_length;
    opt.histogram_bins = histogram_bins;
    // The point tool computes angles for diagnostics. The histograms need these angles.
    opt.angles = true;
    if (n_steps > 0 && opt.sv_gap_product_steps > prefix_steps(n_steps))
      throw std::runtime_error("n_steps must be at least 10 * sv_gap_product_steps of the stored config");
    if (n_steps > 0 && !opt.area_windows.empty() && opt.area_windows.back() > prefix_steps(n_steps))
      throw std::runtime_error("n_steps must be at least 10 * the largest area_windows entry of the stored config");
    if (const auto message = validate(opt); !message.empty())
      throw std::runtime_error(message);
    constexpr auto int32_max = std::numeric_limits<std::int32_t>::max();
    if (window_length > int32_max || histogram_bins > static_cast<std::size_t>(int32_max))
      throw std::runtime_error("window_length or histogram_bins exceeds supported output dimensions");
    const auto task = make_task(cfg, i, j, attempt);
    const auto pilot_steps = cfg.analysis.n_steps;
    const auto horizon = label_detail::label_horizon(pilot_steps, cfg.labels);
    // A request gets flags only at the label horizon H, and only if the generator would run H for that pixel.
    // The tool replays the pilot to decide this. It does not read the generator output.
    const bool confirm_at_horizon = n_steps == horizon && horizon > pilot_steps;
    bool decides_label = n_steps == horizon && horizon == pilot_steps && cfg.analysis.angles;
    // PH and hyperbolic pilot labels need an angle minimum. With angles off, the generator skips confirmation.
    if (cfg.analysis.angles && confirm_at_horizon)
    {
      auto pilot_options = cfg.analysis;
      pilot_options.window_length = 0;
      pilot_options.histogram_bins = 0;
      pilot_options.sv_gap_product_steps = 0;
      pilot_options.area_windows.clear();
      pilot_options.diagnostics = false;
      const auto pilot = label_detail::run_analysis(task.m, task.s0, pilot_options, cfg.labels, label_detail::run_role::pilot);
      decides_label = label_detail::confirmation_candidate(pilot.label);
    }
    const auto role = decides_label ? label_detail::run_role::decides_label : label_detail::run_role::pilot;
    opt.diagnostics = true;
    return {static_cast<std::int32_t>(i),
            static_cast<std::int32_t>(j),
            static_cast<std::int32_t>(attempt),
            task.x,
            task.y,
            task.seed,
            task.s0,
            label_detail::run_analysis(task.m, task.s0, opt, cfg.labels, role)};
  }
  inline void write_point(const std::filesystem::path &run_dir, std::int64_t i, std::int64_t j, std::int64_t attempt, std::int64_t n_steps,
                          std::int64_t window_length, std::size_t histogram_bins, const std::filesystem::path &out_dir,
                          const build_info &build, std::ostream &warnings)
  {
    const auto cfg = load_config(run_dir / "config.toml");
    if (window_length == 0)
      throw std::runtime_error("window_length must be positive to write windows.parquet");
    const auto metadata = make_metadata(cfg, build);
    const auto expected_checks = output_detail::unwrap(metadata->Get("ph_checks"));
    std::optional<std::string> stored_hash;
    for (const auto &entry : std::filesystem::directory_iterator(run_dir / "points"))
    {
      if (!entry.is_regular_file() || entry.path().extension() != ".parquet")
        continue;
      const auto source = output_detail::unwrap(arrow::io::ReadableFile::Open(entry.path().string()));
      const auto footer = parquet::ReadMetaData(source);
      const auto stored_metadata = footer->key_value_metadata();
      const auto stored_checks =
          stored_metadata ? stored_metadata->Get("ph_checks") : arrow::Result<std::string>(arrow::Status::KeyError("ph_checks"));
      if (!stored_checks.ok() || *stored_checks != expected_checks)
        throw std::runtime_error(
            std::format("incompatible run: stored ph_checks {}, expected {}. Regenerate the run or use the henon_point build that made it.",
                        stored_checks.ok() ? *stored_checks : "<missing>", expected_checks));
      stored_hash = output_detail::unwrap(stored_metadata->Get("git_hash"));
      break;
    }
    if (!stored_hash)
      throw std::runtime_error("run has no points Parquet file");
    if (*stored_hash != build.git_hash)
      std::println(warnings, "warning: run git_hash {} differs from this build {}; recomputing anyway", *stored_hash, build.git_hash);

    const std::array rows{recompute_point(cfg, i, j, attempt, n_steps, window_length, histogram_bins)};
    auto output_cfg = cfg;
    output_cfg.analysis.n_steps = n_steps;
    output_cfg.analysis.window_length = window_length;
    output_cfg.analysis.histogram_bins = histogram_bins;
    output_cfg.analysis.angles = true;
    metadata->Append("point_request", std::format("i={},j={},attempt={},n_steps={},window_length={},histogram_bins={},angles=true", i, j,
                                                  attempt, n_steps, window_length, histogram_bins));
    const auto points = output_detail::points_batch(output_cfg, rows, metadata);
    const auto windows = output_detail::windows_batch(output_cfg, rows, metadata);
    const auto diagnostics = output_detail::diagnostics_batch(output_cfg, rows.front(), metadata);
    std::filesystem::create_directories(out_dir);
    output_detail::write_file(out_dir / "windows.parquet", *windows, true);
    output_detail::write_file(out_dir / "diagnostics.parquet", *diagnostics, false);
    output_detail::write_file(out_dir / "points.parquet", *points, false);
  }
} // namespace henon_data
