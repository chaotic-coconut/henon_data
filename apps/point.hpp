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
    opt.angles = true;
    if (const auto message = validate(opt); !message.empty())
      throw std::runtime_error(message);
    constexpr auto int32_max = std::numeric_limits<std::int32_t>::max();
    if (window_length > int32_max || histogram_bins > static_cast<std::size_t>(int32_max))
      throw std::runtime_error("window_length or histogram_bins exceeds supported output dimensions");
    const auto task = make_task(cfg, i, j, attempt);
    const auto initial_steps = cfg.analysis.n_steps;
    const auto horizon = label_detail::label_horizon(initial_steps, cfg.labels);
    const bool confirm_at_horizon = n_steps == horizon && horizon > initial_steps;
    const bool needs_pilot_for_margins =
        n_steps > initial_steps && std::ranges::any_of(cfg.labels.area_margins, [](double fraction) { return fraction > 0.; });
    bool decides_label = n_steps == horizon && horizon == initial_steps && cfg.analysis.angles;
    std::optional<double> initial_mean;
    // Without angles the generator cannot label a pilot PH or hyperbolic (both need min_beta1 or min_beta2), so it
    // never confirmed this pixel and no positive margin can be derived: skip the pilot.
    if (cfg.analysis.angles && (confirm_at_horizon || needs_pilot_for_margins))
    {
      auto initial_opt = cfg.analysis;
      initial_opt.window_length = 0;
      initial_opt.histogram_bins = 0;
      initial_opt.sv_gap_window = 0;
      const auto initial = label_detail::run_analysis(task.m, task.s0, std::move(initial_opt), cfg.labels, false);
      if (label_detail::confirmation_candidate(initial.label))
      {
        decides_label = confirm_at_horizon;
        initial_mean = label_detail::mean_area(initial.result);
      }
    }
    return {static_cast<std::int32_t>(i),
            static_cast<std::int32_t>(j),
            static_cast<std::int32_t>(attempt),
            task.x,
            task.y,
            task.seed,
            task.s0,
            label_detail::run_analysis(task.m, task.s0, std::move(opt), cfg.labels, decides_label, initial_mean)};
  }
  inline void write_point(const std::filesystem::path &run_dir, std::int64_t i, std::int64_t j, std::int64_t attempt, std::int64_t n_steps,
                          std::int64_t window_length, std::size_t histogram_bins, const std::filesystem::path &out_dir,
                          const build_info &build, std::ostream &warnings)
  {
    const auto cfg = load_config(run_dir / "config.toml");
    if (window_length == 0)
      throw std::runtime_error("window_length must be positive to write windows.parquet");
    std::optional<std::string> stored_hash;
    for (const auto &entry : std::filesystem::directory_iterator(run_dir / "points"))
    {
      if (!entry.is_regular_file() || entry.path().extension() != ".parquet")
        continue;
      const auto source = output_detail::unwrap(arrow::io::ReadableFile::Open(entry.path().string()));
      const auto footer = parquet::ReadMetaData(source);
      const auto metadata = footer->key_value_metadata();
      if (!metadata)
        throw std::runtime_error("run points file has no metadata");
      stored_hash = output_detail::unwrap(metadata->Get("git_hash"));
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
    const auto metadata = make_metadata(output_cfg, build);
    metadata->Append("point_request", std::format("i={},j={},attempt={},n_steps={},window_length={},histogram_bins={}", i, j, attempt,
                                                  n_steps, window_length, histogram_bins));
    const auto points = output_detail::points_batch(output_cfg, rows, metadata);
    const auto windows = output_detail::windows_batch(output_cfg, rows, metadata);
    std::filesystem::create_directories(out_dir);
    output_detail::write_file(out_dir / "windows.parquet", *windows, true);
    output_detail::write_file(out_dir / "points.parquet", *points, false);
  }
} // namespace henon_data
