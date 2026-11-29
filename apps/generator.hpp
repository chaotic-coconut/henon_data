#pragma once

#include <parquet/file_reader.h>

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <ostream>
#include <print>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "config.hpp"
#include "henon_data/seed.hpp"
#include "output.hpp"

namespace henon_data
{
  inline henon_map map_at(const config &cfg, double x, double y)
  {
    if (cfg.family == map_family::quadratic)
      return cfg.x.name == "M1" ? quadratic(x, y, cfg.B) : quadratic(y, x, cfg.B);
    return cfg.x.name == "A" ? cubic(x, y, cfg.B) : cubic(y, x, cfg.B);
  }

  // The cubic start box uses the origin. The quadratic start box uses z+ on the diagonal.
  // When the quadratic equation has no real root, the start box uses its vertex z = kappa / 2.
  inline vec3 center(const config &cfg, const henon_map &m)
  {
    if (cfg.family == map_family::cubic)
      return {};
    const auto fixed_point = quadratic_fixed_point(m);
    const double zp = fixed_point ? *fixed_point : quadratic_kappa(m) / 2.;
    return {zp, zp, zp};
  }

  struct task_input
  {
    double x, y;
    henon_map m;
    std::uint64_t seed;
    vec3 s0;
  };

  inline task_input make_task(const config &cfg, std::int64_t i, std::int64_t j, std::int64_t attempt)
  {
    const double x = axis_value(cfg.x, i);
    const double y = axis_value(cfg.y, j);
    const auto m = map_at(cfg, x, y);
    const auto seed =
        seed_for(cfg.family, static_cast<std::uint64_t>(i), static_cast<std::uint64_t>(j), static_cast<std::uint64_t>(attempt));
    const auto s0 = initial_condition(seed, center(cfg, m), cfg.delta);
    return {x, y, m, seed, s0};
  }

  struct build_info
  {
    std::string git_hash, compiler, build_type;
  };

  inline std::shared_ptr<arrow::KeyValueMetadata> make_metadata(const config &cfg, const build_info &build)
  {
    const auto &label_settings = cfg.labels;
    std::string windows = "[";
    for (const auto [i, length] : cfg.analysis.area_windows | std::views::enumerate)
    {
      if (i != 0)
        windows += ',';
      std::format_to(std::back_inserter(windows), "{}", length);
    }
    windows += ']';
    const auto ph_checks =
        std::format(R"({{"area_windows":{},"area_rate_window":{},"area_rate_min":{},"area_long_window":{},)"
                    R"("area_keep_ratio":{},"beta2_fall_ratio":{},"sv_gap_product_steps":{}}})",
                    windows, label_settings.area_rate_window, label_settings.area_rate_min, label_settings.area_long_window,
                    label_settings.area_keep_ratio, label_settings.beta2_fall_ratio, cfg.analysis.sv_gap_product_steps);
    return arrow::key_value_metadata(
        {"config_toml", "git_hash", "compiler", "build_type", "regime_names", "status_names", "ph_checks", "area_screen_names"},
        {cfg.text, build.git_hash, build.compiler, build.build_type, "0:escaped,1:regular,2:chaotic,3:pseudohyperbolic,4:hyperbolic",
         "0:success,1:escaped", ph_checks, "0:clear,1:unresolved,2:long_contraction"});
  }

  struct run_summary
  {
    std::int64_t chunks_total, chunks_computed, chunks_skipped;
    std::array<std::int64_t, 5> regime_counts;
  };

  inline std::int64_t chunk_count(const config &cfg)
  {
    const auto chunks = std::views::iota(std::int64_t{0}, cfg.x.n * cfg.y.n) | std::views::chunk(cfg.chunk_pixels);
    return static_cast<std::int64_t>(std::ranges::size(chunks));
  }

  namespace generator_detail
  {
    inline std::string chunk_filename(std::int64_t chunk) { return std::format("part-{:05}.parquet", chunk); }

    inline std::int64_t chunk_index(const std::filesystem::path &path)
    {
      constexpr std::string_view prefix = "part-";
      const auto name = path.filename().string();
      if (name.starts_with(prefix))
      {
        std::int64_t chunk = 0;
        const auto parsed = std::from_chars(name.data() + prefix.size(), name.data() + name.size(), chunk);
        if (parsed.ec == std::errc{} && chunk >= 0 && name == chunk_filename(chunk))
          return chunk;
      }
      throw std::runtime_error(path.string() + " does not have a valid chunk filename");
    }

    // Returns true if the output already holds this config. Throws if it holds a different config.
    inline bool output_has_config(const std::filesystem::path &config_path, const std::string &config_text)
    {
      if (!std::filesystem::exists(config_path))
        return false;
      std::ifstream input(config_path, std::ios::binary);
      if (!input)
        throw std::runtime_error("cannot read output config.toml");
      const std::string existing{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
      if (input.bad())
        throw std::runtime_error("cannot read output config.toml");
      if (existing != config_text)
        throw std::runtime_error("output directory belongs to a different config");
      return true;
    }

    inline std::vector<bool> completed_chunks(const config &cfg, const build_info &build, const std::filesystem::path &directory,
                                              const std::shared_ptr<arrow::KeyValueMetadata> &metadata, std::int64_t chunks)
    {
      const auto check_metadata = [&metadata](const std::filesystem::path &path)
      {
        const auto source = output_detail::unwrap(arrow::io::ReadableFile::Open(path.string()));
        const auto footer = parquet::ReadMetaData(source);
        const auto stored = footer->key_value_metadata();
        for (const auto key : {"config_toml", "git_hash", "compiler", "build_type", "ph_checks"})
        {
          const auto expected = output_detail::unwrap(metadata->Get(key));
          const auto actual = stored ? stored->Get(key) : arrow::Result<std::string>(arrow::Status::KeyError(key));
          if (!actual.ok() || *actual != expected)
            throw std::runtime_error(path.string() + " was written by a different config or build; use a new output directory");
        }
        const auto check_identity = [&](const char *key, const std::string &expected)
        {
          const auto actual = stored->Get(key);
          if (!actual.ok() || *actual != expected)
            throw std::runtime_error(std::format("{} has mismatched {} metadata: expected {}, got {}", path.string(), key, expected,
                                                 actual.ok() ? *actual : "<missing>"));
        };
        check_identity("chunk_index", std::to_string(chunk_index(path)));
        check_identity("table_kind", path.parent_path().filename().string());
      };
      std::vector<std::filesystem::path> existing_files;
      for (const auto &folder : {directory / "points", directory / "windows"})
      {
        if (std::filesystem::exists(folder))
          for (const auto &entry : std::filesystem::directory_iterator(folder))
            if (entry.path().extension() == ".parquet" && std::filesystem::is_regular_file(entry.symlink_status()))
              existing_files.push_back(entry.path());
      }
      if (!existing_files.empty() && (build.git_hash.ends_with("-dirty") || build.git_hash == "unknown"))
        throw std::runtime_error(std::format("build {} is not a clean commit and cannot resume; delete {} or commit and rebuild",
                                             build.git_hash, cfg.directory));
      std::ranges::sort(existing_files);
      for (const auto &path : existing_files)
        check_metadata(path);
      const auto has_validated_file = [&existing_files](const std::filesystem::path &path)
      {
        if (std::ranges::binary_search(existing_files, path))
          return true;
        if (std::filesystem::exists(std::filesystem::symlink_status(path)))
          throw std::runtime_error(path.string() + " is not a validated regular chunk file");
        return false;
      };
      std::vector<bool> done(static_cast<std::size_t>(chunks));
      for (const auto chunk : std::views::iota(std::int64_t{0}, chunks))
      {
        const auto filename = chunk_filename(chunk);
        const bool points_done = has_validated_file(directory / "points" / filename);
        const bool windows_done = cfg.analysis.window_length == 0 || has_validated_file(directory / "windows" / filename);
        done[static_cast<std::size_t>(chunk)] = points_done && windows_done;
      }
      return done;
    }

    inline void compute_chunk(const config &cfg, std::int64_t chunk, std::int64_t first_pixel, std::int64_t pixel_count,
                              const std::filesystem::path &points_path, const std::filesystem::path &windows_path,
                              const std::shared_ptr<arrow::KeyValueMetadata> &metadata, run_summary &summary)
    {
      const auto tasks = pixel_count * cfg.attempts;
      std::vector<output_detail::task_result> rows(static_cast<std::size_t>(tasks));
      std::vector<std::exception_ptr> errors(static_cast<std::size_t>(tasks));
#pragma omp parallel for schedule(dynamic, 1)
      for (std::int64_t t = 0; t < tasks; ++t)
      {
        const auto index = static_cast<std::size_t>(t);
        try
        {
          const auto p = first_pixel + t / cfg.attempts;
          const auto i = p % cfg.x.n;
          const auto j = p / cfg.x.n;
          const auto attempt = t % cfg.attempts;
          const auto task = make_task(cfg, i, j, attempt);
          rows[index] = {static_cast<std::int32_t>(i),
                         static_cast<std::int32_t>(j),
                         static_cast<std::int32_t>(attempt),
                         task.x,
                         task.y,
                         task.seed,
                         task.s0,
                         label_orbit(task.m, task.s0, cfg.analysis, cfg.labels)};
        }
        catch (...)
        {
          errors[index] = std::current_exception();
        }
      }
      for (const auto &error : errors)
        if (error)
          std::rethrow_exception(error);
      const auto file_metadata = [&metadata, chunk](const char *kind)
      {
        auto copy = metadata->Copy();
        copy->Append("chunk_index", std::to_string(chunk));
        copy->Append("table_kind", kind);
        return copy;
      };
      if (cfg.analysis.window_length > 0)
        output_detail::write_file(windows_path, *output_detail::windows_batch(cfg, rows, file_metadata("windows")), true);
      output_detail::write_file(points_path, *output_detail::points_batch(cfg, rows, file_metadata("points")), false);
      for (const auto &row : rows)
        ++summary.regime_counts[std::to_underlying(row.labelled.label)];
      ++summary.chunks_computed;
    }

    inline void print_progress(std::ostream &progress, const run_summary &summary, std::int64_t chunk, bool skipped,
                               std::chrono::steady_clock::time_point begin, double computed_seconds)
    {
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
      const double eta = summary.chunks_computed == 0 ? 0.
                                                      : computed_seconds / static_cast<double>(summary.chunks_computed) *
                                                            static_cast<double>(summary.chunks_total - chunk - 1);
      std::println(progress,
                   "chunk {}/{} {} elapsed {:.1f}s ETA {:.1f}s regimes escaped={} regular={} chaotic={} pseudohyperbolic={} hyperbolic={}",
                   chunk + 1, summary.chunks_total, skipped ? "skipped" : "computed", elapsed, eta, summary.regime_counts[0],
                   summary.regime_counts[1], summary.regime_counts[2], summary.regime_counts[3], summary.regime_counts[4]);
    }
  } // namespace generator_detail

  inline run_summary run(const config &cfg, const build_info &build, std::ostream &progress)
  {
    const auto pixels = cfg.x.n * cfg.y.n;
    const auto chunks = chunk_count(cfg);
    const auto pixel_chunks = std::views::iota(std::int64_t{0}, pixels) | std::views::chunk(cfg.chunk_pixels);
    const std::filesystem::path directory(cfg.directory);
    const auto config_path = directory / "config.toml";
    const bool config_exists = generator_detail::output_has_config(config_path, cfg.text);
    const auto metadata = make_metadata(cfg, build);
    const auto done = generator_detail::completed_chunks(cfg, build, directory, metadata, chunks);
    std::filesystem::create_directories(directory / "points");
    if (cfg.analysis.window_length > 0)
      std::filesystem::create_directories(directory / "windows");
    if (!config_exists)
    {
      const auto temporary = directory / "config.toml.tmp";
      std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
      output.write(cfg.text.data(), static_cast<std::streamsize>(cfg.text.size()));
      output.close();
      if (!output)
        throw std::runtime_error("cannot write output config.toml");
      output_detail::publish_file(temporary, config_path);
    }
    run_summary summary{chunks, 0, 0, {}};
    const auto begin = std::chrono::steady_clock::now();
    double computed_seconds = 0.;
    for (const auto [chunk, pixel_chunk] : pixel_chunks | std::views::enumerate)
    {
      const auto filename = generator_detail::chunk_filename(chunk);
      const auto points_path = directory / "points" / filename;
      const auto windows_path = directory / "windows" / filename;
      const bool skipped = done[static_cast<std::size_t>(chunk)];
      if (skipped)
        ++summary.chunks_skipped;
      else
      {
        const auto chunk_begin = std::chrono::steady_clock::now();
        generator_detail::compute_chunk(cfg, chunk, pixel_chunk.front(), static_cast<std::int64_t>(std::ranges::size(pixel_chunk)),
                                        points_path, windows_path, metadata, summary);
        computed_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - chunk_begin).count();
      }
      generator_detail::print_progress(progress, summary, chunk, skipped, begin, computed_seconds);
    }
    return summary;
  }
} // namespace henon_data
