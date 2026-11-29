#pragma once

#include <arrow/api.h>
#include <arrow/io/api.h>
#include <parquet/arrow/writer.h>
#include <parquet/properties.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <format>
#include <limits>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include "config.hpp"

namespace henon_data::output_detail
{
  inline void check(const arrow::Status &status)
  {
    if (!status.ok())
      throw std::runtime_error(status.ToString());
  }

  template <class T>
  T unwrap(arrow::Result<T> result)
  {
    check(result.status());
    return std::move(result).ValueOrDie();
  }

  struct task_result
  {
    std::int32_t i, j, attempt;
    double x, y;
    std::uint64_t seed;
    vec3 s0;
    labelled_orbit labelled;
  };

  struct batch_builder
  {
    std::vector<const task_result *> rows;
    std::vector<std::shared_ptr<arrow::Field>> fields;
    std::vector<std::shared_ptr<arrow::Array>> arrays;

    template <class Builder, class Get>
    void column(const std::string &name, Get get)
    {
      Builder builder;
      check(builder.Reserve(static_cast<std::int64_t>(rows.size())));
      for (const auto *row : rows)
      {
        const auto value = get(*row);
        if constexpr (requires { value.has_value(); })
          check(value ? builder.Append(*value) : builder.AppendNull());
        else
          check(builder.Append(value));
      }
      add(name, unwrap(builder.Finish()));
    }

    template <class Builder, class Values>
    void list_column(const std::string &name, const Values &values)
    {
      const auto items = std::make_shared<Builder>();
      arrow::ListBuilder builder(arrow::default_memory_pool(), items);
      check(builder.Append());
      check(items->Builder::Resize(static_cast<std::int64_t>(std::ranges::size(values))));
      for (const auto value : values)
        items->UnsafeAppend(value);
      add(name, unwrap(builder.Finish()));
    }

    void add(const std::string &name, std::shared_ptr<arrow::Array> array)
    {
      fields.push_back(arrow::field(name, array->type()));
      arrays.push_back(std::move(array));
    }

    std::shared_ptr<arrow::RecordBatch> finish(const std::shared_ptr<arrow::KeyValueMetadata> &metadata)
    {
      auto batch = arrow::RecordBatch::Make(arrow::schema(fields, metadata), static_cast<std::int64_t>(rows.size()), arrays);
      check(batch->ValidateFull());
      return batch;
    }
  };

  inline std::shared_ptr<arrow::RecordBatch> points_batch(const config &cfg, std::span<const task_result> rows,
                                                          const std::shared_ptr<arrow::KeyValueMetadata> &metadata)
  {
    batch_builder b;
    for (const auto &row : rows)
      b.rows.push_back(&row);
    b.column<arrow::Int32Builder>("i", [](const auto &r) { return r.i; });
    b.column<arrow::Int32Builder>("j", [](const auto &r) { return r.j; });
    b.column<arrow::Int32Builder>("attempt", [](const auto &r) { return r.attempt; });
    b.column<arrow::DoubleBuilder>(cfg.x.name, [](const auto &r) { return r.x; });
    b.column<arrow::DoubleBuilder>(cfg.y.name, [](const auto &r) { return r.y; });
    b.column<arrow::UInt64Builder>("seed", [](const auto &r) { return r.seed; });
    for (const auto [c, name] : std::array{"x0", "y0", "z0"} | std::views::enumerate)
      b.column<arrow::DoubleBuilder>(name, [c](const auto &r) { return r.s0[c]; });
    b.column<arrow::UInt8Builder>("status", [](const auto &r) { return std::to_underlying(r.labelled.result.orbit_status); });
    b.column<arrow::UInt8Builder>("regime", [](const auto &r) { return std::to_underlying(r.labelled.label); });
    for (const auto [c, name] : std::array{"le1", "le2", "le3"} | std::views::enumerate)
      b.column<arrow::DoubleBuilder>(name, [c](const auto &r) { return r.labelled.result.lyapunov_exponents[c]; });
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    b.column<arrow::DoubleBuilder>("min_beta1", [=](const auto &r) { return r.labelled.result.min_beta1.value_or(nan); });
    b.column<arrow::DoubleBuilder>("min_beta2", [=](const auto &r) { return r.labelled.result.min_beta2.value_or(nan); });
    b.column<arrow::Int64Builder>("n_steps", [](const auto &r) { return r.labelled.n_steps; });
    if (cfg.analysis.histogram_bins > 0)
    {
      b.column<arrow::UInt64Builder>("beta1_below",
                                     [](const auto &r)
                                     {
                                       const auto &h = r.labelled.result.beta1_histogram;
                                       return h ? h->below : std::uint64_t{};
                                     });
      b.column<arrow::UInt64Builder>("beta2_below",
                                     [](const auto &r)
                                     {
                                       const auto &h = r.labelled.result.beta2_histogram;
                                       return h ? h->below : std::uint64_t{};
                                     });
      for (int which = 0; which < 2; ++which)
      {
        arrow::UInt64Builder values;
        for (const auto *row : b.rows)
        {
          const auto &a = row->labelled.result;
          const auto &h = which == 0 ? a.beta1_histogram : a.beta2_histogram;
          for (std::size_t k = 0; k < cfg.analysis.histogram_bins; ++k)
            check(values.Append(h ? h->counts[k] : std::uint64_t{}));
        }
        auto lists =
            unwrap(arrow::FixedSizeListArray::FromArrays(unwrap(values.Finish()), static_cast<std::int32_t>(cfg.analysis.histogram_bins)));
        b.add(which == 0 ? "beta1_hist" : "beta2_hist", std::move(lists));
      }
    }
    b.column<arrow::DoubleBuilder>("min_beta2_prefix", [](const auto &r) { return r.labelled.result.min_beta2_prefix; });
    for (const auto &[suffix, member] : {std::pair{"prefix", &analysis::area_prefix}, std::pair{"final", &analysis::area_final}})
    {
      for (const auto [i, length] : cfg.analysis.area_windows | std::views::enumerate)
      {
        b.column<arrow::DoubleBuilder>(std::format("area_rate_min_{}_{}", suffix, length),
                                       [member, i](const auto &r) -> std::optional<double>
                                       {
                                         const auto &a = r.labelled.result;
                                         if (a.orbit_status == status::escaped)
                                           return std::nullopt;
                                         const auto rate = (a.*member).windows[i].min_rate;
                                         return std::isnan(rate) ? std::nullopt : std::optional{rate};
                                       });
        b.column<arrow::Int64Builder>(std::format("area_nonpos_{}_{}", suffix, length),
                                      [member, i](const auto &r) -> std::optional<std::int64_t>
                                      {
                                        const auto &a = r.labelled.result;
                                        if (a.orbit_status == status::escaped)
                                          return std::nullopt;
                                        return (a.*member).windows[i].nonpositive;
                                      });
      }
      b.column<arrow::DoubleBuilder>(std::format("area_drawdown_{}", suffix),
                                     [member](const auto &r) -> std::optional<double>
                                     {
                                       const auto &a = r.labelled.result;
                                       if (a.orbit_status == status::escaped)
                                         return std::nullopt;
                                       return (a.*member).drawdown;
                                     });
    }
    b.column<arrow::BooleanBuilder>("beta2_unresolved", [](const auto &r) { return r.labelled.beta2_unresolved; });
    b.column<arrow::UInt8Builder>("area_screen",
                                  [](const auto &r) { return r.labelled.area_screen.transform(std::to_underlying<area_screen>); });
    b.column<arrow::DoubleBuilder>("sv_gap_min_prefix", [](const auto &r) { return r.labelled.result.sv_gap_min_prefix; });
    b.column<arrow::DoubleBuilder>("sv_gap_min_final", [](const auto &r) { return r.labelled.result.sv_gap_min_final; });
    return b.finish(metadata);
  }

  inline std::shared_ptr<arrow::RecordBatch> windows_batch(const config &cfg, std::span<const task_result> rows,
                                                           const std::shared_ptr<arrow::KeyValueMetadata> &metadata)
  {
    batch_builder b;
    for (const auto &row : rows)
      if (row.labelled.result.orbit_status == status::success)
        b.rows.push_back(&row);
    b.column<arrow::Int32Builder>("i", [](const auto &r) { return r.i; });
    b.column<arrow::Int32Builder>("j", [](const auto &r) { return r.j; });
    b.column<arrow::Int32Builder>("attempt", [](const auto &r) { return r.attempt; });
    b.column<arrow::UInt8Builder>("regime", [](const auto &r) { return std::to_underlying(r.labelled.label); });
    for (const auto [c, name] : std::array{"x0", "y0", "z0"} | std::views::enumerate)
      b.column<arrow::DoubleBuilder>(name, [c](const auto &r) { return r.labelled.result.window_start[c]; });
    arrow::FloatBuilder values;
    for (const auto *row : b.rows)
      check(values.AppendValues(row->labelled.result.window));
    b.add("series",
          unwrap(arrow::FixedSizeListArray::FromArrays(unwrap(values.Finish()), static_cast<std::int32_t>(cfg.analysis.window_length))));
    return b.finish(metadata);
  }

  inline std::shared_ptr<arrow::RecordBatch> diagnostics_batch(const config &cfg, const task_result &row,
                                                               const std::shared_ptr<arrow::KeyValueMetadata> &metadata)
  {
    batch_builder b;
    b.rows.push_back(&row);
    b.column<arrow::Int32Builder>("i", [](const auto &r) { return r.i; });
    b.column<arrow::Int32Builder>("j", [](const auto &r) { return r.j; });
    b.column<arrow::Int32Builder>("attempt", [](const auto &r) { return r.attempt; });
    const auto &data = row.labelled.result.diagnostics.value();
    b.list_column<arrow::FloatBuilder>("area_increment", data.area_increment);
    b.list_column<arrow::FloatBuilder>("stretch_u", data.stretch_u);
    b.list_column<arrow::FloatBuilder>("sin_beta1", data.sin_beta1);
    b.list_column<arrow::FloatBuilder>("sin_beta2", data.sin_beta2);
    b.list_column<arrow::DoubleBuilder>("sv_gap_blocks", data.sv_gap_blocks);
    b.list_column<arrow::Int64Builder>("checkpoint_steps", data.checkpoints | std::views::transform(&diagnostic_checkpoint::steps));
    for (const auto [c, name] : std::array{"checkpoint_le1", "checkpoint_le2", "checkpoint_le3"} | std::views::enumerate)
      b.list_column<arrow::DoubleBuilder>(name,
                                          data.checkpoints | std::views::transform([c](const auto &p) { return p.lyapunov_exponents[c]; }));
    b.list_column<arrow::DoubleBuilder>("checkpoint_min_beta1",
                                        data.checkpoints | std::views::transform(&diagnostic_checkpoint::min_beta1));
    b.list_column<arrow::DoubleBuilder>("checkpoint_min_beta2",
                                        data.checkpoints | std::views::transform(&diagnostic_checkpoint::min_beta2));
    b.list_column<arrow::DoubleBuilder>("checkpoint_sv_gap_min",
                                        data.checkpoints | std::views::transform(&diagnostic_checkpoint::sv_gap_min));
    for (const auto [i, length] : cfg.analysis.area_windows | std::views::enumerate)
    {
      b.list_column<arrow::DoubleBuilder>(std::format("checkpoint_area_rate_min_{}", length),
                                          data.checkpoints |
                                              std::views::transform([i](const auto &p) { return p.area.windows[i].min_rate; }));
      b.list_column<arrow::Int64Builder>(std::format("checkpoint_area_nonpos_{}", length),
                                         data.checkpoints |
                                             std::views::transform([i](const auto &p) { return p.area.windows[i].nonpositive; }));
      b.column<arrow::Int64Builder>(std::format("area_rate_argmin_{}", length), [&data, i](const auto &) -> std::optional<std::int64_t>
                                    { return data.area_rate_argmin.empty() ? std::nullopt : data.area_rate_argmin[i]; });
      b.list_column<arrow::DoubleBuilder>(std::format("checkpoint_sv_area_rate_min_{}", length),
                                          data.checkpoints |
                                              std::views::transform([i](const auto &p) { return p.sv_windows[i].min_area_rate; }));
      b.list_column<arrow::DoubleBuilder>(std::format("checkpoint_sv_gap_rate_min_{}", length),
                                          data.checkpoints |
                                              std::views::transform([i](const auto &p) { return p.sv_windows[i].min_gap_rate; }));
      b.list_column<arrow::DoubleBuilder>(std::format("checkpoint_sv_ecu_rate_min_{}", length),
                                          data.checkpoints |
                                              std::views::transform([i](const auto &p) { return p.sv_windows[i].min_ecu_rate; }));
    }
    b.list_column<arrow::DoubleBuilder>("checkpoint_area_drawdown",
                                        data.checkpoints | std::views::transform([](const auto &p) { return p.area.drawdown; }));
    return b.finish(metadata);
  }

  inline void sync_to_disk(const std::filesystem::path &path)
  {
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0)
    {
      const int error = errno;
      throw std::system_error(error, std::generic_category(), "open " + path.string());
    }
    const int sync_error = ::fsync(fd) < 0 ? errno : 0;
    const int close_error = ::close(fd) < 0 ? errno : 0;
    if (sync_error != 0)
      throw std::system_error(sync_error, std::generic_category(), "fsync " + path.string());
    if (close_error != 0)
      throw std::system_error(close_error, std::generic_category(), "close " + path.string());
  }

  inline void publish_file(const std::filesystem::path &temporary, const std::filesystem::path &path)
  {
    sync_to_disk(temporary);
    std::filesystem::rename(temporary, path);
    sync_to_disk(path.parent_path());
  }

  inline void write_file(const std::filesystem::path &path, const arrow::RecordBatch &batch, bool windows)
  {
    const auto temporary = std::filesystem::path(path.string() + ".tmp");
    auto sink = unwrap(arrow::io::FileOutputStream::Open(temporary.string()));
    parquet::WriterProperties::Builder properties;
    properties.compression(parquet::Compression::ZSTD)->compression_level(9)->disable_dictionary();
    properties.max_row_group_length(std::max<std::int64_t>(1, batch.num_rows()));
    if (windows)
      properties.encoding("series.list.element", parquet::Encoding::BYTE_STREAM_SPLIT);
    const auto arrow_properties = parquet::ArrowWriterProperties::Builder().store_schema()->build();
    auto writer =
        unwrap(parquet::arrow::FileWriter::Open(*batch.schema(), arrow::default_memory_pool(), sink, properties.build(), arrow_properties));
    check(writer->NewBufferedRowGroup());
    check(writer->WriteRecordBatch(batch));
    check(writer->Close());
    check(sink->Close());
    publish_file(temporary, path);
  }
} // namespace henon_data::output_detail
