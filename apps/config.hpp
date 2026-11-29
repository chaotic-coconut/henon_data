#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

#include <toml++/toml.hpp>

#include "henon_data/analysis.hpp"
#include "henon_data/regime.hpp"

namespace henon_data
{
  struct axis
  {
    std::string name;
    double min;
    double max;
    std::int64_t n;
  };

  struct config
  {
    map_family family;
    double B;
    axis x, y;
    std::int64_t attempts; // runs per pixel, attempt = 0 .. attempts - 1
    double delta;          // half-width of the initial-condition box
    analysis_options analysis;
    label_options labels;
    std::string directory;
    std::int64_t chunk_pixels; // pixels per output file
    std::string text;          // the raw TOML text, stored in the output metadata
  };

  namespace config_detail
  {
    inline std::string key_path(std::string_view prefix, std::string_view key)
    {
      return prefix.empty() ? std::string(key) : std::string(prefix) + "." + std::string(key);
    }

    inline void check_keys(const toml::table &table, std::string_view prefix, std::initializer_list<std::string_view> keys,
                           std::initializer_list<std::string_view> optional_keys = {})
    {
      for (const auto &[key, node] : table)
      {
        if (std::ranges::find(keys, key.str()) == keys.end() && std::ranges::find(optional_keys, key.str()) == optional_keys.end())
          throw std::runtime_error("Unknown key: " + key_path(prefix, key.str()));
      }
      for (const auto key : keys)
        if (!table.contains(key))
          throw std::runtime_error("Missing key: " + key_path(prefix, key));
    }

    inline const toml::table &table_at(const toml::table &parent, std::string_view key, std::string_view prefix = {})
    {
      const auto *node = parent.get(key);
      if (!node)
        throw std::runtime_error("Missing key: " + key_path(prefix, key));
      const auto *table = node->as_table();
      if (!table)
        throw std::runtime_error("Expected table: " + key_path(prefix, key));
      return *table;
    }

    template <class T>
    T value(const toml::table &table, std::string_view key, std::string_view prefix)
    {
      const auto *node = table.get(key);
      const auto path = key_path(prefix, key);
      if (!node)
        throw std::runtime_error("Missing key: " + path);
      bool correct_type = false;
      if constexpr (std::is_same_v<T, std::string>)
        correct_type = node->is_string();
      else if constexpr (std::is_same_v<T, std::int64_t>)
        correct_type = node->is_integer();
      else if constexpr (std::is_same_v<T, double>)
        correct_type = node->is_integer() || node->is_floating_point();
      else if constexpr (std::is_same_v<T, bool>)
        correct_type = node->is_boolean();
      if (!correct_type)
        throw std::runtime_error("Wrong type for " + path);
      const auto result = node->value<T>();
      if (!result)
        throw std::runtime_error("Invalid value for " + path);
      return *result;
    }

    inline axis read_axis(const toml::table &grid, std::string_view key)
    {
      const auto path = key_path("grid", key);
      const auto &table = table_at(grid, key, "grid");
      check_keys(table, path, {"name", "min", "max", "n"});
      axis a{value<std::string>(table, "name", path), value<double>(table, "min", path), value<double>(table, "max", path),
             value<std::int64_t>(table, "n", path)};
      if (a.n < 2)
        throw std::runtime_error(path + ".n must be >= 2");
      if (!(a.max > a.min))
        throw std::runtime_error(path + ".max must be greater than " + path + ".min");
      return a;
    }
  } // namespace config_detail

  inline config parse_config(std::string_view text)
  {
    toml::table root;
    try
    {
      root = toml::parse(text);
    }
    catch (const toml::parse_error &error)
    {
      std::ostringstream message;
      message << "Invalid TOML: " << error;
      throw std::runtime_error(message.str());
    }
    using namespace config_detail;
    check_keys(root, {}, {"map", "grid", "analysis", "labels", "output"});
    const auto &map = table_at(root, "map");
    check_keys(map, "map", {"family", "B"});
    const auto &grid = table_at(root, "grid");
    check_keys(grid, "grid", {"x", "y", "attempts", "delta"});
    const auto &analysis_table = table_at(root, "analysis");
    check_keys(analysis_table, "analysis", {"n_transient", "n_relax", "n_steps", "segment", "angles", "histogram_bins", "window_length"},
               {"area_windows", "sv_gap_product_steps"});
    const auto &labels = table_at(root, "labels");
    check_keys(labels, "labels", {"le_zero", "beta_min", "confirm_steps"},
               {"area_rate_window", "area_rate_min", "area_long_window", "area_keep_ratio", "beta2_fall_ratio"});
    const auto &output = table_at(root, "output");
    check_keys(output, "output", {"directory", "chunk_pixels"});

    config c{};
    const auto family = value<std::string>(map, "family", "map");
    if (family == "quadratic")
      c.family = map_family::quadratic;
    else if (family == "cubic")
      c.family = map_family::cubic;
    else
      throw std::runtime_error("map.family must be quadratic or cubic");
    c.B = value<double>(map, "B", "map");
    const double abs_B = std::abs(c.B);
    // The lower bound limits the scale of the inverse-transpose product.
    // The PH rules assume volume contraction. Since det J = B, this needs abs(B) < 1.
    // The upper bound also limits the coefficients in the escape bounds.
    if (!std::isfinite(c.B) || abs_B < 1e-6 || abs_B >= 1.)
      throw std::runtime_error("map.B must be finite with 1e-6 <= abs(B) < 1");
    c.x = read_axis(grid, "x");
    c.y = read_axis(grid, "y");
    const auto valid_axis = [&](const axis &a)
    { return c.family == map_family::quadratic ? (a.name == "M1" || a.name == "M2") : (a.name == "A" || a.name == "C"); };
    if (!valid_axis(c.x))
      throw std::runtime_error("grid.x.name is not a parameter of map.family");
    if (!valid_axis(c.y))
      throw std::runtime_error("grid.y.name is not a parameter of map.family");
    if (c.x.name == c.y.name)
      throw std::runtime_error("grid.y.name must differ from grid.x.name");
    // The escape bound uses the largest parameter magnitudes over the grid.
    const double abs_x = std::max(std::abs(c.x.min), std::abs(c.x.max));
    const double abs_y = std::max(std::abs(c.y.min), std::abs(c.y.max));
    if (c.family == map_family::quadratic && (abs_x > 1. || abs_y > 1.))
      throw std::runtime_error("quadratic grid requires abs(M1) <= 1 and abs(M2) <= 1");
    if (c.family == map_family::cubic && abs_x + abs_y + abs_B > 4.)
      throw std::runtime_error("cubic grid requires max abs(A) + max abs(C) + abs(B) <= 4");
    c.attempts = value<std::int64_t>(grid, "attempts", "grid");
    if (c.attempts < 1)
      throw std::runtime_error("grid.attempts must be >= 1");
    c.delta = value<double>(grid, "delta", "grid");
    if (!(c.delta > 0. && c.delta <= 1.))
      throw std::runtime_error("grid.delta must be in (0, 1]");

    auto &a = c.analysis;
    a.n_transient = value<std::int64_t>(analysis_table, "n_transient", "analysis");
    a.n_relax = value<std::int64_t>(analysis_table, "n_relax", "analysis");
    a.n_steps = value<std::int64_t>(analysis_table, "n_steps", "analysis");
    a.segment = value<std::int64_t>(analysis_table, "segment", "analysis");
    a.angles = value<bool>(analysis_table, "angles", "analysis");
    const auto bins = value<std::int64_t>(analysis_table, "histogram_bins", "analysis");
    if (bins < 0 || static_cast<std::uint64_t>(bins) > std::numeric_limits<std::size_t>::max())
      throw std::runtime_error("analysis.histogram_bins must fit a nonnegative size_t");
    a.histogram_bins = static_cast<std::size_t>(bins);
    a.window_length = value<std::int64_t>(analysis_table, "window_length", "analysis");
    if (const auto *node = analysis_table.get("area_windows"))
    {
      const auto *windows = node->as_array();
      if (!windows || windows->empty() || !windows->is_homogeneous(toml::node_type::integer))
        throw std::runtime_error("analysis.area_windows must be a nonempty array of integers");
      a.area_windows.reserve(windows->size());
      for (const auto &entry : *windows)
        a.area_windows.push_back(*entry.value<std::int64_t>());
    }
    else
      a.area_windows = {250, 500, 1000, 2000};
    if (analysis_table.contains("sv_gap_product_steps"))
      a.sv_gap_product_steps = value<std::int64_t>(analysis_table, "sv_gap_product_steps", "analysis");
    if (const auto message = validate(a); !message.empty())
      throw std::runtime_error(message);

    c.labels.le_zero = value<double>(labels, "le_zero", "labels");
    if (!(c.labels.le_zero > 0.))
      throw std::runtime_error("labels.le_zero must be > 0");
    c.labels.beta_min = value<double>(labels, "beta_min", "labels");
    if (!(c.labels.beta_min > 0.))
      throw std::runtime_error("labels.beta_min must be > 0");
    c.labels.confirm_steps = value<std::int64_t>(labels, "confirm_steps", "labels");
    if (c.labels.confirm_steps != 0 && c.labels.confirm_steps < a.n_steps)
      throw std::runtime_error("labels.confirm_steps must be 0 or >= analysis.n_steps");
    auto &l = c.labels;
    if (labels.contains("area_rate_window"))
      l.area_rate_window = value<std::int64_t>(labels, "area_rate_window", "labels");
    if (std::ranges::find(a.area_windows, l.area_rate_window) == a.area_windows.end())
      throw std::runtime_error("labels.area_rate_window must match an entry in analysis.area_windows");
    if (labels.contains("area_long_window"))
      l.area_long_window = value<std::int64_t>(labels, "area_long_window", "labels");
    if (std::ranges::find(a.area_windows, l.area_long_window) == a.area_windows.end())
      throw std::runtime_error("labels.area_long_window must match an entry in analysis.area_windows");
    if (labels.contains("area_rate_min"))
      l.area_rate_min = value<double>(labels, "area_rate_min", "labels");
    if (!std::isfinite(l.area_rate_min) || l.area_rate_min < 0.)
      throw std::runtime_error("labels.area_rate_min must be finite and nonnegative");
    if (labels.contains("area_keep_ratio"))
      l.area_keep_ratio = value<double>(labels, "area_keep_ratio", "labels");
    if (!(0. < l.area_keep_ratio && l.area_keep_ratio <= 1.))
      throw std::runtime_error("labels.area_keep_ratio must be in (0, 1]");
    if (labels.contains("beta2_fall_ratio"))
      c.labels.beta2_fall_ratio = value<double>(labels, "beta2_fall_ratio", "labels");
    if (!(0. < c.labels.beta2_fall_ratio && c.labels.beta2_fall_ratio <= 1.))
      throw std::runtime_error("labels.beta2_fall_ratio must be in (0, 1]");
    c.directory = value<std::string>(output, "directory", "output");
    if (c.directory.empty())
      throw std::runtime_error("output.directory must not be empty");
    c.chunk_pixels = value<std::int64_t>(output, "chunk_pixels", "output");
    if (c.chunk_pixels < 1)
      throw std::runtime_error("output.chunk_pixels must be >= 1");
    constexpr auto int32_max = std::numeric_limits<std::int32_t>::max();
    constexpr auto int64_max = std::numeric_limits<std::int64_t>::max();
    if (c.x.n - 1 > int32_max || c.y.n - 1 > int32_max || c.attempts - 1 > int32_max ||
        c.analysis.histogram_bins > static_cast<std::size_t>(int32_max) || c.analysis.window_length > int32_max ||
        c.x.n > int64_max / c.y.n || c.x.n * c.y.n > int64_max / c.attempts)
      throw std::runtime_error("grid or output dimensions exceed supported integer sizes");
    c.text = std::string(text);
    return c;
  }

  inline config load_config(const std::filesystem::path &path)
  {
    std::ifstream input(path, std::ios::binary);
    if (!input)
      throw std::runtime_error("Cannot open configuration: " + path.string());
    const std::string text{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    if (input.bad())
      throw std::runtime_error("Cannot read configuration: " + path.string());
    return parse_config(text);
  }

  inline double axis_value(const axis &a, std::int64_t i)
  {
    return std::lerp(a.min, a.max, static_cast<double>(i) / static_cast<double>(a.n - 1));
  }
} // namespace henon_data
