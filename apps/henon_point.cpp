#include "point.hpp"

#include <charconv>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iostream>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace
{
  template <class T>
  T integer(std::string_view text, std::string_view name)
  {
    T value{};
    const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (error != std::errc{} || end != text.data() + text.size())
      throw std::runtime_error(std::string(name) + " must be an integer in range");
    return value;
  }
} // namespace

int main(int argc, char **argv)
{
  if (argc != 9)
  {
    std::println(std::cerr, "Usage: henon_point <run_dir> <i> <j> <attempt> <n_steps> <window_length> <histogram_bins> <out_dir>");
    return 2;
  }
  try
  {
    const std::filesystem::path run_dir(argv[1]);
    const auto i = integer<std::int64_t>(argv[2], "i");
    const auto j = integer<std::int64_t>(argv[3], "j");
    const auto attempt = integer<std::int64_t>(argv[4], "attempt");
    const auto n_steps = integer<std::int64_t>(argv[5], "n_steps");
    const auto window_length = integer<std::int64_t>(argv[6], "window_length");
    const auto histogram_bins = integer<std::size_t>(argv[7], "histogram_bins");
    const std::filesystem::path out_dir(argv[8]);
    const henon_data::build_info build{HENON_GIT_HASH, HENON_COMPILER, HENON_BUILD_TYPE};
    henon_data::write_point(run_dir, i, j, attempt, n_steps, window_length, histogram_bins, out_dir, build, std::cerr);
    return 0;
  }
  catch (const std::exception &error)
  {
    std::println(std::cerr, "{}", error.what());
    return 1;
  }
}
