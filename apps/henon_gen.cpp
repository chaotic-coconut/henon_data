#include "generator.hpp"

#include <omp.h>

#include <exception>
#include <iostream>
#include <print>

int main(int argc, char **argv)
{
  if (argc != 2)
  {
    std::println(std::cerr, "Usage: henon_gen <config.toml>");
    return 2;
  }
  try
  {
    const auto cfg = henon_data::load_config(argv[1]);
    const henon_data::build_info build{HENON_GIT_HASH, HENON_COMPILER, HENON_BUILD_TYPE};
    const auto pixels = cfg.x.n * cfg.y.n;
    std::println(std::cerr, "git {} config {} tasks {} chunks {} threads {}", build.git_hash, argv[1], pixels * cfg.attempts,
                 henon_data::chunk_count(cfg), omp_get_max_threads());
    const auto summary = henon_data::run(cfg, build, std::cerr);
    std::println(std::cerr,
                 "summary chunks_total={} computed={} skipped={} escaped={} regular={} chaotic={} pseudohyperbolic={} hyperbolic={}",
                 summary.chunks_total, summary.chunks_computed, summary.chunks_skipped, summary.regime_counts[0], summary.regime_counts[1],
                 summary.regime_counts[2], summary.regime_counts[3], summary.regime_counts[4]);
    return 0;
  }
  catch (const std::exception &error)
  {
    std::println(std::cerr, "{}", error.what());
    return 1;
  }
}
