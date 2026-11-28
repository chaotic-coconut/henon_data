#!/usr/bin/env bash
# Run configs one after another with one binary. Run from the repo root. Stops at the first failure.
# Usage: bash run_configs.sh ~/runs/henon_gen-<hash> configs/charts/quad_b07.toml configs/charts/cubic_b07.toml ...
# To resume after a stop, run the same command with the same binary. Finished chunks are skipped.
set -euo pipefail

bin=$1
shift
for cfg in "$@"; do
  echo "== $cfg $(date +%T)"
  "$bin" "$cfg"
done
echo "== done $(date +%T)"
