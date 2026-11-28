#!/usr/bin/env bash
# Run all survey configs with one binary. Run from the repo root. Stops at the first failure.
# Usage: bash run_survey.sh ~/runs/henon_gen-<hash>
set -euo pipefail

bin=$1
for cfg in configs/survey/*.toml; do
  echo "== $cfg $(date +%T)"
  "$bin" "$cfg"
done
echo "== done $(date +%T)"
