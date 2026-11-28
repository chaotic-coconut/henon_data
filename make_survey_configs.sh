#!/usr/bin/env bash
# Write the survey configs: 301 x 301 grids for B = 0.1 ... 0.9, quadratic and cubic families.
# Run from the repo root. Set CONFIRM=1000000 for a quick pass. The default 1e7 matches the flag calibration.
set -euo pipefail

confirm=${CONFIRM:-10000000}
outdir=configs/survey
mkdir -p "$outdir"

for b in 1 2 3 4 5 6 7 8 9; do
  for family in quadratic cubic; do
    if [[ $family == quadratic ]]; then
      # The config bound allows abs(M1), abs(M2) <= 1.
      name=quad_b0$b
      x='{ name = "M1", min = -1.0, max = 1.0, n = 301 }'
      y='{ name = "M2", min = -1.0, max = 1.0, n = 301 }'
    else
      # The config bound allows abs(A) + abs(C) + abs(B) <= 4. 1.5 + 1.5 + 0.9 = 3.9.
      name=cubic_b0$b
      x='{ name = "A", min = -1.5, max = 1.5, n = 301 }'
      y='{ name = "C", min = -1.5, max = 1.5, n = 301 }'
    fi
    cat > "$outdir/$name.toml" <<EOF
[map]
family = "$family"
B = 0.$b
[grid]
x = $x
y = $y
attempts = 1
delta = 0.01
[analysis]
n_transient = 100000
n_relax = 10000
n_steps = 100000
segment = 1000000
angles = true
histogram_bins = 0
window_length = 0
sv_gap_product_steps = 30
[labels]
le_zero = 1e-3
beta_min = 1e-4
confirm_steps = $confirm
[output]
directory = "data/survey/$name"
chunk_pixels = 10000
EOF
  done
done
echo "wrote $(ls "$outdir"/*.toml | wc -l) configs to $outdir (confirm_steps = $confirm)"
