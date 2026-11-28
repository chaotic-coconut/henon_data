#!/usr/bin/env bash
# Write the chart configs: 1001 x 1001 grids over the PH windows, quadratic and cubic families.
# Run from the repo root. The flags are calibrated for a 1e7 confirmation, so the horizon is fixed.
set -euo pipefail

confirm=10000000
# 0 stores no series. 4096 stores one window per bounded orbit, about 4.5 GB per chart.
window=4096
n=1001
outdir=configs/charts
mkdir -p "$outdir"

# name family B x-name x-min x-max y-name y-min y-max
# Each box encloses every survey pixel that passes the PH rule, with a margin.
# quad_b07 uses the box of the earlier quad charts. cubic_b07 uses the box of Fig. 5 in the twins paper.
charts=(
  "quad_b05 quadratic 0.5 M1 -0.06 0.42 M2 0.66 1.00"
  "quad_b06 quadratic 0.6 M1 -0.09 0.36 M2 0.63 1.00"
  "quad_b07 quadratic 0.7 M1 -0.12 0.20 M2 0.68 0.98"
  "quad_b08 quadratic 0.8 M1 -0.16 -0.02 M2 0.79 0.97"
  "cubic_b06 cubic 0.6 A -1.26 -0.70 C 0.55 1.00"
  "cubic_b07 cubic 0.7 A -1.20 -0.60 C 0.60 1.10"
)

for chart in "${charts[@]}"; do
  read -r name family b xname x0 x1 yname y0 y1 <<<"$chart"
  cat >"$outdir/$name.toml" <<EOF
[map]
family = "$family"
B = $b
[grid]
x = { name = "$xname", min = $x0, max = $x1, n = $n }
y = { name = "$yname", min = $y0, max = $y1, n = $n }
attempts = 1
delta = 0.01
[analysis]
n_transient = 100000
n_relax = 10000
n_steps = 100000
segment = 1000000
angles = true
histogram_bins = 0
window_length = $window
sv_gap_product_steps = 30
[labels]
le_zero = 1e-3
beta_min = 1e-4
confirm_steps = $confirm
[output]
directory = "data/charts/$name"
chunk_pixels = 10000
EOF
done
echo "wrote ${#charts[@]} configs to $outdir (n = $n, confirm_steps = $confirm, window_length = $window)"
