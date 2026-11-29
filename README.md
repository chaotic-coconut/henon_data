# henon_data

`henon_data` generates orbit data on parameter grids for two three-dimensional Hénon
maps. It labels each orbit and writes Parquet tables. The C++ library is header-only.

## Maps

Both maps have x' = y and y' = z.

- The quadratic family uses z' = M1 + B x + M2 y - z^2.
- The cubic twins family uses z' = B x + C y + A z - 1.5 y^2 z + 2 z^3.

In both maps, det J = B. For the cubic map, see S. Gonchenko, E. Karatetskaia,
A. Kazakov and V. Kruglov, "Conjoined Lorenz twins - a new pseudohyperbolic
attractor in three-dimensional maps and flows", Chaos 32 (2022).

## Labels and PH checks

The generator computes LE1, LE2, and LE3 in natural log units per step.
It reports beta1 and beta2 in radians if angles are enabled and their Lyapunov
gaps are resolved. The respective gaps are LE1 - LE2 and LE2 - LE3.
Each gap must exceed `le_zero`.

| Regime | Rule in priority order |
|---|---|
| 0 escaped | abs(z) >= 10 or z is NaN |
| 1 regular | LE1 < `le_zero` |
| 3 pseudohyperbolic | LE1 + LE2 > 0, LE3 < 0, and beta2 > `beta_min`. The area screen must be clear and `beta2_unresolved` false at the label horizon. |
| 4 hyperbolic | LE2 < -`le_zero` and beta1 > `beta_min` |
| 2 chaotic | None of the earlier rules |

If the PH rule passes, a failed or missing check gives regime 2.
The hyperbolic label shows necessary conditions for index-1 hyperbolicity on the sample. It is not a proof.

The generator confirms only pilot labels 3 and 4 when `confirm_steps` exceeds
`n_steps`. The confirmation starts from the same initial state.

In generator rows, regime 3 means the PH rule and both uniformity checks passed.
Rows with regime 2 and a valid `area_screen` passed the PH rule and failed a uniformity check.
`area_screen` checks for long windows with no expansion and for low or falling minimum area rates.
`beta2_unresolved` checks for a decrease in the sine of the minimum beta2.
An optional singular-value gap gives a separate check of domination.
See [Pseudohyperbolicity checks](docs/ph-checks.md).

## Configuration

A TOML config has five tables. The parser requires the keys marked **required**.

| Table | Key | Default | Meaning and units |
|---|---|---|---|
| `map` | `family` | Required | `"quadratic"` or `"cubic"` |
| `map` | `B` | Required | Finite parameter with `1e-6 <= abs(B) < 1` for a dissipative map |
| `grid` | `x`, `y` | Required | Axes with `name`, `min`, `max`, and `n` |
| `grid` | `attempts` | Required | Starts per pixel |
| `grid` | `delta` | Required | Half-width of the start box, in state units, with `0 < delta <= 1` |
| `analysis` | `n_transient` | Required | Steps before vector relaxation |
| `analysis` | `n_relax` | Required | Steps for vector relaxation and overlap, at least 10,000 |
| `analysis` | `n_steps` | Required | Measured steps in the first run, called the pilot when confirmation is on |
| `analysis` | `segment` | Required | Maximum measured steps per backward segment |
| `analysis` | `angles` | Required | Boolean switch for the angle pass |
| `analysis` | `histogram_bins` | Required | Bins per angle histogram, or zero for none |
| `analysis` | `window_length` | Required | Saved z values, or zero for no windows table |
| `analysis` | `area_windows` | `[250, 500, 1000, 2000]` | Overlapping area window lengths in measured steps |
| `analysis` | `sv_gap_product_steps` | `0` | Steps per Jacobian product, or zero to disable |
| `labels` | `le_zero` | Required | Positive exponent threshold in natural log units per step |
| `labels` | `beta_min` | Required | Positive angle threshold in radians |
| `labels` | `confirm_steps` | Required | Measured steps in confirmation, or zero to disable |
| `labels` | `area_rate_window` | `500` | Window length for the minimum rate threshold |
| `labels` | `area_rate_min` | `1e-3` | Finite, nonnegative rate threshold |
| `labels` | `area_long_window` | `1000` | Window length for contraction and prefix comparison |
| `labels` | `area_keep_ratio` | `0.75` | Minimum fraction of the long prefix rate retained at the end |
| `labels` | `beta2_fall_ratio` | `0.8` | Threshold ratio of angle sines for `beta2_unresolved` |
| `output` | `directory` | Required | Directory for tables and the config copy |
| `output` | `chunk_pixels` | Required | Maximum pixels per output chunk |

Use the examples in [configs](configs) for complete input files.
Use M1 and M2 as the quadratic axes or A and C as the cubic axes.
Each axis includes its endpoints and needs at least two grid points.
The quadratic axes require `abs(M1) <= 1` and `abs(M2) <= 1` across the grid.
The cubic axes require `max abs(A) + max abs(C) + abs(B) <= 4`, using the endpoint magnitudes.
A nonzero singular-value product length must be at least two steps and fit in the prefix of the first run.
Area window lengths must be strictly increasing integers between 2 and the pilot prefix length.
Both label window lengths must appear in the list. Both ratio thresholds must be in (0, 1].

## Parquet output

Each generator chunk has a points file under `points/`. Chunks also have a file under
`windows/` if `window_length` is positive. The metadata includes the input TOML, build
information, label names, the effective `ph_checks` settings including defaults, and
`area_screen_names` (`0:clear,1:unresolved,2:long_contraction`).
Each chunk file also stores its zero-based `chunk_index` and its `table_kind`
(`points` or `windows`).

### Points table

| Columns | Content |
|---|---|
| `i`, `j`, `attempt` | Zero-based grid and attempt indices |
| Axis names | Map parameters at the grid pixel |
| `seed`, `x0`, `y0`, `z0` | Integer seed and start state before the transient |
| `status`, `regime`, `n_steps` | Orbit status, label, and length of the stored analysis |
| `le1`, `le2`, `le3` | Lyapunov exponents |
| `min_beta1`, `min_beta2`, `min_beta2_prefix` | Minimum angles in radians |
| `beta1_below`, `beta2_below` | Sample counts below the histogram range |
| `beta1_hist`, `beta2_hist` | Fixed-size arrays of counts in log10(sin beta) bins from -10 to 0 |
| `area_rate_min_prefix_{L}`, `area_rate_min_final_{L}` | Minimum area rate over L-step windows (double) |
| `area_nonpos_prefix_{L}`, `area_nonpos_final_{L}` | Count of L-step windows with nonpositive gain (int64) |
| `area_drawdown_prefix`, `area_drawdown_final` | Largest drop below the running maximum of log area (double) |
| `area_screen` | Area screen code (uint8), null outside a PH-rule pass at the label horizon |
| `beta2_unresolved` | Angle flag at the label horizon |
| `sv_gap_min_prefix`, `sv_gap_min_final` | Minimum log singular-value gaps |

Status 0 means success and status 1 means escape.
Escaped rows have NaN exponents. Missing `min_beta1` and `min_beta2` are NaN.
Histogram columns exist only when configured. Missing histograms have zero counts.
Area statistics describe the stored run and are null for escaped orbits.
A missing prefix angle, flag, or singular-value gap is null.

### Windows table

Successful orbits have a row with `i`, `j`, `attempt`, and `regime`.
The fields `x0`, `y0`, `z0` hold the state just before measurement.
The field `series` holds `window_length` values of z as float32.
Its first entry is the z value after the first measured step.

## Commands

Build with CMake, Ninja, ccache, and mold through `just`.
The apps use OpenMP, toml++, Arrow, and Parquet. The tests use Catch2.
The build tunes code for the build CPU by default. Set `HENON_DATA_NATIVE=OFF`
in CMake to omit this tuning.

```sh
just build
just test
just test-fast
just gen quad_test
```

`just test-fast` skips tests tagged `[slow]`. Use `just gen` with the config stem.
To resume, use a build from the same commit with no uncommitted changes.
Use the same config.

```text
build/henon_point <run_dir> <i> <j> <attempt> <n_steps> <window_length> <histogram_bins> <out_dir>
```

The point tool reads the stored config in `run_dir`. Supply zero-based indices,
the measured step count (at least 10 times the largest area window), a positive `window_length`, and the histogram bin count.
Use zero bins to disable histograms. The tool enables angles and writes
`points.parquet`, `windows.parquet`, and `diagnostics.parquet` to `out_dir`.
The stored `ph_checks` metadata must match what this build writes for the config.
If it differs or is missing, the tool exits with status 1 and an `incompatible run:`
error. Regenerate the run or use the `henon_point` build that made it. A different
Git hash alone gives a warning.
The stored row comes from the generator's last run for that pixel.
Its `n_steps` column gives the length of that run: the pilot length,
or H for a PH or hyperbolic pilot label. When generation used angles, a point
request with that `n_steps` gives the same label and checks as the stored row.
The point tool runs the uniformity checks only at H and only for a PH
or hyperbolic pilot label. Other requests report the PH rule result
with null checks. Regime 3 can also appear with null checks when the stored
config has angles off and point diagnostics enable them.

`diagnostics.parquet` has one row with `i`, `j`, `attempt`, and these measurements.

| Column | Values |
|---|---|
| `area_increment`, `stretch_u` | Log-area growth in E^cu and log stretch of the leading vector at each window step |
| `sin_beta1`, `sin_beta2` | Sines of the two angles at the start of each window step |
| `sv_gap_blocks` | Singular-value gap for each complete aligned product in the window |
| `checkpoint_steps` | Measured step counts for the checkpoints, in order |
| `checkpoint_le1`, `checkpoint_le2`, `checkpoint_le3` | Lyapunov exponents through each checkpoint |
| `checkpoint_min_beta1`, `checkpoint_min_beta2` | Minimum angles through each checkpoint, in radians |
| `checkpoint_sv_gap_min` | Minimum gap over products that end by each checkpoint, or NaN before the first product |
| `checkpoint_area_rate_min_{L}` | Minimum area rate over L-step windows through each checkpoint, or NaN before the first window |
| `checkpoint_area_nonpos_{L}` | Count of L-step windows with nonpositive gain through each checkpoint |
| `checkpoint_area_drawdown` | Drawdown through each checkpoint |
| `area_rate_argmin_{L}` | First end step of a minimum-rate window (int64), or null if no window finished |
| `checkpoint_sv_area_rate_min_{L}` | Minimum best-plane log-area rate over complete L-step products, or NaN before the first product |
| `checkpoint_sv_ecu_rate_min_{L}` | Minimum E^cu log-area rate over the same products (list of double), or NaN before the first product |
| `checkpoint_sv_gap_rate_min_{L}` | Minimum of max(0, ln s2 − ln s3) / L over complete L-step products, or NaN before the first product |

Index `i` in `area_increment`, `stretch_u`, `sin_beta1` and `sin_beta2` refers to the
step from the state after `i` measured steps to the state after `i + 1` measured steps.
Entry `k` of `sv_gap_blocks` is the product over the steps with indices `kL` to
`(k + 1)L - 1`, where `L` is `sv_gap_product_steps`.
The angle values are raw. The label drops an
angle whose Lyapunov gap is unresolved. `sv_gap_blocks` is empty when products are off.
Singular-value windows start every `max(1, L / 8)` measured steps for each
area window length `L`, using integer division.
The checkpoints include counts of 1, 2, or 5 times a power of ten from 1,000 up to the run length.
They also include the prefix and full run, with duplicate counts removed.
An escaped orbit has empty series and no checkpoints.
