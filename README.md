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
| 0 escaped | abs(z) >= 10, or z is NaN. |
| 1 regular | LE1 < `le_zero`. |
| 4 hyperbolic | LE2 < -`le_zero` and beta1 > `beta_min`, or LE2 > `le_zero` and beta2 > `beta_min`. |
| 3 pseudohyperbolic | LE1 + LE2 > 0 and beta2 > `beta_min`. |
| 2 chaotic | The orbit passes none of the earlier rules. |

The generator confirms only pilot labels 3 and 4 when `confirm_steps` exceeds
`n_steps`. The confirmation starts from the same initial state.

Use regime 3 with both `area_drift` and `beta2_unresolved` false to select PH rows.
`area_drift` checks for record gap growth.
`beta2_unresolved` checks for a decrease in the sine of the minimum beta2.
An optional singular-value gap gives a separate check of domination.
See [Pseudohyperbolicity checks](docs/ph-checks.md).

## Configuration

A TOML config has five tables. The parser requires the keys marked **required**.

| Table | Key | Default | Meaning and units |
|---|---|---|---|
| `map` | `family` | Required | Choose `"quadratic"` or `"cubic"`. |
| `map` | `B` | Required | B must be finite and satisfy abs(B) >= 1e-6. |
| `grid` | `x`, `y` | Required | Each axis has `name`, `min`, `max`, and `n`. Use M1 and M2 for quadratic, or A and C for cubic. |
| `grid` | `attempts` | Required | This count sets the number of starts per pixel. |
| `grid` | `delta` | Required | This value sets the start box half-width in state units. |
| `analysis` | `n_transient` | Required | This count sets the number of steps before vector relaxation. |
| `analysis` | `n_relax` | Required | Use at least 10,000 steps for vector relaxation and overlap. |
| `analysis` | `n_steps` | Required | The pilot measures this many steps. |
| `analysis` | `segment` | Required | This count limits the measured steps per backward segment. |
| `analysis` | `angles` | Required | Set this boolean to true to enable the angle pass. |
| `analysis` | `histogram_bins` | Required | Each angle histogram has this many bins. Zero disables histograms. |
| `analysis` | `window_length` | Required | The run saves this many z values. Zero disables the windows table. |
| `analysis` | `sv_gap_product_steps` | `0` | Each Jacobian product spans this many steps. Zero disables the check. |
| `labels` | `le_zero` | Required | The exponent threshold is positive and uses natural log units per step. |
| `labels` | `beta_min` | Required | The angle threshold is positive and uses radians. |
| `labels` | `confirm_steps` | Required | The confirmation measures this many steps. Zero disables confirmation. |
| `labels` | `area_margins` | `[0.0, 0.125, 0.25]` | These values specify fractions of the pilot area growth rate. |
| `labels` | `area_margin_decide` | `0.25` | This fraction selects the gaps for `area_drift`. |
| `labels` | `area_drift_min` | `3` | This threshold sets the minimum gap growth in steps for `area_drift`. |
| `labels` | `beta2_fall_ratio` | `0.8` | This ratio of angle sines sets the threshold for `beta2_unresolved`. |
| `output` | `directory` | Required | The generator writes the tables and a copy of the config here. |
| `output` | `chunk_pixels` | Required | Each output chunk holds up to this many pixels. |

Use the examples in [configs](configs) for complete input files.
Each axis includes its endpoints and needs at least two grid points.
A nonzero singular-value product length must be at least two steps and fit in the pilot prefix.
The margin fractions must be finite, nonnegative, and strictly increasing.
The deciding fraction must appear in the list. The fall ratio must be in (0, 1].

## Parquet output

Each generator chunk has a points file under `points/`. Chunks also have a file under
`windows/` if `window_length` is positive. The metadata includes the input TOML, build
information, label names, and the effective `ph_checks` settings.

### Points table

| Columns | Content |
|---|---|
| `i`, `j`, `attempt` | These columns give the zero-based grid and attempt indices. |
| Axis names | These columns give the map parameters at the grid pixel. |
| `seed`, `x0`, `y0`, `z0` | These columns give the integer seed and the start state before the transient. |
| `status`, `regime`, `n_steps` | These columns give the orbit status, label, and length of the stored analysis. Status 0 means success and 1 means escaped. |
| `le1`, `le2`, `le3` | These columns store Lyapunov exponents. |
| `min_beta1`, `min_beta2`, `min_beta2_prefix` | These columns store minimum angles in radians. |
| `beta1_below`, `beta2_below` | These columns count samples below the histogram range. |
| `beta1_hist`, `beta2_hist` | Each fixed-size array counts samples in bins from -10 to 0 in log10(sin beta). |
| `area_eps_{m}` | This column gives the absolute log-area margin for the fraction at index m. |
| `area_gap_prefix_{m}`, `area_gap_final_{m}` | These columns give the longest record gaps in steps. |
| `beta2_unresolved`, `area_drift` | These columns store flags at the label horizon. |
| `sv_gap_min_prefix`, `sv_gap_min_final` | These columns give minimum log singular-value gaps. |

Escaped rows have NaN exponents. Missing `min_beta1` and `min_beta2` are NaN.
Histogram columns exist only when configured. Missing histograms have zero counts.
A missing prefix angle, area entry, flag, or singular-value gap is null.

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
Use a clean build with the matching config to resume a generated run.

```text
build/henon_point <run_dir> <i> <j> <attempt> <n_steps> <window_length> <histogram_bins> <out_dir>
```

The point tool reads the stored config in `run_dir`. Supply zero-based indices,
the measured step count, a positive `window_length`, and the histogram bin count.
Use zero bins to disable histograms. The tool enables angles and writes
`points.parquet` and `windows.parquet` to `out_dir`.
