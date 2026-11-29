# Pseudohyperbolicity checks

For abs(B) < 1, pseudohyperbolicity requires domination of the splitting into E^ss and E^cu.
It also requires uniform area expansion in E^cu. The minimum beta2 checks transversality
of E^ss and E^cu. Domination implies transversality. Two perpendicular directions can
have equal rates, so transversality alone does not imply domination.
The generator combines the angle with LE2 - LE3 > `le_zero`, as in the twins paper
(Chaos 2022). The optional singular-value gap tests rate separation directly.

A positive average LE1 + LE2 can coexist with area-contracting periodic orbits.
The area windows screen for sustained area expansion. The angle prefix checks if
the minimum still falls. These checks use finite orbit samples.

## Time convention

The measured steps k = 1 through n follow `n_transient` and `n_relax`.
The state before step k is x_(k-1). Step k uses J(x_(k-1)).
The prefix has P = floor(n / 10) steps. Steps in the backward overlap do not contribute
to it.

## 1. Area increment

Let n_cu be the unit normal to E^cu before a measured step. The cofactor map gives
the area stretch from the norm of the transformed normal.

```text
a_k = ln abs(B) + ln ||J(x_(k-1))^(-T) n_cu||
A(0) = 0
A(k) = A(k-1) + a_k
```

The forward sweep also uses the normalization factor of n_cu to compute LE3.

## 2. Area windows and drawdown

For each length L in `analysis.area_windows`, the gain of the window ending at
step k is G_L(k) = A(k) - A(k - L). Use every k from L to N, so the windows overlap.
The analysis stores the minimum G_L(k) / L and the count of gains <= 0 at
N = P and N = n. Drawdown is the largest drop below the running maximum of A(k)
through N, including A(0) = 0. Drawdown does not affect the label.

On a compact invariant set with a continuous E^cu, the minimum L-step area rate
over the whole set tends to the smallest mean area rate over invariant measures.
Uniform area expansion holds exactly when that mean is positive.
See [Jenkinson, Ergodic optimization in dynamical systems](https://doi.org/10.1017/etds.2017.142),
applied to the negative log-area increment. The sampled minima only screen the
measured orbit. A finite orbit can miss a strongly unstable contracting saddle.

## 3. Angle prefix

`min_beta2_prefix` is the minimum beta2 at x_0 through x_(P-1).
`min_beta2` uses x_0 through x_(n-1). `clear_unresolved_angles` clears both if LE2 - LE3 <= `le_zero`.

## 4. Label checks

The label horizon H is the larger of the configured `n_steps` and `confirm_steps`.
Only a run that decides the label at H and passes the PH rule sets the checks.
Regime 3 requires a clear area screen and `beta2_unresolved = false`. A failed or
missing check gives regime 2.

- `beta2_unresolved` is true if sin(min_beta2) < `beta2_fall_ratio` * sin(min_beta2_prefix).
  The default ratio is 0.8. If either angle is missing, the flag is null.
- `area_screen` is `long_contraction` (2) if any completed `area_long_window`
  has nonpositive gain at n. Otherwise it is `clear` (0) if the final minimum
  rate at `area_rate_window` is at least `area_rate_min` and the final minimum
  at `area_long_window` is at least `area_keep_ratio` times its prefix minimum.
  It is `unresolved` (1) otherwise.

A point request gets the checks only at H and only if the generator would run H
for that pixel with its stored angle setting. At the confirmation horizon,
`henon_point` replays the pilot to test eligibility. Other requests report the
rule result with null checks. The point tool enables angles for diagnostics.

## 5. Singular-value gap

Set L to `analysis.sv_gap_product_steps`. The default 0 disables the check.
A positive L must be at least two steps and must fit in the prefix.

Start a product at the first measured step and after every L measured steps.
Start P_mat and Q_mat at the identity. At each step, apply the sparse matrices on the left.

```text
J       = [[0, 1, 0], [0, 0, 1], [B, c, d]]
J^(-T)  = [[-c/B, 1, 0], [-d/B, 0, 1], [1/B, 0, 0]]
P_mat   = J P_mat
Q_mat   = J^(-T) Q_mat
```

The row structure needs at most nine multiply-adds per product step.
The products use the same order, so Q_mat = P_mat^(-T).

Rescale each product when its largest absolute entry leaves [2^(-16), 2^16].
Use `std::ilogb` and `std::scalbn` to keep a separate power-of-two exponent.
A power of two changes only the exponent while the result remains representable.
Division by the largest entry would round every rescale.
Q_mat grows roughly as exp(-LE3 * L). If LE3 is near -0.7, squaring Q_mat for the norm
can overflow near L = 500.

The largest singular value of M is ||M|| = sqrt(lambda_max(M M^T)).
Here lambda_max is the largest eigenvalue of the row Gram matrix M M^T.
The analysis uses cyclic Jacobi rotations for lambda_max, including when eigenvalues repeat.
Add the saved exponent times ln 2 to get the log norm of the unscaled product.

```text
ln s1 = ln ||P_mat||
ln s3 = -ln ||Q_mat||
ln s2 = L ln abs(B) - ln s1 - ln s3
delta = ln s2 - ln s3
```

The ratio s1 / s3 can exceed the reciprocal of machine precision near L = 100.
The inverse transpose supplies s3 even when direct SVD of P_mat loses it.
For small log singular values, the gap has absolute rounding error near 1e-15.
Since s2 >= s3, the analysis clamps negative delta to zero.

For a dominated splitting, delta >= eta L - ln C, with eta > 0 and C >= 1
(Bochi and Gourmelon, Math. Z. 263, 2009).
So delta grows at least linearly with L.
A minimum near zero shows a product with no separation of s2 and s3.

`sv_gap_min_prefix` is the minimum delta over complete products that end by P.
`sv_gap_min_final` is the minimum over complete products that end by n.

## 6. Singular-value windows in henon_point

For each area window length L, start a Jacobian product after 0, d, 2d, ...
measured steps, with d = max(1, floor(L / 8)). A product enters the checkpoint
minima only after all L factors have arrived. The tool records the minimum
best-plane rate ln(s1 s2) / L and the minimum clamped gap rate
max(0, ln s2 - ln s3) / L. It also records the minimum E^cu rate G_L / L over
those same windows in `checkpoint_sv_ecu_rate_min_{L}`, a list of doubles.
All three minima are NaN before the first window finishes.

The E^cu minima over all starts and over the singular-value starts differ
because of sampling. Use the E^cu minimum over the singular-value starts to
compare with the best-plane minimum. On each matched window, ln(s1 s2) is the
largest log-area gain over all planes, so it bounds G_L for E^cu.
The generator computes only the configured aligned gap products.

`henon_point` checks the stored `ph_checks` metadata against the run's
`config.toml`. If the strings differ or the metadata is missing, it exits
with status 1 and an `incompatible run:` error. Regenerate the run or use the
`henon_point` build that made it. A different Git hash alone gives a warning.
