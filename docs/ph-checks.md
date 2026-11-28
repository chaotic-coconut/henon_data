# Pseudohyperbolicity checks

For abs(B) < 1, pseudohyperbolicity requires domination of the splitting into E^ss and E^cu.
It also requires uniform area expansion in E^cu. The minimum beta2 checks transversality
of E^ss and E^cu. Domination implies transversality. Two perpendicular directions can
have equal rates, so transversality alone does not imply domination.
The generator combines the angle with LE2 - LE3 > `le_zero`, as in the twins paper
(Chaos 2022). The optional singular-value gap tests rate separation directly.

A positive average LE1 + LE2 can coexist with area-contracting periodic orbits.
The area record gaps check for sustained area expansion. The angle prefix checks if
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

## 2. Record gaps

Let eps be an absolute margin, with eps >= 0. Set A_eps(k) = A(k) - eps * k.
The initial record is at step 0. A later step is a record if A_eps(k) exceeds
A_eps at every earlier step. A tie leaves the record unchanged.

G_eps(N) is the larger of the longest completed gap and the open gap from the last
record to step N. The analysis stores G_eps(P) and G_eps(n).

```text
d = 0
last_record = 0
longest = 0
for k = 1 through n:
    d = d + (a_k - eps)
    if d > 0:
        longest = max(longest, k - last_record)
        d = 0
        last_record = k
    G_eps(k) = max(longest, k - last_record)
```

The distance d starts again at each record. This confines the accumulation of rounding
error to one gap. Rounding in a full-run sum can change whether a near tie sets a record.

## 3. Margins

`labels.area_margins` gives the fractions f_m. The defaults are 0, 0.125, and 0.25.
The pilot area rate a_bar is LE1 + LE2 from the first analysis in `label_orbit()`.
The confirmation uses the same start, so a_bar measures the first part of its orbit.

For a positive pilot area rate, eps_m = f_m * a_bar. The output stores eps_m in
`area_eps_{m}`. With no confirmation, only a configured zero fraction has a gap and
margin. With a nonpositive pilot area rate, entries for positive fractions stay null.

`henon_point` can compute the positive margins at other requested lengths beyond the
pilot. With stored angles on, it replays the pilot at H when confirmation is on.
It also replays the pilot for longer requests if a positive fraction is configured.
A replay that qualifies for confirmation supplies the pilot area rate.

## 4. Angle prefix

`min_beta2_prefix` is the minimum beta2 at x_0 through x_(P-1).
`min_beta2` uses x_0 through x_(n-1). `clear_unresolved_angles` clears both if LE2 - LE3 <= `le_zero`.

## 5. Flags

The label horizon H is `confirm_steps` if it exceeds the configured `n_steps`.
Otherwise H is the configured `n_steps`. The run checks the flags when it decides
the label at H and passes the PH rule. It assigns regime 3 if both flags are false.
A true or null flag gives regime 2. The output keeps the flags in both cases.

- `beta2_unresolved` is true if sin(min_beta2) < `beta2_fall_ratio` * sin(min_beta2_prefix).
  The default ratio is 0.8. If either angle is missing, the flag is null.
- `area_drift` is true if G_eps(n) - G_eps(P) >= `area_drift_min`. Use the fraction
  `area_margin_decide`, which defaults to 0.25. A drift of one or two steps can come
  from period-two variation, so `area_drift_min` defaults to three steps.
  If the margin entry is missing, the flag is null.
  Without confirmation, only the zero margin is available, so `area_margin_decide` must be zero.

A point request gets flags only at H, and only if the generator would run H for that pixel.
Other point requests report the rule result with null flags.
With confirmation on, the pilot must qualify for confirmation with its stored angle setting.
With confirmation off, the stored config must have angles on. The point tool forces angles
on for diagnostics. Those diagnostics cannot change the stored run's eligibility.

The flag thresholds are calibrated for H = 1e7 with a prefix of 1e6. Shorter horizons demote real PH pixels.

Regime 3 in the generator output means all checks passed.
Rows with regime 2 and flags that are not both null passed the PH rule but failed a check.

## 6. Singular-value gap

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
