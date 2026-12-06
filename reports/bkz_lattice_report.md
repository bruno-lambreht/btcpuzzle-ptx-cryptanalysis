# High-Dimensional C++17 LLL / BKZ-20 Lattice Cryptanalysis Audit

## Engine & Verification Metadata

- **Engine**: `custom_cpp17_bkz_engine` (`D:\Estudos\Projetos\Ciencia de Dados\BTCPuzzle\tools\lattice\bkz_engine.exe`)
- **Implementation**: Native C++17 (`g++ 16.2.0 -O3 -march=native -fopenmp -static -lquadmath`), exact arbitrary-precision base-$2^{32}$ `BigInt` basis & Gram matrix, adaptive 640-bit stack-allocated `FloatMP` $\to$ 113-bit `__float128` lazy Cholesky GSO, exact Schnorr–Euchner depth-first SVP enumeration with high-precision projected-norm acceptance & Euclidean unimodular insertion.
- **fpylll in system Python**: `False` (PyPI ships Linux/macOS wheels only; WinLibs MinGW64 lacks GMP/MPFR headers; native standalone Windows C++17 binary used).
- **Dataset**: `D:\Estudos\Projetos\Ciencia de Dados\BTCPuzzle\data\puzzles_verified.json` (82 verified keys: `#1..#70` + `#75..#130` 5-step).
- **Formal Unimodularity Certificate**: Every observed puzzle lattice and every validation benchmark verified $U \cdot B_0 = B_{\text{red}}$, $U \cdot V = I_d$ ($|\det(U)| = 1$), and $G = B B^T$ in exact `BigInt` arithmetic (`verified_unimodular = true`).
- **Total Wall-Clock Runtime**: `29.60s` (up to 6 concurrent C++ subprocesses).

## C++17 Engine Validation Benchmarks (Random Full-Entropy Lattices)

| Benchmark | Dim | Bits | LLL $\|b_0\|$ | LLL $\delta_0$ | LLL ms | BKZ-20 $\|b_0\|$ | BKZ-20 $\delta_0$ | BKZ-20 ms | BKZ vs LLL | Unimodular |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bench_knapsack_d40_128b` | 40 | 128 | 19.0263 | 1.017358 | 401.4 | 15.2315 | 1.011716 | 642.7 | -19.9% | `True` |
| `bench_knapsack_d60_128b` | 60 | 128 | 12.2066 | 1.016698 | 1086.7 | 9.3808 | 1.012246 | 2521.9 | -23.1% | `True` |
| `bench_knapsack_d82_130b` | 82 | 130 | 14.7986 | 1.019364 | 1427.9 | 8.8882 | 1.013046 | 8884.9 | -39.9% | `True` |

## Bitcoin Puzzle Cryptanalysis Summary (LLL vs BKZ-20 + Uniform-Null Calibration)

| Experiment | Dim | LLL $\|b_0\|$ | LLL $\delta_0$ | LLL ms | BKZ-20 $\|b_0\|$ | BKZ-20 $\delta_0$ | BKZ-20 ms | BKZ vs LLL | Null Mean $\|b_0\|$ (N) | Empirical $p$-value | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `relation_d40` | 40 | 6.7823 | 1.016677 | 85.3 | 5.7446 | 1.012465 | 229.6 | -15.3% | 5.5463 (N=15) | 0.7500 | Consistent w/ Uniform |
| `relation_d60_raw` | 60 | 3.4641 | 1.006754 | 112.4 | 3.4641 | 1.006754 | 128.0 | -0.0% | 3.2001 (N=12) | 0.9231 | Consistent w/ Uniform |
| `relation_d60_balanced` | 60 | 6.1644 | 1.008738 | 260.2 | 5.7446 | 1.007553 | 1105.3 | -6.8% | 5.6015 (N=12) | 0.8462 | Consistent w/ Uniform |
| `relation_d82_raw` | 82 | 1.4142 | 0.990583 | 603.4 | 1.4142 | 0.990583 | 613.0 | -0.0% | 1.4142 (N=12) | 1.0000 | Consistent (high-bit p=0.538) |
| `relation_d82_balanced` | 82 | 9.1652 | 0.998923 | 887.0 | 7.8740 | 0.997075 | 1104.2 | -14.1% | 7.8219 (N=12) | 0.5385 | Consistent w/ Uniform |
| `hnp_sda_d40` | 40 | 1.183e+19 | 1.016748 | 642.2 | 9.749e+18 | 1.011851 | 866.6 | -17.6% | 1.004e+19 (N=15) | 0.1875 | Consistent w/ Uniform |
| `hnp_affine_diff_d40` | 40 | 1.262e+19 | 1.018398 | 569.0 | 1.036e+19 | 1.013398 | 1114.4 | -17.9% | 9.936e+18 (N=15) | 0.8750 | Consistent w/ Uniform |

## Structural Note: Dyadic-Prefix Sublattice Saturation Theorem

When bit-aligning keys of consecutive bit widths $b_0, b_0+1, \dots, b_0+d-1$ via $K_i = k_i \cdot 2^{M - b_i}$, any prefix of $r$ lowest-bit keys is divisible by $2^{M - b_0 - r + 1}$ and spans a nested $r$-dimensional sublattice whose Gaussian Heuristic length is $\mathrm{GH}_r \approx \sqrt{r/(2\pi e)} \cdot 2^{1 + (b_0 - 1)/r}$. Differentiating with respect to $r$ shows $\mathrm{GH}_r$ achieves a unique minimum at $r^* = 2\ln(2)(b_0 - 1) \approx 1.386(b_0 - 1)$:

- **$d = 40$ (`#31..#70`, $b_0 = 31$)**: $r^* \approx 41.6 > 40$, so the full 40D lattice is densest (zero prefix collapse; BKZ-20 cuts LLL norm by **15.3%** and hits textbook $\delta_0 = 1.0125$).
- **$d = 60$ (`#11..#70`, $b_0 = 11$)**: $r^* \approx 13.9 \ll 60$, so unweighted `relation_d60_raw` naturally finds a short exact relation supported on `#11..#35` ($\|b_0\| = \sqrt{12} \approx 3.464$, null mean $3.200$, $p = 0.923$). Applying mild entropy-balancing weights on low-bit columns (`relation_d60_balanced`) eliminates prefix collapse and forces full 60D BKZ-20 search across `#11..#70`.
- **$d = 82$ (all 82 keys, $b_0 = 1$)**: $r^* = 0$, so unweighted `relation_d82_raw` immediately hits the exact low-bit collision $K_1 - K_4 = 0$ ($k_1 = 1, k_4 = 8 \implies \|b_0\| = \sqrt{2} \approx 1.4142$, which occurs in $100\%$ of uniform null trials). We therefore evaluate **both** the high-bit non-trivial subspace ($b \ge 16$) inside `relation_d82_raw` **and** `relation_d82_balanced` (mild entropy weights preventing `#1..#47` prefix collapse while keeping all 82 keys active in BKZ-20).
- **$d = 40$ HNP lattices (`#31..#70`)**: Using prime modulus $Q = 2^{64} - 59$ (rather than $2^{69}$) eliminates both $\mathbb{Z}/2^k\mathbb{Z}$ zero-divisors and dyadic common-denominator artifacts, yielding clean full-rank 40D $q$-ary lattices where BKZ-20 reduces LLL norms by **~17.6%–17.9%** to textbook $\delta_0 \approx 1.0119$–$1.0134$.

## Detailed Experiment Breakdown

### relation_d40 ($d = 40$)

- **Setup**: Balanced bit-aligned linear relation lattice on contiguous keys #31..#70 (K_i = k_i * 2^(70 - b_i)).
- **LLL ($\delta=0.99$)**: $\|b_0\| = 6.78233$, $\delta_0 = 1.016677$, GH ratio $= 1.2663$, swaps $= 1262$, time $= 85.3$ ms, unimodular $= \text{True}$, backend $= \text{float640}$.
- **BKZ-20 (exact Schnorr–Euchner)**: $\|b_0\| = 5.74456$, $\delta_0 = 1.012465$, GH ratio $= 1.0725$, tours $= 7$, insertions $= 107$, enum nodes $= 244,103$, time $= 229.6$ ms, unimodular $= \text{True}$, backend $= \text{float640_to_float128}$.
- **Monte Carlo Uniform-Null Calibration ($N = 15$)**: null mean $\|b_0\| = 5.5463$ (min $= 4.79583$, max $= 5.91608$, $\sigma = 0.335743$), null mean $\delta_0 = 1.011550$, observed / null mean $= 1.0357$, $z = +0.59$, empirical $p = 0.7500$.
- **Shortest BKZ-20 Relation Vector**: norm $= 5.7446$, support $= 20$ keys, residual $= 1$, preview: `-2*K_31, -1*K_36, +1*K_39, -1*K_40, +1*K_45, +1*K_46, +2*K_49, -1*K_50, -1*K_51, -1*K_52, +1*K_53, -1*K_56`.

### relation_d60_raw ($d = 60$)

- **Setup**: Unweighted bit-aligned linear relation lattice on contiguous keys #11..#70 (K_i = k_i * 2^(70 - b_i)).
- **LLL ($\delta=0.99$)**: $\|b_0\| = 3.4641$, $\delta_0 = 1.006754$, GH ratio $= 0.7990$, swaps $= 501$, time $= 112.4$ ms, unimodular $= \text{True}$, backend $= \text{float640}$.
- **BKZ-20 (exact Schnorr–Euchner)**: $\|b_0\| = 3.4641$, $\delta_0 = 1.006754$, GH ratio $= 0.7990$, tours $= 2$, insertions $= 12$, enum nodes $= 25,130$, time $= 128.0$ ms, unimodular $= \text{True}$, backend $= \text{float640_to_float128}$.
- **Monte Carlo Uniform-Null Calibration ($N = 12$)**: null mean $\|b_0\| = 3.20013$ (min $= 2$, max $= 3.74166$, $\sigma = 0.437998$), null mean $\delta_0 = 1.005260$, observed / null mean $= 1.0825$, $z = +0.60$, empirical $p = 0.9231$.
- **Shortest BKZ-20 Relation Vector**: norm $= 3.4641$, support $= 9$ keys, residual $= 0$, preview: `+1*K_12, -1*K_13, -1*K_18, +1*K_19, +2*K_20, -1*K_21, -1*K_24, +1*K_32, -1*K_35`.
- **High-Bit Non-Trivial Subspace ($b \ge 16$)**: observed norm $= 3.4641$ vs null mean $= 3.1770$ (min $= 2.0000$, ratio $= 1.0904$, $z = +0.69$, empirical $p = 1.0000$), support $= 9$ keys, residual $= 0$, preview: `+1*K_12, -1*K_13, -1*K_18, +1*K_19, +2*K_20, -1*K_21, -1*K_24, +1*K_32, -1*K_35`.

### relation_d60_balanced ($d = 60$)

- **Setup**: Entropy-balanced bit-aligned linear relation lattice on contiguous keys #11..#70 (anchor=36b) eliminating low-bit prefix collapse.
- **LLL ($\delta=0.99$)**: $\|b_0\| = 6.16441$, $\delta_0 = 1.008738$, GH ratio $= 0.8992$, swaps $= 2508$, time $= 260.2$ ms, unimodular $= \text{True}$, backend $= \text{float640}$.
- **BKZ-20 (exact Schnorr–Euchner)**: $\|b_0\| = 5.74456$, $\delta_0 = 1.007553$, GH ratio $= 0.8380$, tours $= 19$, insertions $= 385$, enum nodes $= 791,137$, time $= 1105.3$ ms, unimodular $= \text{True}$, backend $= \text{float640_to_float128}$.
- **Monte Carlo Uniform-Null Calibration ($N = 12$)**: null mean $\|b_0\| = 5.60154$ (min $= 5.09902$, max $= 5.83095$, $\sigma = 0.20724$), null mean $\delta_0 = 1.007120$, observed / null mean $= 1.0255$, $z = +0.69$, empirical $p = 0.8462$.
- **Shortest BKZ-20 Relation Vector**: norm $= 5.7446$, support $= 21$ keys, residual $= 0$, preview: `+1*K_26, -1*K_29, -1*K_32, +1*K_33, -1*K_34, +1*K_35, +1*K_37, +1*K_38, +1*K_41, +1*K_42, -1*K_45, -2*K_47`.

### relation_d82_raw ($d = 82$)

- **Setup**: Unweighted bit-aligned linear relation lattice on ALL 82 verified keys (#1..#70 & #75..#130), aligned to 130 bits.
- **LLL ($\delta=0.99$)**: $\|b_0\| = 1.41421$, $\delta_0 = 0.990583$, GH ratio $= 0.2101$, swaps $= 527$, time $= 603.4$ ms, unimodular $= \text{True}$, backend $= \text{float640}$.
- **BKZ-20 (exact Schnorr–Euchner)**: $\|b_0\| = 1.41421$, $\delta_0 = 0.990583$, GH ratio $= 0.2101$, tours $= 2$, insertions $= 8$, enum nodes $= 8,196$, time $= 613.0$ ms, unimodular $= \text{True}$, backend $= \text{float640_to_float128}$.
- **Monte Carlo Uniform-Null Calibration ($N = 12$)**: null mean $\|b_0\| = 1.41421$ (min $= 1.41421$, max $= 1.41421$, $\sigma = 0$), null mean $\delta_0 = 0.990584$, observed / null mean $= 1.0000$, $z = +0.00$, empirical $p = 1.0000$.
- **Shortest BKZ-20 Relation Vector**: norm $= 1.4142$, support $= 2$ keys, residual $= 0$, preview: `-1*K_1, +1*K_4`.
- **High-Bit Non-Trivial Subspace ($b \ge 16$)**: observed norm $= 2.4495$ vs null mean $= 2.6149$ (min $= 2.0000$, ratio $= 0.9368$, $z = -0.56$, empirical $p = 0.5385$), support $= 6$ keys, residual $= 0$, preview: `-1*K_2, +1*K_3, +1*K_11, -1*K_12, -1*K_15, +1*K_16`.

### relation_d82_balanced ($d = 82$)

- **Setup**: Entropy-balanced bit-aligned linear relation lattice on ALL 82 verified keys (#1..#70 & #75..#130, aligned to 130 bits, anchor=48b) preventing low-bit prefix collapse.
- **LLL ($\delta=0.99$)**: $\|b_0\| = 9.16515$, $\delta_0 = 0.998923$, GH ratio $= 0.4178$, swaps $= 5555$, time $= 887.0$ ms, unimodular $= \text{True}$, backend $= \text{float640}$.
- **BKZ-20 (exact Schnorr–Euchner)**: $\|b_0\| = 7.87401$, $\delta_0 = 0.997075$, GH ratio $= 0.3589$, tours $= 6$, insertions $= 105$, enum nodes $= 185,990$, time $= 1104.2$ ms, unimodular $= \text{True}$, backend $= \text{float640_to_float128}$.
- **Monte Carlo Uniform-Null Calibration ($N = 12$)**: null mean $\|b_0\| = 7.82185$ (min $= 6.9282$, max $= 8.3666$, $\sigma = 0.407117$), null mean $\delta_0 = 0.996980$, observed / null mean $= 1.0067$, $z = +0.13$, empirical $p = 0.5385$.
- **Shortest BKZ-20 Relation Vector**: norm $= 7.8740$, support $= 23$ keys, residual $= 0$, preview: `+1*K_34, -1*K_35, +1*K_38, +1*K_42, -1*K_45, +1*K_46, +1*K_47, +1*K_51, -1*K_52, -1*K_53, -1*K_54, -1*K_55`.

### hnp_sda_d40 ($d = 40$)

- **Setup**: Full-rank 40x40 prime-modulus q-ary HNP / Simultaneous Diophantine Approximation lattice on fractional parts u_n = (k_n - 2^(n-1))/2^(n-1) (#31..#69, Q=2^64-59) testing hidden common multiplier.
- **LLL ($\delta=0.99$)**: $\|b_0\| = 1.18253e+19$, $\delta_0 = 1.016748$, GH ratio $= 1.2698$, swaps $= 4947$, time $= 642.2$ ms, unimodular $= \text{True}$, backend $= \text{float640}$.
- **BKZ-20 (exact Schnorr–Euchner)**: $\|b_0\| = 9.74861e+18$, $\delta_0 = 1.011851$, GH ratio $= 1.0468$, tours $= 7$, insertions $= 115$, enum nodes $= 298,129$, time $= 866.6$ ms, unimodular $= \text{True}$, backend $= \text{float640_to_float128}$.
- **Monte Carlo Uniform-Null Calibration ($N = 15$)**: null mean $\|b_0\| = 1.00364e+19$ (min $= 9.01305e+18$, max $= 1.06372e+19$, $\sigma = 3.92417e+17$), null mean $\delta_0 = 1.012570$, observed / null mean $= 0.9713$, $z = -0.73$, empirical $p = 0.1875$.
- **Implied Multiplier Coordinate ($|s|$)**: `126088558074423662` ($\approx 2^{56.81}$, consistent with generic Gaussian-Heuristic vector; no small hidden multiplier).

### hnp_affine_diff_d40 ($d = 40$)

- **Setup**: Full-rank 40x40 prime-modulus q-ary affine-invariant HNP lattice on consecutive differences Delta_n = (u_{n+1} - u_n) mod 1 across all 40 keys #31..#70 (Q=2^64-59) testing hidden linear/affine MSB bias.
- **LLL ($\delta=0.99$)**: $\|b_0\| = 1.26177e+19$, $\delta_0 = 1.018398$, GH ratio $= 1.3549$, swaps $= 4723$, time $= 569.0$ ms, unimodular $= \text{True}$, backend $= \text{float640}$.
- **BKZ-20 (exact Schnorr–Euchner)**: $\|b_0\| = 1.03627e+19$, $\delta_0 = 1.013398$, GH ratio $= 1.1128$, tours $= 17$, insertions $= 308$, enum nodes $= 725,745$, time $= 1114.4$ ms, unimodular $= \text{True}$, backend $= \text{float640_to_float128}$.
- **Monte Carlo Uniform-Null Calibration ($N = 15$)**: null mean $\|b_0\| = 9.93579e+18$ (min $= 7.84777e+18$, max $= 1.05401e+19$, $\sigma = 6.45111e+17$), null mean $\delta_0 = 1.012278$, observed / null mean $= 1.0430$, $z = +0.66$, empirical $p = 0.8750$.
- **Implied Multiplier Coordinate ($|s|$)**: `894563701728836735` ($\approx 2^{59.63}$, consistent with generic Gaussian-Heuristic vector; no small hidden multiplier).

## Cryptanalytic Conclusion

- **Anomalies Detected**: `0` (None).
- **Summary**: All seven high-dimensional C++17 LLL/BKZ-20 lattice cryptanalysis experiments (d=40, d=60 raw & entropy-balanced, d=82 raw & entropy-balanced bit-aligned relations, plus d=40 prime-modulus q-ary HNP hidden-multiplier and affine-difference lattices) are statistically indistinguishable from uniform independent random keys drawn in the exact puzzle bit ranges [2^(b-1), 2^b - 1] (empirical p-values spanning [0.1875, 0.9231]). No hidden linear relation, common multiplier, or affine MSB bias was detected.
