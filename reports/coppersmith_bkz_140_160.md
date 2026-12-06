# Coppersmith/Howgrave-Graham BKZ-20, Cross-Pubkey Lattice & Differential BSGS Audit (#140–#160)

## Execution Metadata & Targets

- **Generated (UTC)**: `2026-12-06T21:50:16.220933+00:00`
- **C++17 BKZ Engine**: `D:\Estudos\Projetos\Ciencia de Dados\BTCPuzzle\tools\lattice\bkz_engine.exe` (`--mode bkz --beta 20 --delta 0.99 --force-mp --verify`, 640-bit `FloatMP` Cholesky GSO + exact `BigInt` unimodularity certificate)
- **Python / Math Stack**: `gmpy2 2.3.2`, `sympy 1.14.0`
- **Targets**: Unsolved exposed secp256k1 pubkeys `[140, 145, 150, 155, 160]` from `D:\Estudos\Projetos\Ciencia de Dados\BTCPuzzle\data\puzzles_verified.json`
- **Total Wall-Clock Runtime**: `7.42s`

| Puzzle | Address | Compressed Pubkey (`public_key_hex`) |
|---:|---|---|
| **#140** | `1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xo` | `031f6a332d3c5c4f2de2378c012f429cd109ba07d69690c6c701b6bb87860d6640` |
| **#145** | `19GpszRNUej5yYqxXoLnbZWKew3KdVLkXg` | `03afdda497369e219a2c1c369954a930e4d3740968e5e4352475bcffce3140dae5` |
| **#150** | `1MUJSJYtGPVGkBCTqGspnxyHahpt5Te8jy` | `03137807790ea7dc6e97901c2bc87411f45ed74a5629315c4e4b03a0a102250c49` |
| **#155** | `1AoeP37TmHdFh8uN72fu9AqgtLrUwcv2wJ` | `035cd1854cae45391ca4ec428cc7e6c7d9984424b954209a8eea197b9e364c05f6` |
| **#160** | `1NBC8uXJy1GiJ6drkiZa1WuKn51ps7EPTv` | `02e0a8b039282faf6fe0fd769cfbc4b6b4cf8758ba68220eac420e32b91ddfa673` |

## 1. Bivariate Coppersmith / Howgrave-Graham BKZ-20 on Semaev $S_3(x_1, x_2, x(Q_b)) \equiv 0 \pmod p$

### 1A. Planted Small-Root Recovery Proofs (128-bit & Real 256-bit `secp256k1` Prime)

Synthetic curve points $P_1 = (x_1^*, y_1^*), P_2 = (x_2^*, y_2^*)$ with small $x_1^*, x_2^* \le \lfloor p^\alpha \rfloor$ are summed to $Q_{\text{syn}} = P_1 + P_2$. Only $x_3 = x(Q_{\text{syn}})$ is given to the Howgrave-Graham shift lattice + C++ BKZ-20 + `sympy` $\operatorname{Res}_{x_2}(h_1, h_2)$ solver.

| Benchmark | $p$ Bits | $m$ | $d$ | $\alpha$ | Bound $X$ | Planted $(x_1^*, x_2^*)$ | HG Slack (bits) | $\deg(\text{Res})$ | BKZ ms | Unimodular | Recovered Exactly |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---|
| `planted_128b_m1_d16` | 128 | 1 | 16 | 0.090 | `2759` | `[1131, 2014]` | -10.75 | 8 | 9.4 | `True` | **YES** (exact) |
| `planted_256b_secp_m1_d16` | 256 | 1 | 16 | 0.095 | `20943511` | `[8586839, 15288764]` | -17.56 | 8 | 18.1 | `True` | **YES** (exact) |
| `planted_256b_secp_m2_d25` | 256 | 2 | 25 | 0.095 | `20943511` | `[8586839, 15288764]` | -36.63 | 32 | 167.1 | `True` | **YES** (exact) |
| `planted_256b_above_thresh_m2_d25` | 256 | 2 | 25 | 0.125 | `4294967295` | `[1760936590, 3135326125]` | +2.32 | n/a | 163.9 | `True` | NO (above $\alpha_{\max}$, expected) |

### 1B. Algebraic Structure & Exact $\alpha_{\max}$ Barrier on `secp256k1`

On `secp256k1` ($a = 0, b = 7$), Semaev's 3rd summation polynomial decomposes over only **3 fixed integer polynomials**:

$$S_3(x_1, x_2, x_3) = \underbrace{\big(x_1^2 x_2^2 - 28(x_1 + x_2)\big)}_{A(x_1,x_2)} - x_3 \underbrace{\big(2 x_1 x_2(x_1 + x_2) + 28\big)}_{B(x_1,x_2)} + x_3^2 \underbrace{(x_1 - x_2)^2}_{C(x_1,x_2)}$$

- **Exact Invariant Sublattices ($m=1$ & $m=2$) vs Newton Polygon:**
  - **$m=1$ 3D Invariant Sublattice $\operatorname{span}(A, B, C)$**: Normalized determinant $p^{2/3} X^3$ beats generic $[0,3]^2$ ($\alpha = 0.0833$) up to $\alpha < 1/9 \approx 0.1111$ (empirical `#140` probe crosses HG threshold between $\alpha = 0.107$ and $0.108$, matching $1/9 - \log_2(\sqrt{16})/(3\log_2 p) \approx 0.1085$).
  - **$m=2$ 15D $x_1 \leftrightarrow x_2$-Symmetric Sublattice**: Because $S_3$ is symmetric in $(x_1, x_2)$, $m=2, d=25$ contains a 15-dimensional symmetric sublattice of normalized determinant $p^{23/15} X^4$ that beats generic $[0,4]^2$ ($\alpha = 0.1000$) and $1/9$ up to $\alpha < 7/60 \approx 0.1167$ (empirical `#140` probe yields 15 polynomials below HG through $\alpha = 0.113$ and crosses $+0.04$ bits right at $\alpha = 0.114$, matching $7/60 - \log_2(5)/(4\log_2 p) = 0.1144$).
  - **Asymptotic Newton-polygon ceiling ($m \to \infty$)**: Rectangular Newton polygon $[0,2]^2$ (and symmetrized $(u,v)=(x_1+x_2, x_1 x_2)$) caps Coppersmith at $\alpha_\infty = 1/6 \approx 0.1667$ (Coron/Jochemsz–May bound $XY < p^{2/(3\delta)} = p^{1/3}$).
  - **Factor-base birthday threshold**: Decomposing a general point $Q_b = P_1 + P_2$ with $x(P_1), x(P_2) < p^\alpha$ requires $|\mathcal{F}|^2 \gtrsim p \implies \alpha \ge 0.50$ — a **$3\times$ asymptotic gap** ($0.1667$ vs $0.5000$) and **$4.4\times$ empirical BKZ-20 gap** ($0.113$ vs $0.5000$).

### 1C. Unsolved `#140–#160` Howgrave-Graham Sweep Summary (All 5 Pubkeys × 3 Configs × 7 $\alpha$)

- **Total BKZ-20 runs**: `121` (all unimodular verified: `True`)
- **Exact $\mathbb{Z}$ resultants evaluated below HG threshold**: `38` | **Small integer roots found in $[-X, X]^2$**: **`0`**

| Config | $m$ | $d$ | $\alpha$ | Mean HG Slack (bits) | Min / Max Slack | Below HG (/5) | Resultants Checked | Roots Found | Unimodular |
|---|---:|---:|---:|---:|---|---:|---:|---:|---|
| `m1_d12` | 1 | 12 | 0.050 | -45.38 | -46.16 / -44.95 | 5/5 | 5 | 0 | `True` |
| `m1_d12` | 1 | 12 | 0.100 | -6.51 | -6.86 / -6.34 | 5/5 | 5 | 0 | `True` |
| `m1_d12` | 1 | 12 | 0.125 | +1.79 | +1.79 / +1.79 | 0/5 | 0 | 0 | `True` |
| `m1_d12` | 1 | 12 | 0.150 | +1.79 | +1.79 / +1.79 | 0/5 | 0 | 0 | `True` |
| `m1_d12` | 1 | 12 | 0.180 | +1.79 | +1.79 / +1.79 | 0/5 | 0 | 0 | `True` |
| `m1_d12` | 1 | 12 | 0.200 | +1.79 | +1.79 / +1.79 | 0/5 | 0 | 0 | `True` |
| `m1_d12` | 1 | 12 | 0.250 | +1.79 | +1.79 / +1.79 | 0/5 | 0 | 0 | `True` |
| `m1_d16` | 1 | 16 | 0.050 | -45.17 | -45.96 / -44.75 | 5/5 | 5 | 0 | `True` |
| `m1_d16` | 1 | 16 | 0.100 | -6.31 | -6.66 / -6.14 | 5/5 | 5 | 0 | `True` |
| `m1_d16` | 1 | 16 | 0.125 | +2.00 | +2.00 / +2.00 | 0/5 | 0 | 0 | `True` |
| `m1_d16` | 1 | 16 | 0.150 | +2.00 | +2.00 / +2.00 | 0/5 | 0 | 0 | `True` |
| `m1_d16` | 1 | 16 | 0.180 | +2.00 | +2.00 / +2.00 | 0/5 | 0 | 0 | `True` |
| `m1_d16` | 1 | 16 | 0.200 | +2.00 | +2.00 / +2.00 | 0/5 | 0 | 0 | `True` |
| `m1_d16` | 1 | 16 | 0.250 | +2.00 | +2.00 / +2.00 | 0/5 | 0 | 0 | `True` |
| `m2_d25` | 2 | 25 | 0.050 | -91.76 | -93.27 / -90.85 | 5/5 | 5 | 0 | `True` |
| `m2_d25` | 2 | 25 | 0.100 | -14.45 | -14.97 / -14.25 | 5/5 | 5 | 0 | `True` |
| `m2_d25` | 2 | 25 | 0.125 | +2.32 | +2.32 / +2.32 | 0/5 | 0 | 0 | `True` |
| `m2_d25` | 2 | 25 | 0.150 | +2.32 | +2.32 / +2.32 | 0/5 | 0 | 0 | `True` |
| `m2_d25` | 2 | 25 | 0.180 | +2.32 | +2.32 / +2.32 | 0/5 | 0 | 0 | `True` |
| `m2_d25` | 2 | 25 | 0.200 | +2.32 | +2.32 / +2.32 | 0/5 | 0 | 0 | `True` |
| `m2_d25` | 2 | 25 | 0.250 | +2.32 | +2.32 / +2.32 | 0/5 | 0 | 0 | `True` |

### 1D. Fine Boundary Probe on Puzzle `#140` ($\alpha \in [0.105, 0.115]$)

| Config | $\alpha$ | $\log_2 X$ | $\log_2 \|h_0\|_2$ | HG Thresh | HG Slack (bits) | Polys < HG | Res Deg | Roots Found |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `m1_d16` | 0.105 | 26.88 | 251.82 | 254.00 | -2.18 | 3 | 8 | 0 |
| `m1_d16` | 0.107 | 27.39 | 253.36 | 254.00 | -0.64 | 3 | 8 | 0 |
| `m1_d16` | 0.108 | 27.65 | 254.15 | 254.00 | +0.15 | 0 | - | 0 |
| `m1_d16` | 0.110 | 28.16 | 255.60 | 254.00 | +1.60 | 0 | - | 0 |
| `m1_d16` | 0.112 | 28.67 | 256.00 | 254.00 | +2.00 | 0 | - | 0 |
| `m1_d16` | 0.113 | 28.93 | 256.00 | 254.00 | +2.00 | 0 | - | 0 |
| `m1_d16` | 0.114 | 29.18 | 256.00 | 254.00 | +2.00 | 0 | - | 0 |
| `m1_d16` | 0.115 | 29.44 | 256.00 | 254.00 | +2.00 | 0 | - | 0 |
| `m2_d25` | 0.105 | 26.88 | 500.62 | 509.68 | -9.06 | 15 | 32 | 0 |
| `m2_d25` | 0.107 | 27.39 | 502.53 | 509.68 | -7.15 | 15 | 32 | 0 |
| `m2_d25` | 0.108 | 27.65 | 503.62 | 509.68 | -6.05 | 15 | 32 | 0 |
| `m2_d25` | 0.110 | 28.16 | 505.44 | 509.68 | -4.23 | 15 | 32 | 0 |
| `m2_d25` | 0.112 | 28.67 | 507.65 | 509.68 | -2.02 | 15 | 32 | 0 |
| `m2_d25` | 0.113 | 28.93 | 508.84 | 509.68 | -0.84 | 15 | 32 | 0 |
| `m2_d25` | 0.114 | 29.18 | 509.72 | 509.68 | +0.04 | 0 | - | 0 |
| `m2_d25` | 0.115 | 29.44 | 510.74 | 509.68 | +1.07 | 0 | - | 0 |

## 2. Cross-Pubkey Coordinate & Projective Lattice Audit (`#140, #145, #150, #155, #160`)

All 4 exact $d \times d$ modular lattices reduced via C++ BKZ-20 (`--force-mp --verify`) and calibrated against **15 matched-bit-range random secp256k1 5-pubkey null trials** (seed `2026140160`).

| Lattice | Dim | LLL $\log_2\|b_0\|$ | BKZ-20 $\log_2\|b_0\|$ | $b_1-b_0$ Gap | BKZ-20 $\delta_0$ | GH Ratio | Null Mean $\log_2\|b_0\|$ (SD) | Null Mean $\delta_0$ | Empirical $p$-value | Unimodular | Verdict |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|
| `cross_pubkey_linear_rel_d10` | 10 | 25.728 | 25.694 | +0.034b | 1.006546 | 1.3950 | 25.473 (0.161) | 0.991266 | 0.9375 | `True` | Consistent w/ Null |
| `cross_pubkey_linear_rel_d15` | 15 | 17.169 | 17.153 | +0.016b | 1.004011 | 1.1331 | 17.218 (0.090) | 1.007017 | 0.3125 | `True` | Consistent w/ Null |
| `cross_pubkey_projective_d10` | 10 | 230.625 | 230.506 | +0.075b | 1.007383 | 1.4066 | 230.342 (0.153) | 0.996015 | 0.7500 | `True` | Consistent w/ Null |
| `cross_pubkey_projective_d15` | 15 | 238.553 | 238.553 | +0.041b | 0.982572 | 0.8197 | 239.057 (0.116) | 1.005761 | 0.0625 | `True` | Consistent w/ Null |

## 3. Differential Related-Key BSGS Attack on Unsolved `#140–#160`

- **Shared Baby-Step Table**: `B = 4096` (`2^12`, built in `9.9ms`; negation symmetry doubles stride to `2^13`)
- **Self-Test Verification**: `passed = True` across all 7 boundary/interior signed offsets `[0, 1, -4096, 1234567, -3141592, 4194304, -4194304]` (`6.0ms`)
- **Search Coverage**: Signed $|\delta| \le 2^{22}$ (`8,388,609` offsets/target) × `82` unique targets = **`687,865,938` effective offsets** searched in **`230.7ms`** (`512` Montgomery batch inversions)
- **Related-Key BSGS Hits**: **`0` / 82** (no small signed shift $|\delta| \le 2^{22}$ relates any consecutive pair, GLV image, or power-of-2 pair)

### 3A. Coordinate Bit-Length & Hamming Weight Audit of $x(R)$ Across All 82 Differential Targets

- **Bit-Length of $x(R)$**: min `252` (`Q_145 - 16*Q_140`, expected min $\approx 249.64`), mean `254.939`, max `256`
- **Hamming Weight of $x(R)$**: mean `126.89` (expected `128.0`, $z = -1.256$, $p = 0.2091$), std `9.211` (expected `8.0`)
- **Extremes**: min `108` (`Q_160 - 1*(+psi(Q_155))`, Binomial $p = 0.01463$), max `150` (`Q_145 - 34*Q_140`, Binomial $p = 0.00708$), Bonferroni outliers ($p < 0.000610$): **`0`**
- **Uniformity of $x(R)/p$**: 1-sample KS $D = 0.0873$, $p = 0.5304$

### 3B. All 10 Power-of-2 Aligned Pairs $R = Q_b - 2^{b-a} Q_a$

| Differential Target | Pair | $2^{b-a}$ | BSGS Hit ($|\delta| \le 2^{22}$) | $\text{bitlen}(x(R))$ | $\text{HW}(x(R))$ | $x(R)$ Prefix (hex) |
|---|---|---:|---|---:|---:|---|
| `Q_145 - 32*Q_140` | `(140, 145)` | `32` | None | 255 | 135 | `4d7dd3f2a33e923d...` |
| `Q_150 - 32*Q_145` | `(145, 150)` | `32` | None | 256 | 119 | `98a36e9d27311b68...` |
| `Q_155 - 32*Q_150` | `(150, 155)` | `32` | None | 256 | 141 | `efbb3fe55d4bbba1...` |
| `Q_160 - 32*Q_155` | `(155, 160)` | `32` | None | 256 | 122 | `8bcf6219a5c63133...` |
| `Q_150 - 1024*Q_140` | `(140, 150)` | `1024` | None | 256 | 123 | `d643f52ab8dd44f5...` |
| `Q_155 - 32768*Q_140` | `(140, 155)` | `32768` | None | 255 | 131 | `6f0d31f342e0adb2...` |
| `Q_160 - 1048576*Q_140` | `(140, 160)` | `1048576` | None | 255 | 126 | `4b08dd03aeeb59b0...` |
| `Q_155 - 1024*Q_145` | `(145, 155)` | `1024` | None | 256 | 126 | `abd41f5526c3d1a8...` |
| `Q_160 - 32768*Q_145` | `(145, 160)` | `32768` | None | 256 | 129 | `c67656923802c6ec...` |
| `Q_160 - 1024*Q_150` | `(150, 160)` | `1024` | None | 256 | 122 | `e2315b6a7fe90882...` |

## Overall Cryptanalytic Verdict

1. **Coppersmith-BKZ Pipeline Verified End-to-End**: Exact recovery of planted 128-bit and 256-bit `secp256k1` roots on $S_3(x_1, x_2, x_3) \equiv 0 \pmod p$ with `verified_unimodular = true`.
2. **Sharp Mathematical Barrier on `#140–#160`**: Empirical Howgrave-Graham threshold saturates at $\alpha_{\max} = 0.107$ ($m=1, d=16$, 3D sublattice ceiling $1/9 \approx 0.1111$) and $\alpha_{\max} = 0.113$ ($m=2, d=25$, 15D symmetric sublattice ceiling $7/60 \approx 0.1167$), both bounded by the asymptotic Newton-polygon wall $1/6 \approx 0.1667 \ll 1/2$ needed for factor-base decomposition; `38` exact $\mathbb{Z}$ resultants confirm **0** small-root decompositions on `#140–#160`.
3. **No Cross-Pubkey Linear/Projective Relation**: All 4 exact `d=10` and `d=15` BKZ-20 coordinate & projective lattices match 15 matched-bit-range secp256k1 null trials (0 anomalies).
4. **No Differential Related-Key Shift**: All `82` scalar, GLV, and power-of-2 pairs return **0** hits across $|\delta| \le 2^{22}$ (`687,865,938` offsets), and $x(R)$ bit-lengths/Hamming weights are indistinguishable from uniform $\mathbb{F}_p$.
