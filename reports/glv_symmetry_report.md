# GLV Endomorphism, Symmetry & Multi-Target Kangaroo Cryptanalysis — Bitcoin Puzzle

Generated UTC: `2026-12-08T19:17:30Z`

## 1. Exact secp256k1 GLV Endomorphism Verification
- $\beta = \texttt{0x7ae96a2b657c07106e64479eac3434e99cf0497512f58995c1396c28719501ee}$ (`beta^3 mod p == 1`: `True`, `beta^2 + beta + 1 == 0 mod p`: `True`)
- $\lambda = \texttt{0x5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72}$ (`lambda^3 mod n == 1`: `True`, `lambda^2 + lambda + 1 == 0 mod n`: `True`)
- Generator checks: `psi(G) == lambda*G`: `True` | `psi^2(G) == lambda^2*G`: `True` | `psi^3(G) == G`: `True`

| Puzzle | `Q == kG` | `psi(Q) == lam*Q` | `psi^2(Q) == lam^2*Q` | Orbit Size 6 | `bits(lam*k mod n)` | `bits(lam^2*k mod n)` |
|---:|:---:|:---:|:---:|:---:|---:|---:|
| #65 | `True` | `True` | `True` | `True` | 255 | 256 |
| #70 | `True` | `True` | `True` | `True` | 255 | 256 |
| #130 | `True` | `True` | `True` | `True` | 256 | 255 |

## 2. Exact 2D Gauss-Lagrange Reduction of $L_{\text{GLV}}$ & Audit of All 82 Verified Keys
- Reduced basis $v_1 = (\texttt{-0x3086d221a7d46bcde86c90e49284eb15}, \texttt{0xe4437ed6010e88286f547fa90abfe4c3})$, $\|v_1\|_2 = 2^{127.8664}$ (`0.911581 * sqrt(n)`)
- Reduced basis $v_2 = (\texttt{0x114ca50f7a8e2f3f657c1108d9d44cfd8}, \texttt{0x3086d221a7d46bcde86c90e49284eb15})$, $\|v_2\|_2 = 2^{128.1345}$ (`1.097703 * sqrt(n)`)
- Basis angle: **92.058°** | Exact $|\det| == n$: `True`
- Exact $L_\infty$ shortest vector $\lambda_{1,\infty}(L_{\text{GLV}}) = \texttt{0xe4437ed6010e88286f547fa90abfe4c3} \approx 2^{127.8346}$
- Exact Voronoi covering radius $\rho(L_{\text{GLV}}) = 2^{127.4879}$ (`0.701178 * sqrt(n)`)
- Positive $x$-axis Voronoi boundary $k_{\text{Voronoi}} = 2^{127.1563}$ (separates trivial $k_2 = 0$ for `#1`–`#125` from non-trivial 2D folding at `#130`–`#160`!)

### 82-Key GLV Decomposition Summary
- All 82 exact congruences $k_1 + k_2\lambda \equiv k_n \pmod n$ verified: `True`
- Trivial minimal decompositions ($k_2 = 0$, $b \le 125$): **81 / 82**
- Non-trivial Voronoi-folded decompositions ($k_2 \neq 0$, $b > 128$): **1 / 82** (exclusively **#130**)
- $|k_1|$ bit-length distribution across 82 keys: min=`1`, median=`41.5`, mean=`45.256`, max=`126`
- $|k_2|$ bit-length distribution across 82 keys: `0` for all `#1`–`#125`, and **`127` bits** for `#130` (`|k1| = 126` bits)
- **Puzzle #130 calibration** vs 5000 random 130-bit keys: $\|(k_1, k_2)\|_2 / \sqrt{n} = \mathbf{0.374319}$ (norm $2^{126.5823}$ vs $k_{130} \approx 2^{129.70}$; null mean `0.469998`, range `[0.322983, 0.693633]`, one-sided $p = \mathbf{0.1854}$)
- **GLV conjugate scatter** ($\pm\lambda k_n, \pm\lambda^2 k_n \bmod n$): min signed magnitude across 82 keys = **249 bits** (at `#62`, expected random min `246.64` bits)
- **Pairwise cross-key GLV audit** (3321 pairs): min distance = **249 bits** (expected random min `241.3` bits)
- **GLV key-generation bias detected:** `False`

### High-Bit Verified Keys (#65–#130) Minimal & Non-Trivial GLV Norms
| Puzzle | `|k1|` bits | `|k2|` bits | Exact Norm (`log2`) | Non-Trivial Norm (`log2`) | `NT Norm / sqrt(n)` | Min Conjugate Bits |
|---:|---:|---:|---:|---:|---:|---:|
| #65 | 65 | 0 | 64.73 | 127.87 | 0.9116 | 255 |
| #66 | 66 | 0 | 65.33 | 127.87 | 0.9116 | 255 |
| #67 | 67 | 0 | 66.85 | 127.87 | 0.9116 | 255 |
| #68 | 68 | 0 | 67.58 | 127.87 | 0.9116 | 254 |
| #69 | 69 | 0 | 68.01 | 127.87 | 0.9116 | 254 |
| #70 | 70 | 0 | 69.72 | 127.87 | 0.9116 | 255 |
| #75 | 75 | 0 | 74.25 | 127.87 | 0.9116 | 255 |
| #80 | 80 | 0 | 79.87 | 127.87 | 0.9116 | 254 |
| #85 | 85 | 0 | 84.12 | 127.87 | 0.9116 | 253 |
| #90 | 90 | 0 | 89.49 | 127.87 | 0.9116 | 255 |
| #95 | 95 | 0 | 94.37 | 127.87 | 0.9116 | 255 |
| #100 | 100 | 0 | 99.45 | 127.87 | 0.9116 | 255 |
| #105 | 105 | 0 | 104.52 | 127.87 | 0.9116 | 255 |
| #110 | 110 | 0 | 109.75 | 127.87 | 0.9116 | 255 |
| #115 | 115 | 0 | 114.60 | 127.87 | 0.9116 | 255 |
| #120 | 120 | 0 | 119.47 | 127.87 | 0.9110 | 255 |
| #125 | 125 | 0 | 124.82 | 127.84 | 0.8951 | 255 |
| #130 | 126 | 127 | 126.58 | 126.58 | 0.3743 | 255 |

## 3. Symmetry Strategies: 1-Fold vs 2-Fold ($P \sim -P$) vs 6-Fold ($P \sim \pm\psi^i(P)$) ($N = 2^{20}$, 30 Trials)

### A. Bounded 1D Interval $[0, N)$
| Strategy | Solved | Mean $c = \text{Ops}/\sqrt{N}$ | Median $c$ | Speedup vs 1-Fold | Structural Behavior |
|:---|---:|---:|---:|---:|:---|
| 1-fold Standard Pollard Kangaroo | 30/30 | **2.144** | 2.077 | 1.00× | Monotonic 1D walk, theoretical $c = 2.00$ |
| 2-fold Negation Symmetry ($P \sim -P$) | 30/30 | **1.411** | 1.415 | **1.52×** (th. $\sqrt{2} = 1.41\times$) | Preserves $[-N/2, N/2]$ cleanly ($c \approx 1.36$, W–W neg solves: 4) |
| 6-fold GLV Quotient Walk | 0/30 | >20.0 (escape) | — | **0.00× (fails)** | 100% interval escape; 10-step scalar jumps to **254.05 bits** |
| 1D Walk + 6-fold DP Orbit Matching | 30/30 | 1.407 | 1.241 | 0.00% over 2-fold | **0** $\psi/\psi^2$ collisions (blocked by $\lambda_{1,\infty} = 2^{127.835}$) |

### B. 2D GLV-Short Keys (Eisenstein Ball Area $N = 2^{20}$, Full 256-Bit $k \bmod n$)
- Mean 1D scalar bit-length mod $n$: **255.33 bits** (1D Kangaroo would require $O(2^{128})$).
| 2D GLV-Kangaroo Symmetry | Solved | Mean $c = \text{Ops}/\sqrt{N}$ | Median $c$ | Speedup vs 1-Fold |
|:---|---:|---:|---:|---:|
| 2D 1-fold (no symmetry) | 30/30 | 1.832 | 1.503 | 1.00× |
| 2D 2-fold ($P \sim -P$) | 30/30 | 1.696 | 1.499 | 1.08× |
| 2D 6-fold ($P \sim \pm\psi^i(P)$) | 30/30 | **0.877** | 0.951 | **2.09×** (th. $\sqrt{6} = 2.45\times$; **1.93×** vs 2-fold) |

### C. Exact Regime Thresholds: `#71`–`#125` vs `#130`–`#160` vs Full Group
- **GLV Voronoi Folding Threshold ($b > 128$, exact $2^{127.1563}$):** Below `#128` (`#71`–`#125`), minimal GLV decomposition is strictly trivial $(k, 0)$ and $\lambda_{1,\infty} = 2^{127.8346}$ algebraically forbids any $\psi$-collision inside the interval. Starting at **`#130`** (`#130`–`#160`), keys cross $k_{\text{Voronoi}}$ and fold into non-trivial 2D pairs $(k_1, k_2)$ with max coordinate capped at $2^{127.4879}$ (enabling GLV scalar-mul acceleration, though **not** shrinking the $2^{b-1}$ 1D search cardinality!).
- **Algorithmic ECDLP Crossover (2D 6-fold GLV-Kangaroo vs 1D 2-fold Kangaroo):**
  - For **1D bounded keys** $k \in [2^{b-1}, 2^b)$: full-Voronoi 2D 6-fold GLV-Kangaroo costs $O(2^{127.48})$ (6-fold Pollard rho $O(2^{127.03})$), which only beats 1D 2-fold Kangaroo ($1.36 \cdot 2^{(b-1)/2}$) for **$b > 254.18$ bits** (well above `#160`'s $2^{79.94}$ ops).
  - For **2D GLV-short keys** ($|k_1|, |k_2| \le 2^s$, 256-bit $k \bmod n$): 2D 6-fold GLV-Kangaroo ($\approx 0.85 \cdot 2^s$) beats full-group 1D Kangaroo for all $s < 128$, and beats $b$-bit 1D Kangaroo whenever $s < (b - 1)/2 + 0.68$.

| Puzzle $b$ | 1D 2-Fold (`log2 ops`) | 2D Full 6-Fold (`log2 ops`) | GLV Folding Active? | Max `|k_i|` Bits | GLV Cross-Coll Ratio (`log2`) | 2D Beats 1D on 1D Key? |
|---:|---:|---:|:---:|---:|---:|:---:|
| #71 | 35.44 | 127.48 | `False` | 71.00 | 0 (impossible) | `False` |
| #80 | 39.94 | 127.48 | `False` | 80.00 | 0 (impossible) | `False` |
| #100 | 49.94 | 127.48 | `False` | 100.00 | 0 (impossible) | `False` |
| #125 | 62.44 | 127.48 | `False` | 125.00 | 0 (impossible) | `False` |
| #127 | 63.44 | 127.48 | `False` | 127.00 | 0 (impossible) | `False` |
| #128 | 63.94 | 127.48 | `True` | 127.49 | 0 (impossible) | `False` |
| #129 | 64.44 | 127.48 | `True` | 127.49 | 0 (impossible) | `False` |
| #130 | 64.94 | 127.48 | `True` | 127.49 | 2^-126.0 | `False` |
| #135 | 67.44 | 127.48 | `True` | 127.49 | 2^-121.0 | `False` |
| #140 | 69.94 | 127.48 | `True` | 127.49 | 2^-116.0 | `False` |
| #145 | 72.44 | 127.48 | `True` | 127.49 | 2^-111.0 | `False` |
| #150 | 74.94 | 127.48 | `True` | 127.49 | 2^-106.0 | `False` |
| #155 | 77.44 | 127.48 | `True` | 127.49 | 2^-101.0 | `False` |
| #160 | 79.94 | 127.48 | `True` | 127.49 | 2^-96.0 | `False` |
| #200 | 99.94 | 127.48 | `True` | 127.49 | 2^-56.0 | `False` |
| #254 | 126.94 | 127.48 | `True` | 127.49 | 2^-2.0 | `False` |
| #256 | 127.94 | 127.48 | `True` | 127.49 | 2^0.0 | `True` |

## 4. Multi-Target Simultaneous Kangaroo ($M \in \{1, 2, 4, 5, 16\}$, $N = 2^{20}$, 30 Trials)

### A. Batching $M$ Independent Same-Range Targets (Shared Tame + Wild–Wild Union-Find)
| Targets $M$ | Solved | Total Ops / $\sqrt{N}$ | Amortized Per Key / $\sqrt{N}$ | Empirical Per-Key Speedup | Two-Phase Theory ($\frac{\sqrt{\pi}}{2}\sqrt{M}$) | Kuhn–Struik Bound ($\sqrt{M}$) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30/30 | 1.253 | **1.253** | **1.00×** | 1.00× | 1.00× |
| 2 | 30/30 | 2.160 | **1.080** | **1.16×** | 1.25× | 1.41× |
| 4 | 30/30 | 2.955 | **0.739** | **1.70×** | 1.77× | 2.00× |
| 5 | 30/30 | 3.227 | **0.645** | **1.94×** | 1.98× | 2.24× |
| 16 | 30/30 | 5.754 | **0.360** | **3.48×** | 3.54× | 4.00× |

### B. Control Experiment: Splitting 1 Single Puzzle into $M$ Sub-Ranges
| Sub-Ranges $M$ | Solved | Mean Ops / $\sqrt{N}$ | Empirical Speedup | Theoretical Speedup |
|---:|---:|---:|---:|---:|
| 1 | 30/30 | 1.278 | **1.00×** | 1.00× |
| 2 | 30/30 | 1.485 | **0.86×** | 1.00× |
| 4 | 30/30 | 1.410 | **0.91×** | 1.00× |
| 5 | 30/30 | 1.281 | **1.00×** | 1.00× |
| 16 | 30/30 | 1.432 | **0.89×** | 1.00× |

### C. Projection for the 5 Unsolved Exposed Bitcoin Puzzles (`#140, #145, #150, #155, #160`)
- Combined sequential SOTA work (RTX 4070 PTX @ `2.16 Gops/s`): **2.074e+07 GPU-years**.
- Because intervals grow geometrically by **$32\times$ per step** ($\sqrt{32} = 5.66\times$ per step), `#160` alone constitutes **82.3%** of combined $\sum \sqrt{W_i}$ effort.
- True sqrt(M) scaling (2.236x for M=5) requires equal-width or overlapping search widths; across #140-#160 (32x geometric stride), #160 alone accounts for 82.3% of combined sqrt(W) work.

## 5. Cryptanalytic Verdict
- **Zero GLV vulnerability across all 82 solved keys:** Exact 2D Gauss-Lagrange CVP confirms trivial $(k, 0)$ for all 81 keys `#1`–`#125`, unbiased Voronoi folding on `#130` ($p = 0.1854$), and uniform ~255-bit conjugate scattering.
- **Optimal algorithm for Bitcoin Puzzle `#71`–`#160`:** 1D 2-fold Negation Symmetry Kangaroo ($P \sim -P$, $c \approx 1.36 \cdot 2^{(b-1)/2}$) remains optimal; 6-fold GLV quotienting destroys 1D interval locality and only unlocks $\sqrt{6}\times$ speedups on 2D GLV-short keys or $b > 254$-bit full-group ECDLP.
- **Multi-target batching:** Yields true $\Theta(\sqrt{M})$ amortized speedup when solving $M$ same-width independent targets (`3.48×` at $M=16$ vs two-phase theory `3.54×` / Kuhn–Struik `4.00×`), yields strictly `<= 1.00×` when splitting a single target into sub-ranges, and provides only minor concentric Tame reuse across `#140`–`#160` due to the $32\times$ geometric stride.
