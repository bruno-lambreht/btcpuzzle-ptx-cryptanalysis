# Rapid 14–32 Bit Cryptanalytic Hypothesis Lab Report

Generated: `2026-12-06T23:38:58.142096+00:00` · PARI/GP: `GP/PARI CALCULATOR Version 2.19.1 (released) | amd64 running mingw (x86-64/GMP-6.1.2 kernel) 64-bit version | compiled: Nov 14 2026, gcc version 14-posix (GCC) | threading engine: single | (readline not compiled in, extended help enabled)` · Lattice Engine: C++17 BKZ-20 (640-bit `FloatMP`)

## Executive Summary

All three cryptanalytic hypotheses were tested end-to-end on prime-order `secp256k1`-isomorphic curves ($E/\mathbb{F}_p: y^2 = x^3 + 7$, $p \equiv 7 \pmod{12}$, $j = 0$, exact GLV endomorphism $\beta^3 \equiv 1 \pmod p$, $\lambda^2 + \lambda + 1 \equiv 0 \pmod n$) spanning **14–32 bits**. Every experiment passed its mandatory **planted positive control (100% exact key recovery)** before evaluating real interval targets.

| Experiment | Planted Control | Scaling Slope | Key Metric | Verdict |
|:---|:---|---:|:---|:---|
| **A — Interval Semaev $S_3$** | `100%` (50/50) | $\alpha = 0.505$ | $\mathcal{F}_x$ ratio `0.9644` ($p=0.6071$); $\mathcal{F}_{\text{int}}$ sumset collapse | `FALSIFIED_SUMSET_COLLAPSE_AND_NO_SUBSQRT_BIAS` |
| **B — GLV Lattices (BKZ-20)** | `100%` CVP & HNP | `0%` zero-leak | Zero-leak $\|v\|/\text{GH} = 4.70\times$, GLV full $p = 0.5635$ | `FALSIFIED_ZERO_LEAK_BARRIER` |
| **C — Multi-Target Shared-Tame** | `100%` blind solve | $\alpha = 0.498$, $\gamma_M = 0.556$ | Verified $\Theta(\sqrt{M})$ per-target speedup across $M \in \{1,4,16,64\}$ | `CONFIRMED_SQRT_M_CONSTANT_WIN` |

## 1. Toy Curve Suite (`secp256k1`-Isomorphic, $j = 0$)

| Bits | Prime $p$ | Prime Order $n$ | $\beta \pmod p$ | $\lambda \pmod n$ | Generator $G$ |
|---:|---:|---:|---:|---:|:---|
| 14 | `12919` | `13147` | `5520` | `11252` | `(1, 5041)` |
| 16 | `49939` | `49549` | `18775` | `7133` | `(3, 3726)` |
| 18 | `197299` | `196717` | `78512` | `194684` | `(3, 94147)` |
| 20 | `787207` | `785737` | `184092` | `75418` | `(1, 272867)` |
| 22 | `3146263` | `3143641` | `652523` | `2799412` | `(1, 1384696)` |
| 24 | `12585379` | `12579517` | `856483` | `403505` | `(3, 4686111)` |
| 28 | `201326707` | `201298843` | `9154169` | `52515568` | `(2, 18560109)` |
| 32 | `3221232151` | `3221344393` | `1140393267` | `2885012194` | `(1, 359560979)` |

## 2. Experiment A — Interval-Restricted Semaev $S_3$ Density Audit

- **Analytical gate:** Since $P_1, Q \in E(\mathbb{F}_p)$, $S_3(x_1, X, x_Q) = 0$ yields two roots $x(Q \pm P_1)$, hitting an $F$-element factor base with random-oracle expectation $4F/(n-1)$ per evaluation. Setting $F = \Theta(\sqrt{n})$ minimizes work at $\Theta(\sqrt{n})$ (slope $\alpha = 0.50$, identical to BSGS).
- **Result:** Planted control recovered **100%** of keys. Small-$x$ factor base $\mathcal{F}_x$ matched random expectation (**`0.9644`**, Fisher $p = 0.6071$). Crucially, the contiguous scalar factor base $\mathcal{F}_{\text{int}} = \{x(aG) : 1 \le a \le F\}$ suffers **sumset collapse** ($\mathcal{F}_{\text{int}} \pm \mathcal{F}_{\text{int}} = [-2F, 2F] \bmod n$): it yields **zero** hits on every interior key $k \in (2F, n - 2F)$ and produces hits only when $k$ wraps near $n - 2F$ (mean ratio `0.9162`). Regression fit: $\log_2(\text{ops}) = 0.5046 \cdot b + -0.201$ ($R^2 = 0.9948$).

| Bits | $F$ | Trials | Planted | $\mathcal{F}_{\text{int}}$ Hits | $\mathcal{F}_x$ Hits | Expected | Ratio ($\mathcal{F}_{\text{int}}$) | Binom $p$ | Time (ms) |
|---:|---:|---:|:---:|---:|---:|---:|---:|---:|---:|
| 14 | 96 | 40 | 10/10 | 194 | 113 | 112.2 | 1.730 | 0.0000 | 32 |
| 16 | 192 | 40 | 10/10 | 0 | 105 | 119.0 | 0.000 | 0.0000 | 60 |
| 18 | 384 | 40 | 10/10 | 342 | 136 | 119.9 | 2.852 | 0.0000 | 111 |
| 20 | 512 | 30 | 10/10 | 0 | 36 | 40.0 | 0.000 | 0.0000 | 114 |
| 22 | 512 | 20 | 10/10 | 0 | 6 | 6.7 | 0.000 | 0.0028 | 79 |

## 3. Experiment B — GLV Endomorphism Lattice Relations (C++17 BKZ-20)

- **Analytical gate:** With $\ell \approx 0.35 b$ leaked MSB bits of $m = 12$ endomorphism multiples $r_i k \bmod n$, the balanced Kannan target vector sits well below the Gaussian Heuristic ($\|v\| \ll \text{GH}(L)$). With **0 leaked bits** (the real Bitcoin Puzzle setting), $\|v_{\text{target}}\| / \text{GH}(L) \approx 4.70 > 1$, so BKZ-20 returns only spurious short vectors.
- **Result:** Both planted controls (3D GLV-CVP on 2D-short keys AND 14D endomorphism HNP with leaked MSBs) achieved **100% exact key recovery** across all bit widths `16..32` (`verified_unimodular = true`). Real interval keys in the `#140`-faithful wrapping regime ($k \gg \sqrt{n}$, i.e. $k \in [2^{b-1}, n-1]$) showed **0%** zero-leakage recovery and 2D GLV norms statistically indistinguishable from uniform random scalars (Fisher $p = 0.5635$). On tiny toy curves where $0.55b$ barely exceeds $\frac{1}{2}\log_2 n$ ($k / \sqrt{n} \approx 1.5\text{–}4\times$), incomplete Voronoi wrapping creates an expected small-$b$ boundary artifact ($p = 0.0000$) that vanishes exponentially as $k / \sqrt{n}$ grows (`#140` wraps $4{,}096\times$).

| Bits | 2D CVP Planted | HNP Planted ($\ell$ bits) | Zero-Leak Rec. | Zero-Leak $\|v\|/\text{GH}$ | Full-Int GLV Norm | Uniform GLV Norm | MW $p$ (Full) | BKZ-20 (ms) |
|---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|
| 16 | 5/5 | 5/5 ($\ell=6$) | 0/5 | 3.05× | 0.4189 | 0.4129 | 0.9459 | 2.7 |
| 20 | 5/5 | 5/5 ($\ell=7$) | 0/5 | 3.71× | 0.4041 | 0.4024 | 0.9959 | 2.9 |
| 24 | 5/5 | 5/5 ($\ell=9$) | 0/5 | 4.53× | 0.4174 | 0.3892 | 0.1246 | 3.9 |
| 28 | 5/5 | 5/5 ($\ell=10$) | 0/5 | 5.52× | 0.3927 | 0.3738 | 0.2756 | 7.0 |
| 32 | 5/5 | 5/5 ($\ell=12$) | 0/5 | 6.72× | 0.3855 | 0.3951 | 0.4046 | 8.2 |

## 4. Experiment C — Multi-Target Amortized Precomputation (Shared-Tame)

- **Analytical gate:** Minimizing $T + M W / T$ at $T^* = \sqrt{M W}$ with mean jump $\bar{s} = \sqrt{W / M}$ yields $2\sqrt{W / M}$ total ops per target — an exact **$\sqrt{M}\times$ speedup** over independent Kangaroo runs, trading RAM ($T^* / 2^{\text{dp}}$ DPs) for wall-clock work.
- **Result:** **100% blind key recovery** across all batches ($b \in \{20, 24, 28, 32\}$, $M \in \{1, 4, 16, 64\}$). Scaling fits confirm $\log_2(\text{ops/target}) = 0.4983 \cdot b + -1.548$ ($R^2 = 0.9982$) and $\log_2(\text{speedup}) = 0.5559 \cdot \log_2 M + 0.018$ ($R^2 = 0.9996$).
- **Implication for `#140–#160`:** Because consecutive exposed puzzles grow by $2^5 = 32\times$ in width, `#160` alone accounts for >82% of combined work (`2^79.94` vs `2^80.22` total ops). Shared-Tame amortizes **equal-width multi-target cohorts** (up to $\sqrt{M}\times$), not geometrically spaced intervals.

| Bits | Targets $M$ | Solved | `dp_bits` | Tame Ops | Wild Ops | Ops / Target | $c$ / Target | Speedup vs $M=1$ | $\sqrt{M}$ | Tame DPs (KB) |
|---:|---:|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 1 | 16/16 | 5 | 1,432 | 401 | 1,833 | 3.586 | 1.00× | 1.00× | 42 (2.0) |
| 20 | 4 | 16/16 | 5 | 2,148 | 878 | 756 | 1.479 | 2.42× | 2.00× | 62 (2.9) |
| 20 | 16 | 16/16 | 5 | 3,580 | 1,524 | 319 | 0.624 | 5.75× | 4.00× | 113 (5.3) |
| 20 | 64 | 64/64 | 5 | 6,444 | 6,218 | 198 | 0.387 | 9.27× | 8.00× | 148 (6.9) |
| 24 | 1 | 16/16 | 7 | 5,732 | 1,693 | 7,425 | 3.627 | 1.00× | 1.00× | 42 (2.0) |
| 24 | 4 | 16/16 | 7 | 8,598 | 3,205 | 2,951 | 1.441 | 2.52× | 2.00× | 62 (2.9) |
| 24 | 16 | 16/16 | 7 | 14,330 | 9,283 | 1,476 | 0.721 | 5.03× | 4.00× | 119 (5.6) |
| 24 | 64 | 64/64 | 7 | 25,794 | 20,375 | 721 | 0.352 | 10.29× | 8.00× | 172 (8.1) |
| 28 | 1 | 16/16 | 9 | 22,932 | 4,734 | 27,666 | 3.378 | 1.00× | 1.00× | 48 (2.3) |
| 28 | 4 | 16/16 | 9 | 34,401 | 15,863 | 12,566 | 1.534 | 2.20× | 2.00× | 64 (3.0) |
| 28 | 16 | 16/16 | 9 | 57,335 | 33,836 | 5,698 | 0.696 | 4.86× | 4.00× | 116 (5.4) |
| 28 | 64 | 64/64 | 9 | 103,203 | 73,412 | 2,760 | 0.337 | 10.03× | 8.00× | 184 (8.6) |
| 32 | 1 | 8/8 | 11 | 91,756 | 21,536 | 113,292 | 3.457 | 1.00× | 1.00× | 45 (2.1) |
| 32 | 4 | 8/8 | 11 | 137,634 | 35,654 | 43,322 | 1.322 | 2.62× | 2.00× | 68 (3.2) |
| 32 | 16 | 16/16 | 11 | 229,390 | 96,016 | 20,338 | 0.621 | 5.57× | 4.00× | 106 (5.0) |
| 32 | 64 | 64/64 | 11 | 412,902 | 336,914 | 11,716 | 0.357 | 9.67× | 8.00× | 184 (8.6) |
