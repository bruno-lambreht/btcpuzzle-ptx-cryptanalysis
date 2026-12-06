# Xedni Calculus, CM / Isogeny Graph & Cheon / GLV Group Audit — Unsolved Puzzles #140–#160

## 1. Execution Provenance & Target Verification
- **Timestamp (UTC):** `2026-12-06T21:56:13.623441+00:00`
- **PARI/GP Engine:** `GP/PARI CALCULATOR Version 2.19.1 (released) | amd64 running mingw (x86-64/GMP-6.1.2 kernel) 64-bit version | compiled: Nov 14 2026, gcc version 14-posix (GCC) | threading engine: single`
- **PARI/GP Binary:** `D:\Estudos\Projetos\Ciencia de Dados\BTCPuzzle\tools\pari\gp64.exe` (SHA-256 `1dd6a5a72fb8ecbbabe112281236fb1e19264501040e500109469b6cc07efccd`)
- **GP Script:** `D:\Estudos\Projetos\Ciencia de Dados\BTCPuzzle\analysis\pari_scripts\xedni_lift_140_160.gp` (PARI/GP internal wall time: `7156 ms`, total subprocess wall: `7.183 s`)
- **Scope:** Strictly unsolved exposed-pubkey puzzles `#140, #145, #150, #155, #160` (`5/5` Base58Check P2PKH, curve, full prime order $n$, and GLV endomorphism verified).

| Puzzle | P2PKH Address | On Curve | Full Order $n$ | $\psi(Q)=\lambda Q$ | Legendre $(x/p)$ | Cubic Char $=1$ | Weil $e_n(G,Q)$ |
|---:|:---|:---:|:---:|:---:|---:|:---:|---:|
| #140 | `1QKBaU6WAeycb3DbKbLBkX7vJiaS8r42Xo` | `True` | `True` | `True` | `1` | `True` | `1` |
| #145 | `19GpszRNUej5yYqxXoLnbZWKew3KdVLkXg` | `True` | `True` | `True` | `-1` | `True` | `1` |
| #150 | `1MUJSJYtGPVGkBCTqGspnxyHahpt5Te8jy` | `True` | `True` | `True` | `1` | `False` | `1` |
| #155 | `1AoeP37TmHdFh8uN72fu9AqgtLrUwcv2wJ` | `True` | `True` | `True` | `1` | `False` | `1` |
| #160 | `1NBC8uXJy1GiJ6drkiZa1WuKn51ps7EPTv` | `True` | `True` | `True` | `-1` | `False` | `1` |

## 2. Concrete Silverman Xedni Calculus Lifts of Real `#140–#160` Points to $\tilde{E}/\mathbb{Q}$

### 2.1 Direct Centered-Coordinate Weierstrass Lifts ($r = 1 \dots 5$, Exact `matsolve` over $\mathbb{Q}$ & CRT $\mathbb{Z}$-Model)
Every lifted curve $\tilde{E}_r: y^2 + a_1 xy + a_3 y = x^3 + a_2 x^2 + a_4 x + a_6$ reduces mod $p$ to `secp256k1` ($y^2 = x^3 + 7$, $j \equiv 0 \pmod p$) and passes **EXACTLY** through all $r$ real lifted points (`ellisoncurve == 1` for both the $\mathbb{Z}_{(p)}$-integral rational model and the CRT-scaled pure-$\mathbb{Z}$ model).

| Lift Point Set | $r$ | All $r/r$ On $\tilde{E}$ | Mod-$p$ `secp256k1` | Max $a_i$ Num / Den (bits) | $\Delta(\tilde{E}_r)$ Num / Den (bits) | $\log_2|\Delta(\tilde{E}_r)|$ | Pure-$\mathbb{Z}$ $\Delta$ (bits) | Time (ms) |
|:---|---:|:---:|:---:|---:|---:|---:|---:|---:|
| `Q140` | 1 | `True` (`Z:True`) | `True` ($j\equiv 0$: `True`) | 759 / 1 | 1527 / 1 | 1526.60 | 1527 | 0 |
| `Q140_Q145` | 2 | `True` (`Z:True`) | `True` ($j\equiv 0$: `True`) | 1015 / 255 | 2290 / 762 | 1527.85 | 7652 | 1 |
| `Q140_Q145_Q150` | 3 | `True` (`Z:True`) | `True` ($j\equiv 0$: `True`) | 1517 / 759 | 4555 / 3029 | 1526.04 | 13670 | 1 |
| `Q140_Q145_Q150_Q155` | 4 | `True` (`Z:True`) | `True` ($j\equiv 0$: `True`) | 1774 / 1014 | 7113 / 5068 | 2044.82 | 17276 | 2 |
| `Q140_Q145_Q150_Q155_Q160` | 5 | `True` (`Z:True`) | `True` ($j\equiv 0$: `True`) | 2281 / 1519 | 12934 / 10621 | 2313.09 | 23586 | 5 |
| `G_Q140_Q145_Q150_Q155` | 5 | `True` (`Z:True`) | `True` ($j\equiv 0$: `True`) | 2280 / 1523 | 12939 / 10653 | 2286.21 | 23625 | 5 |

### 2.2 Silverman Small-Coordinate $\mathrm{PGL}_3(\mathbb{F}_p)$ + CRT + LLL/HNF Cubic Lifts ($r = 4, 5$)
- **$r = 4$ (`Q140, Q145, Q150, Q155`):** Unique `matsolve` frame $M \in \mathrm{GL}_3(\mathbb{F}_p)$ maps `[1:0:0], [0:1:0], [0:0:1], [1:1:1]` to `Q140..Q155`; lifted cubics (both centered mod $p$ and Silverman CRT mod $210p$) are converted to their intrinsic Jacobian Weierstrass models $\tilde{E}_{\mathrm{Jac}}$ via `ellfromeqn` + explicit Nagell birational map + `ellisisom`/`ellchangepoint`.
- **$r = 5$ (`Q140..Q160`):** $M^{-1} Q_{160}$ is shortened in $\mathbb{Z}^3$ via PARI/GP `qflll` to `(169, 168, 168)` bits (`projective_mod_p_ok=True`, matching Minkowski $p^{2/3} \approx 170.7$ bits), and the pure-$\mathbb{Z}$ 5-point cubic is solved via `mathnf` + 5D `qflll` kernel Babai reduction.

| Silverman Lift Variant | $r$ | Exact Cubic $=0$ | Mod-$p$ Match | All $r/r$ On $\tilde{E}_{\mathrm{Jac}}$ | $j \equiv 0 \pmod p$ | Max Cubic Coeff (bits) | $\tilde{E}_{\mathrm{Jac}}$ Max $a_i$ (bits) | Intrinsic $\Delta(\tilde{E}_{\mathrm{Jac}})$ (bits) | Time (ms) |
|:---|---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|
| `PGL3_4pt_centered_Q140_Q155` | 4 | `True` | `True` | `True` | `True` | 256 | 1526 | **3056** (`3055.83`) | 0 |
| `PGL3_4pt_CRT210_Q140_Q155` | 4 | `True` | `True` | `True` | `True` | 263 | 1570 | **3152** (`3151.62`) | 1 |
| `PGL3_5pt_LLL_HNF_Q140_Q160` | 5 | `True` | `True` | `True` | `True` | 416 | 2485 | **4980** (`4979.99`) | 1 |

### 2.3 Exact Canonical Height & Regulator Scaling (`ellheight` / `ellheightmatrix`) & JKSS Obstruction
- **Dependent-lift positive control ($p_{\mathrm{toy}}=163$, $\tilde{P}_2 = 2\tilde{P}_1$):** `h(P1)=2.1237`, `h(P2)=8.4949` ($4\times$ exact), regulator `det(H)=0.00e+00` (`dependence_detected=True`).
- **Toy curve scaling (`y^2 = x^3 + 7`):**
  - $p_{\mathrm{toy}}=163$ ($7.35$ bits, prime order $139$): direct lifts $r=1,2$ give $\log_2|\Delta| = 33.87 \to 36.72$, mean $\hat{h} = 2.86 \to 5.46$; `10` Silverman $r=4$ lifts give $\log_2|\Delta| \approx 61..78$, mean $\hat{h} = 5.842$ on `9/10` independent lifts (and `1/10` torsion hit `h=0` at tiny 7-bit prime $p=163$).
  - $p_{\mathrm{toy}}=991$ ($9.95$ bits, prime order $1009$): `5/5` Silverman $r=4$ lifts are **strictly independent** (`0/5` dependencies), $\log_2|\Delta| \approx 90..100$, mean $\hat{h} = 9.959$.
- **Quantitative JKSS (2000) Obstruction on Real `#140–#160`:** Across independent toy lifts, $\hat{h}(\tilde{P}) / \ln|\Delta| \approx 0.1331$ (median). On real `#140–#160`, even the optimal Silverman $r=4$ small-coordinate lift has **3,056-bit** intrinsic discriminant ($\ln|\Delta| = 2118.1$, projected $\hat{h} \approx 282.0$ nats), and $r=5$ LLL/HNF reaches **4,980 bits** ($\ln|\Delta| = 3451.9$, projected $\hat{h} \approx 459.6$ nats). Evaluating `ellheight` itself requires factoring a 3,056–4,980-bit discriminant (harder than RSA-3072), and the JKSS probability of hitting a rank-deficient dependent lift is $\lesssim 2^{-256}$ per trial — strictly infeasible compared to Kangaroo ($2^{69.9}..2^{79.9}$).

## 3. CM Endomorphism Ring $\mathbb{Z}[\zeta_3]$, Frobenius Splitting & $\ell$-Isogeny Graph ($\ell = 2,3,5,7,11,13$)
- **Exact Frobenius $\pi = a + b\zeta_3 \in \mathbb{Z}[\zeta_3]$:**
  - $t = p + 1 - n = \texttt{432420386565659656852420866390673177327}$ (`129` bits)
  - $a = \texttt{64502973549206556628585045361533709078}$, $b = \texttt{-303414439467246543595250775667605759171}$
  - Verified identities: $2a - b = t$ (`True`), $N(\pi) = a^2 - ab + b^2 = p$ (`True`), $N(\pi - 1) = n$ (`True`), $(a - 1) + b\lambda \equiv 0 \pmod n$ (`True`).
  - **Exact Frobenius-GLV unification:** $-(\pi - 1) = (-(a-1), -b)$ equals the Gauss–Lagrange shortest GLV lattice vector $v_1$ (`match=True`).
  - **Complete conductor factorization $f_\pi = |b|$ (`128` bits, `all_prime=True`):** `3^1*79^1*349^1*2698097^1*1359580455984873519493666411^1` (squarefree! Only these 5 primes have depth-1 descending isogenies over $\mathbb{F}_p$; all other primes have depth `0`).

| $\ell$ | $\left(\frac{-3}{\ell}\right)$ | Volcano Depth $v_\ell(f_\pi)$ | $\Phi_\ell(0,Y)$ Deg | $\Phi_\ell(0,Y) \bmod p$ Splitting | $\Phi_\ell$ $\mathbb{F}_p$-Roots | True $\mathbb{F}_p$ $\ell$-Isogenies | Horizontal ($j'=0$) | Descending ($j'\neq 0$) |
|---:|---:|---:|---:|:---|---:|---:|---:|---:|
| 2 | -1 | 0 | 3 | `1^3` | 1 | **0** | 0 | 0 |
| 3 | 0 | 1 | 4 | `1^1,1^3` | 2 | **4** | 1 | 3 |
| 5 | -1 | 0 | 6 | `2^3` | 0 | **0** | 0 | 0 |
| 7 | +1 | 0 | 8 | `1^2,1^3,1^3` | 3 | **2** | 2 | 0 |
| 11 | -1 | 0 | 12 | `4^3` | 0 | **0** | 0 | 0 |
| 13 | +1 | 0 | 14 | `1^2,4^3` | 1 | **2** | 2 | 0 |

- **Twist-root disambiguation:** Because $j=0$ admits 6 twists over $\mathbb{F}_p$, roots of $\Phi_2(0,Y) = (Y-54000)^3$ and the two non-zero roots of $\Phi_7(0,Y)$ correspond to non-isogenous cubic/sextic twists (not secp256k1); explicit Vélu kernel validation via `ellisogeny` + `ellisogenyapply` confirms exact true $\mathbb{F}_p$-isogeny counts (`0, 4, 0, 2, 0, 2`).
- **Explicit 3-Isogeny Volcano Floor ($j' = -12288000 \bmod p$, CM $D = -27$):** `floor_only_ascends_to_0=True` (`#roots=1` at $j=0$). Every valid $\ell$-isogenous curve preserves `#E'(F_p) == n`, twist cardinality `2p+2-n`, and exact MOV embedding degree `k = (n-1)/6` (`254` bits) (`all_invariant=True`). Pushing $G$ and all 5 real pubkeys `Q140..Q160` onto $E'_3$ via `ellisogenyapply` yields `5/5` points on $E'_3(\mathbb{F}_p)$ of exact prime order $n$ — **zero weak-curve transfer via isogeny**.
- **Smart Anomalous $p$-adic Lift & Weil/GHS Descent Obstructions:**
  - `non_anomalous=True` ($t$ is `129` bits, $n \not\equiv 0 \pmod p$: `True`).
  - Native PARI/GP $\mathbb{Q}_p$ non-canonical lift verification: on anomalous positive control $y^2 = x^3 + 7 \pmod{127}$ (`#E == 127`), BOTH independent Hensel lifts recover $k = 42$ (`both_exact=True`); on `secp256k1`, the identical $\mathbb{Q}_p$ lift fails on known $k=1337$ (`ratio_a_matches_k=False`, `ratio_b_matches_k=False`, `ratio_a_eq_b=False`) and gives lift-dependent noise on `Q140` (`q140_ratio_a_eq_b=False`).
  - **Weil / GHS Descent:** Prime-field extension degree $m = 1$, proper subfields `= 0` $\Rightarrow$ structurally inapplicable.

## 4. Cheon Auxiliary-Input Audit, Algebraic Relations & Exact 2D GLV Voronoi Geometry (`#140–#160`)
- **Complete Proven Prime Factorizations (`isprime` on every factor):**
  - $n - 1$ (`448` divisors): `2^6*3^1*149^1*631^1*107361793816595537^1*174723607534414371449^1*341948486974166000522343609283189^1`
  - $n + 1$ (`64` divisors): `2^1*13^1*83^1*45751^1*509879^1*2300168931843757888934889794142140465088020300168077349902139959^1`
- **Cheon Complexity Thresholds (Hypothetical Oracle $k^d G$ Required — NOT Exposed):**
  - $D_{\mathrm{smooth}} = 18,051,648$ (`2^24.1056`) $\Rightarrow$ Cheon `2^115.9472` ops.
  - $D_{\mathrm{smooth}} \cdot P_{57}$ (`2^80.6809`) $\Rightarrow$ Cheon **`2^87.6596` ops** (strictly worse than `#140–#160` 1D Kangaroo `2^69.9..2^79.9` even IF $k^d G$ were leaked!).
  - Global optimal divisor $d^* \mid (n-1)$ (`2^128.1811`) $\Rightarrow$ `2^65.0028` ops (inapplicable: zero $k^d G$ auxiliary inputs exist).
- **Weil / Tate Pairing & Extended Algebraic Relation Audit (`#140–#160`):**
  - `gcd(n, p - 1) = 1`, small embedding scan $k \le 1000$: `0` found, exact embedding degree $k = (n - 1)/6$ (`254` bits), Weil pairing $e_n(G, Q_b) = 1$ for all 5 keys (cyclic $n$-torsion over $\mathbb{F}_p$).
  - GLV orbit distinct points (`G, Q140..Q160`): `36/36` (`0` collisions).
  - Integer multipliers $Q_j = \pm\psi^r(c Q_i)$ ($c \le 4096$): `0` hits across `245,760` checks.
  - Rational GLV ratios $d Q_j = \pm\psi^r(a Q_i)$ ($1 \le a,d \le 128$): `0` hits across `983,040` checks.
  - Affine consecutive-stride shifts $Q_{b+5} = c Q_b + s G$ ($c \in [16,64], |s| \le 4096$): `0` hits across `1,605,828` checks.

### 4.1 Exact 2D GLV Voronoi Cell Geometry on `[2^(b-1), 2^b)` for `#140–#160`
- **Voronoi Hexagon $\mathcal{V}(\mathcal{L}_{\mathrm{GLV}})$ Exact Invariants:** Exact area $= n$ (`True`), $k_{\mathrm{Voronoi}} = 2^{127.1563}$, $L_2$ covering radius $R_{\mathrm{cover}} = 2^{127.4879}$, bounding box $|k_1| \le 2^{127.3009}$, $|k_2| \le 2^{127.1548}$ (box area $2^{256.4557}$).
- Because $2^{b-1} > k_{\mathrm{Voronoi}}$ for all $b \in \{140,145,150,155,160\}$, **100% of feasible keys** have non-trivial GLV decomposition ($k_2 \neq 0$). Under $(k, 0) \bmod \mathcal{L}_{\mathrm{GLV}}$, $[2^{b-1}, 2^b)$ maps bijectively onto exactly $2^{b-1}$ integer points inside $\mathcal{V}$ distributed across **$M_b$ disjoint horizontal chords** (counted **EXACTLY** via Euclidean `floor_sum` on the Minkowski-sum hexagon and brute-force verified to 0-bit error on `#140` and `#145`).

| Puzzle | Feasible Points in $\mathcal{V}$ | Exact Voronoi Chords $M_b$ | Minkowski Area Est. | Brute-Force Verified | Occupancy $\log_2(N_b/n)$ | Exact $\min|k_2|$ (bits) | Mean $\Delta k_2$ Spacing | 1D SOTA Kangaroo ($\log_2$ Ops) |
|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| #140 | $2^{139}$ | **2,279** | 2,280.94 | `True` | -117.00 | **114** (`min_ok=True`) | $2^{117.00}$ | **69.94** |
| #145 | $2^{144}$ | **72,962** | 72,959.02 | `True` | -112.00 | **111** (`min_ok=True`) | $2^{112.00}$ | **72.44** |
| #150 | $2^{149}$ | **2,334,661** | 2,334,657.53 | exact `floor_sum` | -107.00 | **106** (`min_ok=True`) | $2^{107.00}$ | **74.94** |
| #155 | $2^{154}$ | **74,709,009** | 74,709,009.99 | exact `floor_sum` | -102.00 | **101** (`min_ok=True`) | $2^{102.00}$ | **77.44** |
| #160 | $2^{159}$ | **2,390,688,286** | 2,390,688,288.57 | exact `floor_sum` | -97.00 | **96** (`min_ok=True`) | $2^{97.00}$ | **79.94** |

- **Geometric Conclusion on 2D GLV vs 1D Kangaroo:** Although every key in `#140–#160` has a non-trivial 2D GLV decomposition inside $\mathcal{V}$, the $M_b$ horizontal chords span the full Voronoi width and height (`2^127.3 x 2^127.15`, so a 2D GLV Kangaroo on the bounding box costs `~2^127.3`, worse than 1D Kangaroo `2^69.9..2^79.9`), and the 60° GLV endomorphism $\psi$ rotates horizontal chords off the feasible set $\Phi(I_b)$, leaving **only 180° negation ($-P$, $\sqrt{2}\times$ equivalence)** usable inside bounded intervals.

## 5. Consolidated Cryptanalytic Verdict (`#140–#160`)
- **Xedni Calculus / $\mathbb{Q}$-Lift Obstruction:** Proven concretely on real `#140–#160` points ($\Delta(\tilde{E})$ = `1,527..23,625` bits direct; `3,056` bits Silverman $r=4$; `4,980` bits Silverman $r=5$ LLL+HNF).
- **CM / Isogeny / Smart / Weil / Cheon / Algebraic Relations:** Zero weak-curve transfer across all $\ell \in \{2,3,5,7,11,13\}$ (and all prime factors of conductor $f_\pi$), Smart $p$-adic attack provably blinded, Weil descent impossible ($m=1$), Cheon inapplicable (no $k^d G$ oracle), `0` linear/rational/affine relations found across $> 2.5 \times 10^6$ hypotheses.
- **Remaining Optimal Classical Algorithm:** 1D bounded-interval Pollard's Kangaroo with negation symmetry ($1.36 \cdot 2^{(b-1)/2}$: `2^69.94` ops for `#140` up to `2^79.94` ops for `#160`).
