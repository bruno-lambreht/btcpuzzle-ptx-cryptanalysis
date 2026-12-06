# Pure Algebraic Semaev ($S_3, S_4$) & Gröbner Basis Cryptanalysis of Unsolved Bitcoin Puzzles #140–#160

- **Generated (UTC):** `2026-12-06T21:53:10.784724+00:00`
- **Scope:** Strictly unsolved exposed `secp256k1` pubkeys `#140, #145, #150, #155, #160` (zero solved keys touched).
- **Engines:** `GP/PARI CALCULATOR Version 2.19.1 (released) | amd64 running mingw (x86-64/GMP-6.1.2 kernel) 64-bit version | compiled: Nov 14 2026, gcc version 14-posix (GCC) | threading engine: single | (readline not compiled in, extended help enabled)` (`SHA-256: 1dd6a5a72fb8ecbb…`), SymPy `1.14.0`.

## 1. Exact Symbolic Semaev Summation Polynomials $S_3$ and $S_4$ (`secp256k1`: $y^2 = x^3 + 7$)

Derived $S_4(x_1, x_2, x_3, x_4) = \operatorname{Res}_z(S_3(x_1, x_2, z), S_3(x_3, x_4, z))$ independently in PARI/GP (`polresultant`) and SymPy (`sympy.resultant`), with exact bit-for-bit equality across all `191` monomials (`SHA-256: 106ad21b58d80ceb…`).

| Polynomial | Partial Degrees | Total Degree | Monomials | Content | Max $|c|$ | Full Symmetry | Irreducible over $\mathbb{Q}$ | PARI/GP Time | SymPy Time |
|---|---|---:|---:|---:|---:|---|---|---:|---:|
| $S_3(x_1, x_2, x_3)$ | `[2, 2, 2]` | `4` | `9` | `1` | `28` | `6/6` ($\mathfrak{S}_3$) | Yes | `0 ms` | `43.4 ms` |
| $S_4(x_1, x_2, x_3, x_4)$ | `[4, 4, 4, 4]` | `12` | `191` | `1` | `43904` | `24/24` ($\mathfrak{S}_4$) | `True` | `0.1 ms` (10 ms / 100) | `199.211 ms` |
| $S_4(e_1, e_2, e_3; x_4)$ | `[4, 4, 4]` | `4` | `35` | `1` | — | $\mathfrak{S}_3$-reduced | Yes | — | `54.227 ms` |

### $S_4$ Exact Verification on Real Unsolved Pubkeys `#140, #145, #150, #155, #160`

| Test Quadruple | Expected $S_4 \equiv 0 \pmod p$ | Observed $S_4 \equiv 0 \pmod p$ | Pass | Residual (hex / prefix) | Time |
|---|---|---|---|---|---:|
| `Q140_Q145_Q150_negSum` | `True` | `True` | `True` | 0 | `1 ms` |
| `Q145_Q150_Q155_negSum` | `True` | `True` | `True` | 0 | `0 ms` |
| `Q150_Q155_Q160_negSum` | `True` | `True` | `True` | 0 | `0 ms` |
| `Q140_G_2G_negQ140p3G` | `True` | `True` | `True` | 0 | `0 ms` |
| `Q160_G_2G_negQ160p3G` | `True` | `True` | `True` | 0 | `0 ms` |
| `NEGCTRL_Q140_Q145_Q150_perturbedG` | `False` | `False` | `True` | `0x61d3cfd2d031dea80df9…` | `0 ms` |

- **Direct linear-relation screens on real unsolved pubkeys:** `0/5` $\binom{5}{4}$ quadruples vanish on $S_4$ (`251–256`-bit residuals); `0/10` $\binom{5}{3}$ triples vanish on $S_3$ (`254–256`-bit residuals). Zero $\pm 1$-coefficient 3-term or 4-term linear relations exist among $k_{140}, k_{145}, k_{150}, k_{155}, k_{160}$.

## 2. Direct PARI/GP $S_3$ Factor-Base Decomposition Scan ($x_1 \in [1, 20000]$) on `#140–#160`

- Valid `secp256k1` factor-base $x$-coordinates in `[1, 20000]`: **`9,919`** (built in `6 ms`).
- Per puzzle: `9,919` exact quadratics solved via `polrootsmod` $\implies$ **`19,838`** exact algebraic 2-point decompositions $Q_b = \pm P_1 \pm P_2$ tested (`99,190` total across `#140–#160`).
- Random expectation for smallest $x_2$: $256 - \log_2(19838) = \mathbf{241.724}$ bits.

| Puzzle | Roots Tested | Full FB Hits ($x_2 \le 20000$) | Best $x_1$ | Min $x_2$ Bits | $\Delta$ vs $241.72$ | Order-Stat $p$-value | Group Eq Verified | Wall Time |
|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `#140` | `19,838` | `0` | `4157` | `241` | `-0.72` | `0.4231` | `True` (`+P1+P2`) | `293 ms` |
| `#145` | `19,838` | `0` | `10516` | `242` | `+0.28` | `0.5073` | `True` (`+P1+P2`) | `295 ms` |
| `#150` | `19,838` | `0` | `12698` | `244` | `+2.28` | `0.9184` | `True` (`+P1+P2`) | `296 ms` |
| `#155` | `19,838` | `0` | `14082` | `239` | `-2.72` | `0.0815` | `True` (`-P1+P2`) | `290 ms` |
| `#160` | `19,838` | `0` | `5466` | `244` | `+2.28` | `0.9357` | `True` (`+P1+P2`) | `290 ms` |

- **Statistical Verdict:** `0` full factor-base hits; minimum order-statistic $p = 0.0815$ (Bonferroni-adjusted $p = 0.4077$), Fisher combined $\chi^2 = 8.39$ ($p = 0.5904$). **Zero anomalous small-$x$ algebraic decomposition** detected across `#140–#160`.

## 3. End-to-End Pure Semaev $S_3$ Index Calculus ECDLP Solves on Toy `secp256k1`-Form Curves ($y^2 = x^3 + 7 \bmod p_k$)

Zero brute force and zero Kangaroo: secret $k \in [2^{b-1}, 2^b - 1]$ recovered strictly from $S_3$ factor-base decompositions $a_r G + b_r Q = \pm P_{i_r} \pm P_{j_r}$ ($x(P) \le B$, with both $G, Q \notin \mathcal{F}$) + exact `matker` linear algebra mod prime order $n_k$.

| Curve Bits | Prime $p_k$ | Prime Order $n_k$ | FB Bound $B$ | $|\mathcal{F}|$ | Rels $M$ | Trials | $S_3$ Evals ($/p_k$) | Matrix Rank / Ker | Support | Secret $k$ | Recovered $k$ | $kG=Q$ | Total Time (Rel / LA) |
|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| `14` | `16879` | `17107` | `160` | `82` | `97` | `208` | `11,533` (`0.68x`) | `72 / 25` (`25/25` agree) | `5` | `12743` | `12743` | `True` | `22 ms` (`21`/`1`) |
| `17` | `131251` | `130579` | `320` | `159` | `174` | `510` | `61,140` (`0.47x`) | `138 / 36` (`36/36` agree) | `3` | `95413` | `95413` | `True` | `100 ms` (`94`/`5`) |
| `20` | `1048783` | `1050337` | `520` | `263` | `278` | `2166` | `522,367` (`0.50x`) | `219 / 59` (`59/59` agree) | `4` | `719351` | `719351` | `True` | `827 ms` (`812`/`15`) |

- **Empirical prime-field scaling confirmation:** Across $2^{14}, 2^{17}, 2^{20}$, $S_3$ quadratic evaluations scale strictly as $\Theta(p_k)$ (`0.68x`, `0.47x`, `0.50x` of $p_k$ — matching the theoretical $p_k / 4$ floor up to relation surplus and unordered-pair factor), confirming why direct prime-field $S_3$ index calculus is asymptotically $O(p)$, strictly worse than $O(\sqrt{p})$ Pollard's Rho/Kangaroo.

## 4. SymPy `grevlex` Gröbner Basis Degree-of-Regularity ($d_{\text{reg}}$) Benchmarks

| System Family | Field | Vars / Eqs | Input Degrees | Basis Size | Max Basis Deg | Affine Dim / Reg | Measured $d_{\text{reg}}^{\text{hom}}$ | Semi-Reg / Mac Bound | Wall Time |
|---|---|---|---:|---:|---:|---|---:|---:|---:|
| Biv $S_3$ + FB $h(x)$ ($s=3$) | `GF(16879)` | `2 / 3` | `[4, 3, 3]` | `2` | `2` | `2 / 2` | `4` | `4` | `3.69 ms` |
| Biv $S_3$ + FB $h(x)$ ($s=4$) | `GF(16879)` | `2 / 3` | `[4, 4, 4]` | `2` | `2` | `2 / 2` | `5` | `5` | `5.066 ms` |
| Biv $S_3$ + FB $h(x)$ ($s=5$) | `GF(16879)` | `2 / 3` | `[4, 5, 5]` | `2` | `2` | `2 / 2` | `6` | `6` | `7.893 ms` |
| Biv $S_3$ + FB $h(x)$ ($s=6$) | `GF(16879)` | `2 / 3` | `[4, 6, 6]` | `2` | `2` | `2 / 2` | `7` | `7` | `11.924 ms` |
| Biv $S_3$ + FB $h(x)$ ($s=8$) | `GF(16879)` | `2 / 3` | `[4, 8, 8]` | `2` | `2` | `2 / 2` | `9` | `9` | `20.261 ms` |
| Bool $S_3$ ($w=2$ bits) | `GF(16879)` | `4 / 5` | `[4, 2^4]` | `4` | `2` | `2 / 2` | `4` | `4` (`+0` syzygy) | `23.087 ms` |
| Bool $S_3$ ($w=3$ bits) | `GF(16879)` | `6 / 7` | `[4, 2^6]` | `6` | `2` | `2 / 2` | `6` | `5` (`+1` syzygy) | `823.923 ms` |
| Triv $S_4$ + FB $h(x)$ ($s=3$) | `GF(16879)` | `3 / 4` | `[12, 3, 3, 3]` | `3` | `3` | `6 / 4` | `7` | `7` | `64.522 ms` |
| Triv $S_4$ + FB $h(x)$ ($s=4$) | `GF(16879)` | `3 / 4` | `[12, 4, 4, 4]` | `3` | `3` | `6 / 4` | `10` | `10` | `385.493 ms` |
| `weil_restriction_S3_raw_x1_x2` | `GF(101^2)` | `2 / 2` | `[4, 4]` | `4` | `4` | `8 / 4` (Bézout `16`) | `∞ (proj. defect)` | `7` | `2.207 ms` |
| `weil_restriction_S3_sym_e1_e2` | `GF(101^2)` | `2 / 2` | `[2, 2]` | `3` | `3` | `4 / 3` (Bézout `4`) | `3` | `3` | `0.75 ms` |
| `weil_restriction_S4_sym_e1_e2_e3` | `GF(101^3)` | `3 / 3` | `[4, 4, 4]` | `17` | `10` | `64 / 10` (Bézout `64`) | `10` | `10` | `697.597 ms` |

### Structural Algebraic Findings from SymPy `grevlex` Benchmarks

1. **Exact prime-field linear $d_{\text{reg}}$ growth:** For direct factor-base vanishing polynomials $h(x_i) = \prod_{v \in \mathcal{F}} (x_i - v)$, $d_{\text{reg}}(S_3) = s + 1$ ($s \ge 3$) and $d_{\text{reg}}(S_4) = 3s - 2$ ($s \le 4$), $2s + 2$ ($s \ge 5$) — strictly linear in $|\mathcal{F}|$. Both toy instances algebraically recovered the exact decompositions `{1, 3}` (2 ordered roots) and `{1, 3, 4}` (all 6 permutations verified).
2. **Boolean bounded-bit syzygy inflation:** On $S_3(\sum 2^j u_j, \sum 2^j v_j, x_R)$ with $w = 3$ ($n = 6$ Boolean vars), the degenerate bidegree-(2,2) top form $X_1^2 X_2^2$ introduces syzygies mod $\langle u_j^2, v_j^2 \rangle$ that inflate $d_{\text{reg}}$ from semi-regular `5` up to **`6`**, making prime-field bit-encoded Gröbner solving *harder* than generic semi-regularity.
3. **Extension-field Weil restriction & symmetric degree collapse:** Raw $S_3(x_1, x_2; x_R)$ over $\mathbb{F}_{101^2}$ suffers a projective Bézout defect at infinity (`affine_dim = 8 < 16`, `hom_d_reg = ∞`) from $x_1^2 x_2^2$. Elementary symmetric reduction eliminates that defect and hits exact regular-sequence regularity: $S_3(e_1, e_2)$ over $\mathbb{F}_{101^2}$ yields `d_reg = 3`, `affine_dim = 4` (`0.75 ms`), and $S_4(e_1, e_2, e_3)$ over $\mathbb{F}_{101^3}$ drops total degree `12 -> 4` with exact Macaulay `d_reg = 10`, `affine_dim = 64 = 4^3` (`17` basis polynomials, `697.597 ms`) — demonstrating why F4/F5 operates over composite extension fields $\mathbb{F}_{q^m}$ yet **collapses over prime-field `secp256k1` ($\mathbb{F}_p$, $d = 1$)**.

## 5. Exact Macaulay Matrix & F4/F5 Complexity Extrapolation for `#140–#160` vs Pollard's Kangaroo ($1.36 \cdot 2^{(b-1)/2}$)

| Puzzle | Kangaroo SOTA ($1.36 \cdot 2^{(b-1)/2}$) | Direct Prime $S_3$ Scan ($p/4$) | Prime Bool $S_3$ F4/F5 (1 rel, $\omega=2.3716$) | Prime Bool $S_4$ F4/F5 (1 rel, $\omega=2.3716$) | Hypothetical Weil $S_4$ ($\mathbb{F}_{q^3}$, 256-bit) | Hypothetical Weil $S_5$ ($\mathbb{F}_{q^4}$, 256-bit) | Prime $S_4$ F4/F5 Slowdown vs Kangaroo |
|---:|---:|---:|---:|---:|---:|---:|---:|
| `#140` | `2^69.94` (`1.135e+21`) | `2^254.00` | `2^605.5` | `2^611.1` | `2^140.8` | `2^121.0` | **`2^541.1×`** |
| `#145` | `2^72.44` (`6.422e+21`) | `2^254.00` | `2^605.5` | `2^611.1` | `2^140.8` | `2^121.0` | **`2^538.6×`** |
| `#150` | `2^74.94` (`3.633e+22`) | `2^254.00` | `2^605.5` | `2^611.1` | `2^140.8` | `2^121.0` | **`2^536.1×`** |
| `#155` | `2^77.44` (`2.055e+23`) | `2^254.00` | `2^605.5` | `2^611.1` | `2^140.8` | `2^121.0` | **`2^533.6×`** |
| `#160` | `2^79.94` (`1.163e+24`) | `2^254.00` | `2^605.5` | `2^611.1` | `2^140.8` | `2^121.0` | **`2^531.1×`** |

### Key Complexity & Crossover Conclusions

- **No bounded-interval advantage for index calculus:** Because $x(k_b G)$ is uniform across all 256 bits of $\mathbb{F}_p$ regardless of $b \in [140, 160]$, Semaev index calculus pays the full 256-bit prime-field penalty, while Pollard's Kangaroo directly exploits $k_b \in [2^{b-1}, 2^b - 1]$ (`2^69.94` to `2^79.94` ops).
- **Prime-field `secp256k1` F4/F5 barrier:** Without a proper subfield, Boolean bounded-bit $S_3$ ($N=256, d_{\text{reg}} \ge 130$) and $S_4$ ($N=258, d_{\text{reg}} \ge 135$) require Boolean Macaulay matrices with `2^255.3`–`2^257.7` columns, pushing a *single* F4/F5 relation solve to **`2^605.5`–`2^611.1` field ops** (`2^531.1×` to `2^541.1×` slower than Kangaroo on `#140–#160`).
- **Even an impossible Weil-descent ceiling loses on `#140–#160`:** Even if `secp256k1` were defined over a composite 256-bit extension field $\mathbb{F}_{q^4}$, rebalanced $S_5$ Weil-descent index calculus costs `2^121.0` ops (`2^41.0×` to `2^51.0×` slower than Kangaroo). Even shrinking the curve field itself to $2^b$ over $\mathbb{F}_{q^4}$, crossover against $1.36 \cdot 2^{(b-1)/2}$ Kangaroo occurs only at **`b ≈ 186.2 bits`** ($\omega = 2.3716$) or **`b ≈ 212.9 bits`** ($\omega = 2.8074$) — strictly above `#160`.
