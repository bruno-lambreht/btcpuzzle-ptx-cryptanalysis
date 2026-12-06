# Finite-Field, Multiprecision & Symbolic Algebraic Cryptanalysis Audit

- **Python:** `3.14.9` | **`gmpy2`:** `2.3.2` | **`sympy`:** `1.14.0` | **`galois`:** `0.4.12`
- **Dataset:** `82` verified private keys (`#1..#70`, `#75..#130` step 5) & `88` verified secp256k1 public keys
- **Total Runtime:** `20.07 s` (`gmpy2`: `0.181 s`, `sympy`: `0.377 s`, `galois`: `19.506 s`)

## 1. Multiprecision Number Theory (`gmpy2` C-GMP)
### 1.1 Primality & $B$-Smoothness (`k_n` and `k_{n+1} - 2*k_n`)
- **Verified keys `k_n` (all 82):** `4` primes vs PNT $\text{li}$ expectation `6.226` (asymptotic `6.252`, exact Poisson–Binomial $p = 0.4145$). Prime puzzles: `[2, 3, 9, 12]`.
- **Verified keys `k_n` ($n \ge 8$, 75 keys):** `2` primes vs PNT $\text{li}$ `3.486` ($p = 0.6248$).
- **Doubling residuals $|k_{n+1} - 2k_n|$ (#1–#69, 69 pairs; `+`/`-`/`0` = `39/30/0`):** `8` primes vs PNT `6.164` ($p = 0.5120$).
- **$B$-smoothness ($n \ge 32$, `51` keys):** $10^3$-smooth=`0` (Dickman `0.166`), $10^4$-smooth=`0` (Dickman `1.179`), $10^6$-smooth=`10` (Dickman `7.001`, Poisson–Binomial $p = 0.2554$); mean $10^6$-smooth bit fraction = `0.4049` (max `1.0000`); prime cofactor count after stripping $p \le 10^6$ = `30`.
- **Residual $B$-smoothness ($n \ge 32$, `38` residuals):** $10^3$-smooth=`0` (Dickman `0.303`), $10^4$-smooth=`1` (Dickman `1.654`), $10^6$-smooth=`5` (Dickman `8.047`, $p = 0.2509$); mean $10^6$-smooth bit fraction = `0.3905`.

### 1.2 Exact Pairwise GCD Matrices (82×82 Keys & 81×81 Differences)
- **Key pairs (`3321` pairs):** global GCD = `1`, coprime fraction = `0.56007` (theoretical $6/\pi^2 = 0.60793$), `gcd > 100`: `33`, `gcd > 1000`: `2`, max GCD = `2142` (`#47` vs `#100`).
- **All `3321` pairwise diffs $|k_i - k_j|$:** global GCD = `1` (contiguous `#1..#70`: `1`, 5-step `#75..#130`: `1`), max $\gcd(|k_i-k_j|, n) = 1$, max $\gcd(|k_i-k_j|, p) = 1$, prime diffs = `101` vs PNT `110.12`.
- **Consecutive-diff 81×81 GCD matrix (`3240` pairs):** coprime fraction = `0.67870`, `gcd > 1000`: `1`, max GCD = `2188` (`52->53` vs `63->64`).

### 1.3 Quadratic Residuosity / Jacobi Symbols
| Series | Count | `+1` (QR) | `-1` (NQR) | `0` | QR Frac | Binomial $p$ | Lag-1 Match | Lag-1 $p$ |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| $(k_n \mid p)$ (82 keys) | 82 | 42 | 40 | 0 | 0.5122 | 0.9122 | 0.5802 | 0.1821 |
| $(k_n \mid n)$ (82 keys) | 82 | 42 | 40 | 0 | 0.5122 | 0.9122 | 0.4198 | 0.1821 |
| $(x(Q_n) \mid p)$ (82 solved) | 82 | 38 | 44 | 0 | 0.4634 | 0.5811 | 0.4938 | 1.0000 |
| $(x(Q_n) \mid p)$ (all 88 pubkeys) | 88 | 42 | 46 | 0 | 0.4773 | 0.7493 | 0.4828 | 0.8304 |

## 2. Symbolic Curve Algebra (`sympy`)
### 2.1 Semaev 3rd Summation Polynomial $S_3(x_1, x_2, x_3)$ via Resultant Elimination
- **Exact derived polynomial (`y^2 = x^3 + 7`):** `x1**2*x2**2 - 2*x1**2*x2*x3 + x1**2*x3**2 - 2*x1*x2**2*x3 - 2*x1*x2*x3**2 - 28*x1 + x2**2*x3**2 - 28*x2 - 28*x3`
- **Properties:** total degree `4` (deg 2 per variable, `9` terms), direct & secant resultants identical = `True`, full $S_3$-symmetry = `True`.
- **Verified pubkey evaluations (`#65`, `#70`, `#130` — shifts, half-bit splits, cross-sums):** `9/9` identically `0 (mod p)` (`all_positive_evaluations_zero = True`); negative control $(Q_{65}, Q_{70}, Q_{130})$ nonzero = `True`.

### 2.2 secp256k1 Division Polynomials ($\psi_2, \psi_3, \psi_4$)
- $\psi_2 = 2*y$ | $\psi_2^2(x) = 4*x**3 + 28$ | $\phi_2(x) = x**4 - 56*x$
- $\psi_3 = 3*x**4 + 84*x = 3*x*(x**3 + 28)$ (deg $\phi_3 = 9$, deg $\psi_3^2 = 8$)
- $\psi_4 = 4*x**6*y + 560*x**3*y - 1568*y = 4*y*(x**6 + 140*x**3 - 392)$ (deg $\phi_4 = 16$, deg $\psi_4^2 = 15$)
- **Symbolic doubling identity verified:** `True` | **Numeric $x(mQ_b) \equiv \phi_m/\psi_m^2 \pmod p$ ($m \in \{2,3,4\}$, `#65/#70/#130`):** `9/9` PASSED.

### 2.3 GLV Endomorphism ($\beta^2 + \beta + 1 \equiv 0 \pmod p$, $\lambda^2 + \lambda + 1 \equiv 0 \pmod n$)
- **Symbolic curve invariance mod $\langle \beta^2 + \beta + 1 \rangle$:** `True`
- $\beta =$ `0x7ae96a2b657c07106e64479eac3434e99cf0497512f58995c1396c28719501ee` (`cyclotomic_mod_p = True`)
- $\lambda =$ `0x5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72` (`cyclotomic_mod_n = True`)
- **Puzzle point verification $\phi(Q_b) = \lambda Q_b$ & $\phi^2(Q_b) = \lambda^2 Q_b$ (`#65`, `#70`, `#130`):** `all_passed = True` | **Cross-key GLV orbit collisions (82 keys):** `0`.

## 3. Exact Finite-Field Algebra (`galois` over $\mathbb{F}_2$, $\mathbb{F}_{2^8}$, $\mathbb{F}_{2^{16}}$)
### 3.1 Berlekamp–Massey & Characteristic Polynomial Factorization in $\mathbb{F}_2[x]$
- **Full 82-key free-bit stream (`3633` bits):** linear complexity $L = 1815$ vs expected $N/2 = 1816.5$ (Rueppel $z = -1.456$).
- **Short-period LFSR scan ($1 \le T \le 256$ on full poly):** `0` exact period hits; max $\deg \gcd(C(x), x^T - 1) = 5$ (at $T = 31$).
- **Prefix 1024-bit poly factorization (deg `511`):** `6` irreducible factors with degrees `[1, 44, 44, 86, 94, 238]` (max deg `238`).
- **High-key suffix 512-bit poly factorization (deg `256`):** `4` irreducible factors with degrees `[1, 5, 13, 234]` (max deg `234`).
- **16 LSB bit-planes (`#18..#70`, len `53`):** mean $L = 26.69$ (expected `26.5`), range `[24, 29]`, irreducible count = `1/16`.

### 3.2 $\mathbb{F}_{2^8}$ Byte Stream & $\mathbb{F}_{2^8} / \mathbb{F}_{2^{16}}$ Low-Degree Algebraic Relations
- **`GF(2^8)` free-byte stream (`#17..#130`, `411` bytes):** $L = 206$ vs expected `205.5`; factorization in $\mathbb{F}_{2^8}[x]$: `6` factors, degrees `[3, 3, 4, 7, 56, 133]`.
- **`GF(2^8)` raw-byte stream (`477` bytes):** $L = 239$ vs expected `238.5`.
- **`GF(2^8)` per-lane BM (lanes 0..3):** lane 0: `27/27.0`, lane 1: `27/27.0`, lane 2: `23/23.0`, lane 3: `19/19.0`.
- **`GF(2^8)` low-degree transitions ($d \in \{1,2,3,4,6,8\}$):** `0` exact relations; max out-of-sample matches = `0`; Möbius rank = `4/4`, order-2 affine rank = `4/4`.
- **`GF(2^{16})` per-lane BM (lanes 0..1):** lane 0: `27/26.5`, lane 1: `19/18.5`.
- **`GF(2^{16})` low-degree transitions ($d \in \{1,2,3,4,5,8\}$):** `0` exact relations; max out-of-sample matches = `0`; Möbius rank = `4/4`, order-2 affine rank = `4/4`.

### 3.3 Exact $\mathbb{F}_2$ Matrix Rank (`galois.GF(2)` + `np.linalg.matrix_rank`)
- Theoretical random binary square matrix probabilities ($M \in \{32, 48\}$): $P(M) \approx 0.2888$, $P(M-1) \approx 0.5776$, $P(M-2) \approx 0.1283$, $P(\le M-3) \approx 0.0053$.

| Matrix Block | Shape | Exact $\mathbb{F}_2$ Rank | Deficit |
|:---|---:|---:|---:|
| LSB-aligned keys `#39..#70` | 32×32 | **31** | 1 |
| MSB-free-aligned keys `#39..#70` | 32×32 | **32** | 0 |
| Free-bit stream block #0 | 32×32 | **31** | 1 |
| Free-bit stream block #1 | 32×32 | **29** | 3 |
| Free-bit stream block #2 | 32×32 | **32** | 0 |
| High-key cohort `#49..#130` free bits | 48×48 | **48** | 0 |
| Full free-bit stream prefix | 48×48 | **48** | 0 |
| Full free-bit stream suffix | 48×48 | **47** | 1 |
| LSB-aligned all keys $n \ge 49$ | 34×48 | **34** | 0 |

## 4. Cryptanalytic Verdict
- **No finite-field, LFSR, smoothness, GCD, Jacobi, GLV-orbit, or low-degree polynomial vulnerability exists across the 82 verified Bitcoin Puzzle keys.**
- Primality, pairwise coprimality ($\approx 6/\pi^2$), $B$-smoothness, Jacobi residuosity, Berlekamp–Massey complexity ($L \approx N/2$ over $\mathbb{F}_2, \mathbb{F}_{2^8}, \mathbb{F}_{2^{16}}$), characteristic polynomial factorization, and exact 32×32 / 48×48 $\mathbb{F}_2$ ranks all match an ideal CSPRNG.
- Symbolic Semaev $S_3$, division polynomials $\psi_2,\psi_3,\psi_4$, and the GLV endomorphism verify secp256k1's exact algebraic structure; over prime field $\mathbb{F}_p$, Semaev index calculus does not outperform Pollard's Kangaroo $O(\sqrt{N})$, and GLV maps bounded keys out of $[2^{n-1}, 2^n-1]$.
