# Non-Brute-Force Cryptanalytic & Algebraic Attack Reference

Mathematical specification and calibration rules for every attack family implemented in this workspace against the Bitcoin Puzzle Challenge (#1–#160) on secp256k1.

## 1. Root Cause of the 5-in-5 Solve Pattern

- **Verified dataset facts (`data/puzzles_verified.json`):** `160` puzzles total; `82` verified private keys (#1–#70 contiguous, plus #75–#130 in steps of 5); `88` verified public keys on secp256k1 (adding #135 solved and #140–#160 unsolved).
- **Exact exposure invariant:** Above #70, an on-chain public key is exposed iff $b \ge 75 \land b \equiv 0 \pmod 5$.
- **Complexity collapse:**
  - Unexposed P2PKH address requires hash preimage brute force: $\mathbb{E}[\text{Ops}] = 2^{b-2}$ ($O(N)$).
  - Exposed public key reduces recovery to bounded-interval ECDLP on $[2^{b-1}, 2^b - 1]$ ($N = 2^{b-1}$): Pollard's Kangaroo requires $\mathbb{E}[\text{Ops}] = c \sqrt{N} = c \cdot 2^{(b-1)/2}$ ($c \approx 1.36$ SOTA theoretical, `2.29` median measured in `sota_equiv`).
  - Each $+5$-bit stride multiplies Kangaroo effort by $\sqrt{2^5} = 5.657\times$.
- **Cohort indistinguishability (`stats_audit.py`):** Comparing normalized positions $u_n = (k_n - 2^{n-1}) / 2^{n-1}$ between #75–#130 ($n=12$, mean `0.4648`) and #8–#70 ($n=63$, mean `0.5280`) yields 2-sample KS $D=0.2341, p=0.5618$ and Mann–Whitney $U=431.0, p=0.4480$ (statistically indistinguishable).

## 2. Uniformity, Spectral & Bit-Plane Audits (`analysis/stats_audit.py`)

- **Normalized position $u_n \in [0, 1)$ ($n \ge 8$, $N = 75$):** KS $p = 0.6834$, CvM $p = 0.5093$, decile $\chi^2$ $p = 0.3559$, quartile $\chi^2$ $p = 0.4575$.
- **Sequential & spectral dependence (#8–#70):** Autocorrelation lags 1–10 ($\max |r_k| = 0.2053 < 0.2469$ Bartlett 95% bound), Ljung–Box $Q = 6.88, p = 0.7367$, Wald–Wolfowitz runs $p = 0.8843$, DFT Fisher's $g = 0.1480, p_{\text{upper}} = 0.2538$.
- **Free bits excluding forced MSB = 1 (3,633 bits):** monobit `0.49216` ($p=0.3528$), adjacent transitions `0.49859` ($p=0.8800$), Hamming $\chi^2$ ($df=74$, $p=0.8320$), 24-bit MSB/LSB positional scan against Bonferroni threshold $\alpha / 24 = 0.00208$ (`0` significant offsets), cross-puzzle LSB and shift-1 overlap ($p = 0.4699$, $p = 0.3117$).

## 3. Calibrated Balanced LLL & BKZ-20 Lattices (`algebraic_lattice_audit.py`, `bkz_lattice_audit.py`)

### Balanced Integer-Relation Formulation
Given target integers $(v_0, \dots, v_{d-1})$ and scale weight $W = 2^w$, construct the $d \times (d+1)$ full-rank basis:
$$B = \begin{pmatrix} I_d & W \cdot \mathbf{v} \end{pmatrix}$$
Avoid appending an unused modulus row that artificially inflates $\det(L)$ and masks short combinations.

### Precision & Null Calibration Rules
1. **Arbitrary-precision Gram–Schmidt:** Standard `float64` (53-bit mantissa) suffers catastrophic cancellation on 130-bit keys. Python LLL uses `Decimal` precision `90` (~300 bits) with Lovász $\delta = 0.99$; native C++ BKZ-20 (`tools/lattice/`) uses multiprecision / extended-exponent arithmetic.
2. **Gaussian Heuristic & Matched-Range Monte Carlo Null:** Compare observed shortest vector norm $\|b_0\|_2$ against:
   - $\text{GH}(L) = \sqrt{\frac{d}{2\pi e}} \det(L)^{1/d}$, and
   - $T$ synthetic null trials drawn uniformly in identical intervals $[2^{b_i - 1}, 2^{b_i} - 1]$:
     $$p_{\text{emp}} = \frac{1 + \#\left\{\|b_0^{\text{null}}\|_2 \le \|b_0^{\text{obs}}\|_2\right\}}{T + 1}$$
   Flag an anomaly only if $\|b_0^{\text{obs}}\| / \overline{\|b_0^{\text{null}}\|} < 0.25$ AND $p_{\text{emp}} < 0.01$.
3. **LLL Baseline Results:**
   - #59–#70 normalized positions ($d=12$, scaled by $2^{64}$): $\|b_0\|/\text{GH} = 1.148$ (no short relation).
   - #75–#130 aligned to 130-bit scale ($d=12$): $\|b_0\| / \overline{\|b_0^{\text{null}}\|} = 1.099$, $p_{\text{emp}} = 0.952$.
4. **BKZ-20 Extension (`bkz_lattice_audit.py` + `tools/lattice/`):**
   - Block Korkine–Zolotarev with block size $\beta = 20$ tightens the root Hermite factor from $\gamma_{\text{LLL}} \approx 1.0219$ to $\gamma_{\text{BKZ}-20} \approx 1.0128$, enabling stronger searches in higher dimensions ($d = 12..32$) for hidden integer relations, affine/HNP multiplier biases, and cross-cohort linear dependencies — always calibrated via matched-range null trials.

## 4. Dirichlet-Calibrated Float Quantization & Continued Fractions (`prng_derivation_audit.py`)

- **IEEE-754 `float64` mantissa exhaustion ($b \ge 60$):** Scaling a 53-bit double into $[2^{b-1}, 2^b - 1]$ forces $\ge b - 54$ trailing zero bits (`0/23` matches; mean trailing zeros $\approx 1.0$).
- **Fixed `rand()` denominators ($b \ge 40$):** Direct reconstruction test against $32767$, $2^{31}-1$, and $2^{32}-1$ (`0` hits).
- **Dirichlet Approximation Floor (Mandatory Guard):** By Dirichlet's theorem, *every* real $u \in [0, 1)$ has a convergent $p/q$ with $q \le Q$ and $|u - p/q| \le 1/(qQ) \approx Q^{-2}$. For $Q = 2^{31}-1$, $Q^{-2} \approx 2^{-62}$, so testing arbitrary CF denominators on keys with $b < 65$ guarantees false positives! Restrict CF `limit_denominator(2^31 - 1)` tests strictly to **$b \ge 70$** with tolerance $|u - p/q| \le 2^{-(b-2)}$ (`0` hits observed).

## 5. LCG Hankel Determinants (`prng_derivation_audit.py`)

For any linear congruential generator $k_{n+1} \equiv a k_n + c \pmod M$, first differences $d_n = k_{n+1} - k_n$ satisfy $d_{n+1} \equiv a d_n \pmod M$, forcing all $2 \times 2$ Hankel determinants to vanish modulo $M$:
$$D_n = d_n d_{n+2} - d_{n+1}^2 \equiv 0 \pmod M$$
- **Unmasked recovery:** $M \mid \gcd_n(|D_n|)$ across contiguous #33–#70. Baseline global GCD = `1`.
- **Masked / standard moduli:** Explicit mod-0 checks on LSB-31 bits and canonical moduli ($2^{31}-1$ Park–Miller, $2^{31}$ glibc, $2^{32}$, $2^{48}$ Java): `0` hits across all moduli.

## 6. Berlekamp–Massey over $\mathbb{F}_2$ and $\mathbb{F}_{2^8}$ (`prng_derivation_audit.py`, `finite_field_galois_audit.py`)

- **$\mathbb{F}_2$ Linear Complexity (LFSR / Xorshift / Mersenne Twister):** Random length-$N$ binary sequence has $\mathbb{E}[L(s)] = N/2$.
  - Baseline: 16 LSB bit-planes (#18–#70, $N=53$) mean `26.69` (exp `26.5`); 512-bit concatenated free stream `257` (exp `256`); $32\times 32$ binary matrix rank (#39–#70) `31/32`.
- **$\mathbb{F}_{2^8}$ Linear Complexity (`galois`):** Byte-level Berlekamp–Massey over $\text{GF}(2^8)$ detects byte-oriented LFSRs, CRC/Reed–Solomon recurrences, and word-mixing PRNGs invisible to single-bit-plane $\mathbb{F}_2$ scans (random byte sequence of length $N$ expects $L_{\mathbb{F}_{2^8}} \approx N/2$).

## 7. Semaev Summation Polynomials $S_2, S_3$ (`finite_field_galois_audit.py`)

On secp256k1 ($E: y^2 = x^3 + b$ with $a = 0, b = 7$ over $\mathbb{F}_p$):
- $S_2(x_1, x_2) = x_1 - x_2$ vanishes iff $P_1 \pm P_2 = \mathcal{O}$.
- $S_3(x_1, x_2, x_3)$ simplifies (since $a = 0$) to:
  $$S_3(x_1, x_2, x_3) = (x_1 - x_2)^2 x_3^2 - 2\big(x_1 x_2(x_1 + x_2) + 2b\big) x_3 + \big(x_1^2 x_2^2 - 4b(x_1 + x_2)\big)$$
  and vanishes iff $\exists\,\epsilon_i \in \{\pm 1\}$ with $\epsilon_1 P_1 + \epsilon_2 P_2 + \epsilon_3 P_3 = \mathcal{O}$.
- **Audit scope:** Exact evaluation via `gmpy2`/`sympy` verifies $S_3(x(P), x(Q), x(P+Q)) \equiv 0 \pmod p$ on curve identities and screens exposed puzzle $x$-coordinates for hidden low-degree factor-base decompositions (note: Weil descent index calculus does not apply to prime-field $\mathbb{F}_p$ curves with no proper subfield).

## 8. PARI/GP Curve, Quadratic Twist & MOV Embedding Checks (`pari_algebraic_audit.py`)

Curve parameters:
- $p = 2^{256} - 2^{32} - 977$ (prime), $E/\mathbb{F}_p: y^2 = x^3 + 7$ ($j(E) = 0$, CM discriminant $D = -3$).
- Group order $n = \#E(\mathbb{F}_p) = \text{0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141}$ (prime, cofactor $h = 1$, Frobenius trace $t = p + 1 - n$).

PARI/GP (`tools/pari/`) verifies four curve-level security invariants:
1. **SSSA anomalous check:** $t \neq 1$ ($n \neq p$) $\Rightarrow$ Smart's $p$-adic lift attack impossible.
2. **MOV / Frey–Rück pairing transfer:** Embedding degree $k = \text{ord}_n(p)$ has $\approx 256$-bit prime factors dividing $n-1$, making $\mathbb{F}_{p^k}^\times$ index calculus completely infeasible.
3. **Quadratic twist order:** $n' = p + 1 + t = 2(p + 1) - n$; `factor(n')` audits smooth torsion factors relevant to invalid-curve/twist fault attacks.
4. **Subgroup & Pohlig–Hellman immunity:** Since $n$ is prime, $E(\mathbb{F}_p)$ has no non-trivial proper subgroups.

## 9. GLV Endomorphism Symmetry $\psi(P) = (\beta x, y)$ (`glv_symmetry_analysis.py`)

Because $j(E) = 0$ and $p \equiv n \equiv 1 \pmod 3$, secp256k1 admits the efficiently computable Gallant–Lambert–Vanstone endomorphism $\psi(x, y) = (\beta x \bmod p, y) = \lambda P$:
- $\beta \equiv \text{0x7ae96a2b657c07106e64479eac3434e99cf0497512f58995c1396c28719501ee} \pmod p$ ($\beta^2 + \beta + 1 \equiv 0 \pmod p$).
- $\lambda \equiv \text{0x5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72} \pmod n$ ($\lambda^2 + \lambda + 1 \equiv 0 \pmod n$).
- **6-element automorphism group:** $\mathcal{A} = \{ \pm 1, \pm \psi, \pm \psi^2 \}$ partitions full-group Pollard's Rho into orbits of size 6 ($\sqrt{6} \approx 2.45\times$ speedup).
- **Bounded-interval Kangaroo obstruction:** For a $b$-bit puzzle ($k \in [2^{b-1}, 2^b - 1]$, $b \ll 256$), $\lambda k \bmod n$ and $\lambda^2 k \bmod n$ scatter uniformly across all 256 bits and leave the target interval $[2^{b-1}, 2^b - 1]$. Consequently, **only negation ($-P$, order 2)** preserves the shifted symmetric interval $[-N/2, +N/2]$ around midpoint $M = 2^{b-1} + N/2$, providing the $\sqrt{2}\times$ equivalence-class speedup implemented in `sota_equiv`.
- **Audit checks:** GLV 2D lattice decomposition $k \equiv k_1 + k_2 \lambda \pmod n$ checks solved keys for anomalous short $(k_1, k_2)$ vectors or $\psi$-orbit collisions across puzzles.

## 10. Chained Hash, Seeds, Stream Reuse & Mutual Information (`prng_derivation_audit.py`)

- **Chained recurrences (#15–#69):** `SHA256`, `SHA256d`, `SHA512` (hi/lo), `MD5` over privkey/pubkey/address, plus direct $x(Q_n)$ masking (LSB & MSB): `0` hits.
- **Canonical 2015 seeds:** 20 seed strings × 6 index formats × 5 hash/HMAC variants checked across #20 and #30: `0` hits.
- **Cross-key bitstream reuse:** 24-bit sliding windows across all 82 free bitstrings (`2,023` windows): `0` collisions (expected `0.122`).
- **Nibble entropy & MI:** Shannon entropy `3.9878 / 4.0000` bits ($\chi^2$ $p = 0.4745$); consecutive LSB-nibble MI permutation null (500 shuffles) $p = 0.1437$.
