# Structural PRNG, Seed, and Derivation Audit — Bitcoin Puzzle Challenge

## 1. Algebraic LCG Attack (2×2 Hankel Determinants, #33–#70)
- Global GCD of Hankel determinants ($d_n d_{n+2} - d_{n+1}^2$): `1`
- Zeros mod $2^{31}$ in low bits: `0` | Standard moduli (`glibc`, `Park-Miller`, `Java 2^48`): `{'2^31-1_park_miller': 0, '2^31_glibc': 0, '2^32': 0, '2^48_java': 0}`
- **LCG detected:** `False`

## 2. Linearity over $\mathbb{F}_2$ (LFSR / Xorshift / Mersenne Twister)
- Per-bit-plane Berlekamp–Massey (16 planes, length 53, expected `26.5`): mean = **26.69**, min = **24**
- Contiguous bitstream Berlekamp–Massey (512 free bits, expected `256`): **257**
- Binary $32 \times 32$ matrix rank over $\mathbb{F}_2$ (#39–#70): **31 / 32**
- **$\mathbb{F}_2$ linear anomaly:** `False`

## 3. Hash Chaining ($k_{n+1} = \text{mask}(H(\text{state}_n))$) and 2015 Canonical Seeds
- Direct recurrences (`SHA256`, `SHA256d`, `SHA512`, `MD5` over privkey/pubkey/address/x-coord): `0` hits
- Canonical 2015 seeds (`HMAC-SHA512`/`SHA256` across 6 index formats): `0` hits

## 4. IEEE-754 `float64` (53-bit) Quantization and `rand()` Continued Fractions (Dirichlet-Calibrated)
- Keys $n \ge 60$ with $\ge 6$ extra `float64` trailing zeros: `0 / 23` (mean trailing zeros = `1.304`, expected `1.0`)
- Fixed `rand()` denominators (`32767`, `2^31-1`, `2^32-1`) on $n \ge 40$: `{'msvc_rand_32767': 0, 'posix_rand_2^31-1': 0, 'u32_2^32-1': 0}`
- Continued fractions $q < 2^{31}$ on $n \ge 70$ (strictly above Dirichlet bound $2^{-62}$): `0 / 13`
- **Float / `rand()` quantization detected:** `False`

## 5. Bitstream Reuse / Sliding Substrings (24-bit Windows Across 82 Keys)
- Windows scanned: **2,023** | Expected random collisions: `0.122` | Observed: **0**
- **Stream reuse detected:** `False`

## 6. Shannon Entropy and Non-Linear Mutual Information (Nibbles)
- Shannon entropy (878 free nibbles, max `4.0000`): **3.9878 bits** ($\chi^2 = 14.683$, $p = 0.4745$)
- Mutual information between adjacent keys ($I(k_n; k_{n+1})$ LSB nibble): **2.0076 bits** (permuted null mean = `1.9225`, $p = 0.1437$)

## 7. Structural Verdict
- All six weak-generator families (LCG, LFSR/Xorshift/MT, direct hash/pubkey chaining, `float64`/`rand31` quantization, 24-bit bitstream reuse, and non-linear nibble MI) are ruled out without brute force.
- Results match the creator's description of masked CSPRNG / BIP32 / HMAC-SHA512 derivation.
