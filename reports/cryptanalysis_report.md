# Statistical and Cryptanalytic Audit — Bitcoin Puzzle Challenge

## 1. Dataset Cryptographic Integrity
- **Total puzzles:** 160
- **Verified private keys (secp256k1 + Hash160 + Base58Check):** 82 (#1–#70 and every 5th from #75 to #130)
- **Verified on-curve public keys:** 88 (includes solved #135 without public private key and unsolved #140–#160)
- **Exact exposure rule above #70 (`bits >= 75` and `bits % 5 == 0`):** `True` (`[75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135, 140, 145, 150, 155, 160]`)

## 2. Uniformity Tests on Normalized Position $u_n = (k_n - 2^{n-1}) / 2^{n-1}$
- Sample ($n \ge 8$): **75** keys
- Observed mean: **0.5179** (expected: `0.5000`) | Variance: **0.0708** (expected: `0.0833`)
- Kolmogorov–Smirnov: $D = 0.0806$, **$p = 0.6834$**
- Cramér–von Mises: $T = 0.1169$, **$p = 0.5093$**
- Chi-squared (deciles): $\chi^2 = 9.93$, **$p = 0.3559$** | Counts: `[5, 6, 7, 9, 10, 4, 14, 7, 6, 7]`
- Chi-squared (quartiles): $\chi^2 = 2.60$, **$p = 0.4575$** | Counts: `[14, 23, 21, 17]`

## 3. Cohort Comparison: Every-5th (#75–#130) vs Contiguous (#8–#70)
- Contiguous ($n = 63$): mean = **0.5280**
- Every-5th ($n = 12$): mean = **0.4648**
- 2-sample KS: $D = 0.2341$, **$p = 0.5618$**
- Mann–Whitney U: $U = 431.0$, **$p = 0.4480$**
- **Conclusion:** Every-5th cohort is statistically indistinguishable (`distinguishable = False`).

## 4. Sequential and Spectral Dependence (#8–#70)
- Max $|r_k|$ (lags 1–10): **0.2053** (Bartlett 95% bound: `±0.2469`)
- Ljung–Box (10 lags): $Q = 6.88$, **$p = 0.7367$**
- Runs test (median 0.5): observed = **33** (expected = `32.4`), $z = 0.15$, **$p = 0.8843$**
- DFT spectrum (Fisher $g$): $g = 0.1480$, $p_{\text{upper}} = 0.2538$

## 5. Bit-Level Audit (Excluding Forced MSB = 1)
- Total free bits analyzed: **3,633**
- Fraction of `1`s (monobit): **0.49216** ($p = 0.3528$)
- Adjacent bit transition rate (`0↔1`): **0.49859** ($p = 0.8800$)
- Aggregate Hamming weight: $\chi^2 = 62.30$ ($df = 74$), **$p = 0.8320$**
- Bit-position bias (24-bit window, Bonferroni threshold `0.00208`): min MSB $p$ = **0.0021** (offset `-9`, `23/73` ones, `sig = False`), min LSB $p$ = **0.0712** (bit `2`, `48/79` ones, `sig = False`)
- Cross-key overlap ($k_n$ vs $k_{n+1}$): LSB-aligned = **0.4923** ($p = 0.4699$); shift-1 (`k_{n+1} >> 1`) = **0.5107** ($p = 0.3117$)

## 6. Algebraic Cryptanalysis and Lattice Reduction (300-bit Exact LLL)
- **Short linear relations (#59–#70, dim 12):** min norm / Gaussian heuristic = **1.148** (`anomalous = False`)
- **Calibrated linear relations (#75–#130 aligned to 130 bits, dim 12):** min norm / Monte Carlo null mean = **1.099** ($p_{\text{emp}} = 0.952$, `anomalous = False`)
- **Adjacent GCDs > 100:** `[{'pair': [51, 52], 'gcd': 212}]`
- **Naive SHA-256(index):** `0` matches

## 7. Recovery Cost Baseline — RTX 4070 (Kangaroo 2.2 Gops/s vs P2PKH 0.6 Gkeys/s)
- Cost multiplier per +5 bits in Kangaroo: **$\sqrt{2^5} = 5.657\times$**

| Bits | Status | Exposed PubKey | $\log_2(\text{BF})$ | $\log_2(\text{Kangaroo})$ | RTX 4070 Kangaroo | RTX 4070 Brute Force |
|---:|:---:|:---:|---:|---:|---:|---:|
| #30 | Solved | Yes | 28 | 14.94 | 0.01 ms | 447.39 ms |
| #40 | Solved | Yes | 38 | 19.94 | 0.46 ms | 7.64 min |
| #50 | Solved | Yes | 48 | 24.94 | 14.67 ms | 5.4 d |
| #65 | Solved | Yes | 63 | 32.44 | 2.66 s | 487.1 y |
| #70 | Solved | Yes | 68 | 34.94 | 15.02 s | 15,587.8 y |
| #71 | Unsolved | No | 69 | 35.44 | N/A (PubKey hidden) | 31,175.6 y |
| #75 | Solved | Yes | 73 | 37.44 | 1.42 min | 498,809.2 y |
| #80 | Solved | Yes | 78 | 39.94 | 8.01 min | 1.60e+07 y |
| #90 | Solved | Yes | 88 | 44.94 | 4.27 h | 1.63e+10 y |
| #100 | Solved | Yes | 98 | 49.94 | 5.7 d | 1.67e+13 y |
| #110 | Solved | Yes | 108 | 54.94 | 182.3 d | 1.71e+16 y |
| #120 | Solved | Yes | 118 | 59.94 | 16.0 y | 1.76e+19 y |
| #130 | Solved | Yes | 128 | 64.94 | 511.0 y | 1.80e+22 y |
| #135 | Solved | Yes | 133 | 67.44 | 2,890.8 y | 5.75e+23 y |
| #140 | Unsolved | Yes | 138 | 69.94 | 16,353.0 y | 1.84e+25 y |
| #145 | Unsolved | Yes | 143 | 72.44 | 92,506.4 y | 5.89e+26 y |
| #150 | Unsolved | Yes | 148 | 74.94 | 523,295.4 y | 1.88e+28 y |
| #160 | Unsolved | Yes | 158 | 79.94 | 1.67e+07 y | 1.93e+31 y |

## 8. Technical Verdict
- **No statistical bias, bit correlation, shared mask, or short linear/modular relation (calibrated LLL)** was found across the 82 solved keys.
- The data is consistent with CSPRNG / HMAC-SHA512 derivation (e.g., BIP32 masked to $[2^{n-1}, 2^n - 1]$).
- The every-5th pattern is strictly a consequence of deliberate on-chain public-key exposure, reducing P2PKH hash search $O(2^{n-1})$ to bounded ECDLP $O(2^{(n-1)/2})$ via Pollard's Kangaroo.
