# PARI/GP Algebraic Elliptic-Curve Cryptanalysis — secp256k1 & Bitcoin Puzzle Challenge

## 1. Execution Provenance
- **Engine:** `GP/PARI CALCULATOR Version 2.19.1 (released) | amd64 running mingw (x86-64/GMP-6.1.2 kernel) 64-bit version | compiled: Nov 14 2026, gcc version 14-posix (GCC) | threading engine: single | (readline not compiled in, extended help enabled)`
- **Binary Path:** `D:\Estudos\Projetos\Ciencia de Dados\BTCPuzzle\tools\pari\gp64.exe`
- **Binary SHA-256:** `1dd6a5a72fb8ecbbabe112281236fb1e19264501040e500109469b6cc07efccd`
- **GP Script:** `D:\Estudos\Projetos\Ciencia de Dados\BTCPuzzle\analysis\pari_scripts\secp256k1_audit.gp`
- **Total PARI/GP Wall Time:** `7447 ms` (dataset batch: `127 ms`)
- **Verified Coverage:** `82/82` private keys (`ellmul(E, G, k_n) == Q_n`), `88/88` public keys on curve & full prime order $n$

## 2. secp256k1 Curve & Quadratic Twist Security
- **Field prime $p$ & group order $n$ prime (`isprime`):** `p=True`, `n=True` (cofactor $h = 1$, immune to Pohlig–Hellman)
- **Order proof (`ellcard(E) == n` & `ellmul(E, G, n) == [0]`):** `ellcard_eq_n=True` (`0 ms` via CM $j=0$), `ellmul_n_g_inf=True`, `g_on_curve=True`
- **Frobenius trace $t = p + 1 - n$:** `432420386565659656852420866390673177327` (`129` bits) — `non_anomalous=True` (immune to Smart/Satoh–Araki/Semaev), `non_supersingular=True`
- **GLV Endomorphism ($j = 0$, CM $D = -3$):** `beta^3=1`: `True`, `lambda^3=1`: `True`, `lambda*G == (beta*Gx, Gy)`: `True` (at most $\sqrt{2}$ / 0.5-bit Pollard speedup)
- **Quadratic Twist $E_{\text{twist}}: y^2 = x^3 - 7$ (`ellcard == 2p + 2 - n`):** `True` (`0 ms`, factored in `0 ms`, all prime: `True`)
  - Exact factorization: `3^2*13^2*3319^1*22639^1*1013176677300131846900870239606035638738100997248092069256697437031^1`
  - Small-subgroup cofactor product: `114286177161` (`36.73` bits)
  - Largest twist prime: `220` bits $\Rightarrow$ twist Pollard-rho security $\approx$ **109.63 bits** (SafeCurves twist-secure)

## 3. Exact Prime Factorizations of $p \pm 1$, $n \pm 1$ & MOV / Frey–Rück Embedding Degree

| Quantity | Bits | Distinct Primes | Largest Prime (bits) | All Prime | Time (ms) | Complete Factorization |
|:---|---:|---:|---:|:---:|---:|:---|
| `p-1` | 256 | 5 | 237 | `True` | 0 | `2^1*3^1*7^1*13441^1*205115282021455665897114700593932402728804164701536103180137503955397371^1` |
| `p+1` | 256 | 4 | 184 | `True` | 356 | `2^4*7322137^1*45422601869677^1*21759506893163426790183529804034058295931507131047955271^1` |
| `n-1` | 256 | 7 | 109 | `True` | 6506 | `2^6*3^1*149^1*631^1*107361793816595537^1*174723607534414371449^1*341948486974166000522343609283189^1` |
| `n+1` | 256 | 6 | 211 | `True` | 1 | `2^1*13^1*83^1*45751^1*509879^1*2300168931843757888934889794142140465088020300168077349902139959^1` |

- **Small embedding-degree scan ($1 \le k \le 1000$):** `found=0` (`no_small_embedding_le_1000=True`)
- **Exact MOV / Frey–Rück embedding degree $k = \operatorname{ord}_n(p)$ (`znorder`):** `19298681539552699237261830834781317975472927379845817397100860523586360249056`
  - Bit length: **254 bits** ($k = (n - 1) / 6$, verified `p^k mod n == 1`: `True` in `0 ms`)
  - **Conclusion:** Pairing-based index calculus (MOV / Frey–Rück) maps into $\mathbb{F}_{p^k}^*$ of degree $\approx 2^{254}$, completely infeasible.

## 4. Exact Semaev Summation Polynomials ($S_2, S_3$) Verified on Real Puzzle Public Keys
- **$S_2(x_1, x_2)$:** `x1 - x2`
- **$S_3(x_1, x_2, x_3)$:** `(x2^2 - 2*x3*x2 + x3^2)*x1^2 + (-2*x3*x2^2 - 2*x3^2*x2 - 28)*x1 + (x3^2*x2^2 - 28*x2 - 28*x3)`
- **Symbolic validation:** symmetric in $(x_1, x_2, x_3)$: `True`, coordinate degrees: `{'x1': 2, 'x2': 2, 'x3': 2}`

| Pair / Operation | Mode | $S_3(x_P,x_Q,x_{P+Q})=0$ | $S_3(x_P,x_Q,x_{P-Q})=0$ | $S_2(x_P,x_{-P})=0$ | Roots in $\mathbb{F}_p$ | Exact Root Match |
|:---|:---:|:---:|:---:|:---:|---:|:---:|
| `Q65+G` | `addition` | `True` | `True` | `True` | 2 | `True` |
| `Q65+Q65` | `doubling` | `True` | `True` | `True` | 1 | `True` |
| `Q70+G` | `addition` | `True` | `True` | `True` | 2 | `True` |
| `Q70+Q70` | `doubling` | `True` | `True` | `True` | 1 | `True` |
| `Q130+G` | `addition` | `True` | `True` | `True` | 2 | `True` |
| `Q130+Q130` | `doubling` | `True` | `True` | `True` | 1 | `True` |
| `Q65+Q70` | `addition` | `True` | `True` | `True` | 2 | `True` |
| `Q65+Q130` | `addition` | `True` | `True` | `True` | 2 | `True` |
| `Q70+Q130` | `addition` | `True` | `True` | `True` | 2 | `True` |
| `Q140+Q145` | `addition` | `True` | `True` | `True` | 2 | `True` |

- **Scalar homomorphism checks (`elladd(Q_a, Q_b) == ellmul(G, k_a + k_b)`):** `Q65+Q70=True`, `Q65+Q130=True`, `Q70+Q130=True`
- **Negative control (`S_3(x(Q_65), x(Q_70), x(Q_130)) != 0`):** `Q65,Q70,Q130: nonzero=True`
- **Index-calculus note:** Over prime field $\mathbb{F}_p$ (extension degree $m=1$), Semaev summation polynomials offer no Weil-descent subfield factor base; solving $S_m$ directly via Gröbner bases remains exponential.

## 5. Featured Verified Keys (#65, #70, #130) — Complete Factorizations & $\mathbb{Z}_n^*$ Order

| Puzzle | `ellmul(G,k)==Q` | $k_n$ LPF (bits) | $\alpha(k_n)$ | $k_n - 1$ LPF (bits) | $k_n + 1$ LPF (bits) | $\operatorname{ord}_n(k_n)$ bits | Index $(n-1)/\operatorname{ord}$ |
|---:|:---:|---:|---:|---:|---:|---:|---:|
| #65 | `True` | 44 | 0.6779 | 20 | 58 | 256 | 1 |
| #70 | `True` | 34 | 0.4787 | 42 | 28 | 256 | 1 |
| #130 | `True` | 73 | 0.5586 | 87 | 55 | 255 | 3 |

## 6. Smoothness ($k_n, k_n \pm 1$) & Multiplicative Subgroups of $\mathbb{Z}_n^*$ Across All 82 Solved Keys
- **Complete prime factorizations proven (`isprime` on every factor of $k_n, k_n-1, k_n+1$):** `True` (`82/82` keys, up to 130 bits)
- **Smoothness ratio $\alpha = \log_2 P^+(m) / \log_2 m$ for puzzles $n \ge 32$ ($N=51$):**
  - Theoretical Golomb–Dickman mean $\lambda$: **0.6243**
  - Observed means: $k_n$: **0.6025** (median `0.5585`, $z = -0.80$, $p = 0.4225$), $k_n - 1$: **0.6671**, $k_n + 1$: **0.6547**
- **$B$-smooth counts ($n \ge 32$, $N=51$):**
  - $k_n$ observed: `{'2^16': 3, '2^20': 10, '2^24': 12, '2^32': 24}` | Dickman $\rho(u)$ expected: `{'2^16': 2.99, '2^20': 7.08, '2^24': 12.13, '2^32': 22.84}` | Poisson upper-tail $p$: `{'2^16': 0.5738, '2^20': 0.1778, '2^24': 0.5534, '2^32': 0.4314}`
  - $k_n - 1$ observed: `{'2^16': 1, '2^20': 7, '2^24': 13, '2^32': 21}`
  - $k_n + 1$ observed: `{'2^16': 0, '2^20': 5, '2^24': 7, '2^32': 22}`
  - Abnormal smoothness detected: `False`
- **Prime private keys ($n \ge 8$, $N=75$):** observed **2** (PNT expected: `3.49`), bits: `[9, 12]`
- **Multiplicative subgroup audit in $\mathbb{Z}_n^*$ ($n \ge 2$, $N=81$):**
  - Keys missing any large prime factor ($P_{57}, P_{68}, P_{109}$) of $n - 1$: **0** (`any_small_subgroup_key=False`)
  - Minimum nontrivial multiplicative order: **247 bits** (Puzzle `#67`)
  - Maximum nontrivial subgroup index $(n-1)/\operatorname{ord}_n(k_n)$: **631** (Puzzle `#67`, strictly divides small factor product `18051648`)

### Smoothest Keys $k_n$ Observed ($n \ge 32$)

| Puzzle | Hex Key | Largest Prime $P^+(k_n)$ | Bits | $\alpha(k_n)$ | Complete Factorization |
|---:|:---|---:|---:|---:|:---|
| #60 | `0xfc07a1825367bbe` | `34537` | 16 | 0.2514 | `2^1*13^1*31^1*71^1*269^1*587^1*3637^1*34537^1` |
| #80 | `0xea1a5c66dcc11b5ad180` | `3247603` | 22 | 0.2708 | `2^7*643^1*2687^1*4909^1*313561^1*3247603^1` |
| #51 | `0x75070a1a009d4` | `22039` | 15 | 0.2836 | `2^2*3^1*7^1*43^1*53^1*197^1*2477^1*22039^1` |
| #110 | `0x35c0d7234df7deb0f20cf7062444` | `570501825841` | 40 | 0.3558 | `2^2*7^1*647^1*1733^1*805153^1*75601117^1*570501825841^1` |
| #49 | `0x174176b015f4d` | `241313` | 18 | 0.3684 | `3^2*5^2*23^1*197^1*1663^1*241313^1` |

### Notable $B$-Smooth Neighbors ($\alpha < 0.25$ or $P^+ \le 2^{20}$, $n \ge 32$)

| Puzzle | Variant | Largest Prime $P^+$ | Bits | $\alpha$ | Factorization |
|---:|:---:|---:|---:|---:|:---|
| #60 | `k` | `34537` | 16 | 0.2514 | `2^1*13^1*31^1*71^1*269^1*587^1*3637^1*34537^1` |
| #51 | `k` | `22039` | 15 | 0.2836 | `2^2*3^1*7^1*43^1*53^1*197^1*2477^1*22039^1` |
| #65 | `k-1` | `697643` | 20 | 0.2999 | `2^1*73^1*1291^1*3301^1*70423^1*697643^1` |
| #56 | `k-1` | `198977` | 18 | 0.3183 | `2^1*7^1*19^1*13477^1*61991^1*198977^1` |
| #59 | `k+1` | `675109` | 20 | 0.3290 | `2^4*3^1*401^1*1069^1*37799^1*675109^1` |
| #51 | `k-1` | `303287` | 19 | 0.3580 | `5^3*1931^1*28123^1*303287^1` |
| #49 | `k` | `241313` | 18 | 0.3684 | `3^2*5^2*23^1*197^1*1663^1*241313^1` |
| #45 | `k` | `88261` | 17 | 0.3718 | `157^1*193^1*7477^1*88261^1` |
| #36 | `k-1` | `9419` | 14 | 0.3739 | `1949^1*2309^1*9419^1` |
| #45 | `k+1` | `121853` | 17 | 0.3824 | `2^1*241^1*307^1*1109^1*121853^1` |
| #41 | `k+1` | `73483` | 17 | 0.4001 | `2^2*877^1*5657^1*73483^1` |
| #43 | `k` | `173933` | 18 | 0.4072 | `5^2*587^1*2903^1*173933^1` |
| #47 | `k+1` | `932177` | 20 | 0.4240 | `13^1*101^1*97771^1*932177^1` |
| #37 | `k-1` | `70163` | 17 | 0.4405 | `2^1*19^2*1979^1*70163^1` |
| #32 | `k` | `22409` | 15 | 0.4584 | `2^1*23^1*3001^1*22409^1` |
| #38 | `k` | `153001` | 18 | 0.4643 | `2^4*60037^1*153001^1` |
| #39 | `k` | `260047` | 18 | 0.4705 | `3^2*138319^1*260047^1` |
| #35 | `k-1` | `156361` | 18 | 0.5041 | `3^1*53^1*809^1*156361^1` |
| #34 | `k` | `138493` | 18 | 0.5065 | `19^1*41^1*131^1*138493^1` |
| #33 | `k` | `107999` | 17 | 0.5108 | `2^3*11^1*751^1*107999^1` |
| #33 | `k+1` | `144427` | 18 | 0.5236 | `3^2*17^2*19^1*144427^1` |
| #32 | `k-1` | `122869` | 17 | 0.5363 | `17^1*1481^1*122869^1` |

## 7. Algebraic Security Verdict
- **secp256k1 Curve Validity:** `True` (prime order $n$, non-anomalous, non-supersingular, verified GLV endomorphism).
- **Twist / Pohlig–Hellman / MOV Immunity:** `twist=True` (220-bit twist prime, ~109.63-bit twist rho), `PH=True`, `MOV=True` (exact embedding degree $k = (n-1)/6$, 254 bits).
- **Dataset Key Integrity & Algebraic Hygiene:** `no_algebraic_key_weakness=True` — all 82 solved private keys match `ellmul(E, G, k_n) == Q_n` in PARI/GP, all 88 exposed pubkeys lie on secp256k1 with full order $n$, zero keys lie in small multiplicative subgroups of $\mathbb{Z}_n^*$, and $k_n, k_n \pm 1$ smoothness follows the random Golomb–Dickman distribution ($\bar{\alpha} \approx 0.6025$ vs $\lambda = 0.6243$).
