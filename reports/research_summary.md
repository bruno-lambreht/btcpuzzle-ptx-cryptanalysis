# Consolidated Research Report — Cryptanalysis and Pollard's Kangaroo (RTX 4070)

## 1. Measured RTX 4070 (`sm_89`) Throughput
- **WGSL (`wgpu` DX12, 32-bit emulated):** **136.13 Mops/s** (134,217,728 ops in 0.986 s)
- **Native CUDA PTX (`sm_89` 100%-inline SafeGCD 12×62 + SoA `v2.u64` + L2-resident + anti-4-cycle, 0 spills):** **2,157.71 Mops/s (2.158 Gops/s)** — **15.85× vs WGSL**
- **Median empirical constant `sota_equiv` ($n \ge 48$, $c = \text{Ops}/\sqrt{N}$):** **2.29** (minimum observed: `0.86`)
- **Blind validation (PubKey only → `privkey == ground truth`):** 100% PASSED through **Puzzle #70**

### Verified Real Puzzle Solves
| Puzzle | Backend | Mode | Recovered Key | Time | Mops/s | $c = \text{Ops}/\sqrt{N}$ | DPs |
|---:|:---|:---|:---|---:|---:|---:|---:|
| #36 | `cpu_12t` | `three_kangaroo` | `9de820a7c` | 0.029 s | 32.23 | 5.13 | 28,373 |
| #40 | `cpu_12t` | `three_kangaroo` | `e9ae4933d6` | 0.112 s | 38.99 | 5.88 | 34,071 |
| #36 | `cpu_12t` | `sota_equiv` | `9de820a7c` | 0.017 s | 25.17 | 2.30 | 10,119 |
| #40 | `cpu_12t` | `sota_equiv` | `e9ae4933d6` | 0.020 s | 34.86 | 0.93 | 5,184 |
| #40 | `gpu_wgpu[NVIDIA GeForce RTX 4070 (Dx12)]` | `three_kangaroo` | `e9ae4933d6` | 0.138 s | 30.50 | 5.66 | 57,558 |
| #48 | `gpu_wgpu[NVIDIA GeForce RTX 4070 (Dx12)]` | `three_kangaroo` | `ade6d7ce3b9b` | 0.336 s | 62.49 | 1.77 | 153,549 |
| #56 | `gpu_wgpu[NVIDIA GeForce RTX 4070 (Dx12)]` | `three_kangaroo` | `9d18b63ac4ffdf` | 2.384 s | 137.22 | 1.72 | 312,900 |
| #40 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `three_kangaroo` | `e9ae4933d6` | 0.014 s | 293.49 | 5.66 | 22,141 |
| #48 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `three_kangaroo` | `ade6d7ce3b9b` | 0.045 s | 633.03 | 2.39 | 84,996 |
| #56 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `three_kangaroo` | `9d18b63ac4ffdf` | 0.440 s | 657.01 | 1.52 | 269,865 |
| #40 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `e9ae4933d6` | 0.014 s | 299.50 | 5.66 | 22,689 |
| #48 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `ade6d7ce3b9b` | 0.068 s | 517.15 | 2.98 | 116,408 |
| #52 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `efae164cb9e3c` | 0.086 s | 1,263.18 | 2.29 | 103,605 |
| #56 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `9d18b63ac4ffdf` | 0.138 s | 1,175.68 | 0.86 | 153,890 |
| #60 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `fc07a1825367bbe` | 1.430 s | 1,555.33 | 2.93 | 1,077,885 |
| #64 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `f7051f27b09112d4` | 1.589 s | 1,874.47 | 0.98 | 714,626 |
| #65 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `1a838b13505b26867` | 3.360 s | 1,842.79 | 1.44 | 1,505,417 |
| #70 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `349b84b6431a6c4ef1` | 33.424 s | 1,965.17 | 2.70 | 3,992,983 |

## 2. RTX 4070 Extrapolation — This PTX Engine (`2.16 Gops/s`) vs WGSL (`136 Mops/s`) vs Reference (`2.20 Gops/s`)
| Puzzle | $\sqrt{N}$ | This WGSL (`136 Mops/s`) | This CUDA PTX (`2.16 Gops/s`, $c=1.80$) | Reference (`2.20 Gops/s`, $c=1.36$) |
|---:|---:|---:|---:|---:|
| #48 | $2^{23.5}$ | 217.87 ms | 9.90 ms | 7.33 ms |
| #56 | $2^{27.5}$ | 3.49 s | 158.35 ms | 117.34 ms |
| #60 | $2^{29.5}$ | 13.94 s | 633.38 ms | 469.35 ms |
| #65 | $2^{32.0}$ | 1.31 min | 3.58 s | 2.66 s |
| #70 | $2^{34.5}$ | 7.44 min | 20.27 s | 15.02 s |
| #75 | $2^{37.0}$ | 42.07 min | 1.91 min | 1.42 min |
| #80 | $2^{39.5}$ | 3.97 h | 10.81 min | 8.01 min |
| #90 | $2^{44.5}$ | 5.3 d | 5.77 h | 4.27 h |
| #100 | $2^{49.5}$ | 169.2 d | 7.7 d | 5.7 d |
| #110 | $2^{54.5}$ | 14.8 y | 246.0 d | 182.3 d |
| #120 | $2^{59.5}$ | 474.4 y | 21.6 y | 16.0 y |
| #130 | $2^{64.5}$ | 15,181.6 y | 689.6 y | 511.0 y |
| #135 | $2^{67.0}$ | 85,880.3 y | 3,901.1 y | 2,890.8 y |
| #140 | $2^{69.5}$ | 485,812.6 y | 22,067.9 y | 16,353.0 y |
| #150 | $2^{74.5}$ | 1.55e+07 y | 706,172.1 y | 523,295.4 y |
| #160 | $2^{79.5}$ | 4.97e+08 y | 2.26e+07 y | 1.67e+07 y |

## 3. Cryptanalysis Synthesis — Statistics and LLL (#1–#70 and #75–#130)
- Uniformity $u_n$: KS $p = 0.6834$, CvM $p = 0.5093$ (no deviation).
- Every-5th vs contiguous cohort: 2-sample KS $p = 0.5618$, Mann–Whitney $p = 0.4480$ (indistinguishable).
- Calibrated 300-bit LLL (#75–#130): ratio to Monte Carlo null = `1.099` ($p_{\text{emp}} = 0.952$, no short linear relation).
- Verdict: the every-5th pattern arises solely from deliberate on-chain public-key exposure + Pollard's Kangaroo ($O(2^{(n-1)/2})$).

## 4. Structural PRNG / Seed / Derivation Audit (Zero Brute Force)
- **LCG (2×2 Hankel determinants, #33–#70):** global GCD = `1`, 0 hits mod $2^{31}-1, 2^{31}, 2^{32}, 2^{48}$.
- **$\mathbb{F}_2$ linearity (LFSR/Xorshift/MT):** 16 bit-planes BM mean `26.69` (exp. `26.5`), 512-bit stream = `257` (exp. `256`), 32×32 rank = `31/32`.
- **Hash chaining (SHA256/SHA256d/SHA512/MD5/`x(Q_n)`) & canonical seeds:** `0` chained hits, `0` seed hits.
- **`float64` / `rand()` quantization & continued fractions ($n \ge 70$):** `0` `float64` hits, `0` CF hits above Dirichlet bound.
- **24-bit bitstream reuse (2,023 windows):** `0` cross-key collisions (exp. `0.122`).
- **Nibble entropy & MI:** Shannon = `3.9878 / 4.0000` bits ($\chi^2$ $p = 0.4745$), consecutive LSB-nibble MI permutation $p = 0.1437$.
- **Conclusion:** No algebraic, weak-PRNG, or trivial derivation flaw in the 82 solved keys; exposed-pubkey recovery depends on $O(\sqrt{N})$ group algorithms.
