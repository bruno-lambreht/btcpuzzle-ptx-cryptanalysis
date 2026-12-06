# Relatório Consolidado — Criptoanálise + Pollard's Kangaroo SOTA (RTX 4070)

## 1. Throughput Medido na RTX 4070 (`sm_89`)
- **WGSL (`wgpu` DX12, 32-bit emulado):** **136.13 Mops/s** (134,217,728 ops em 0.986 s)
- **Native CUDA PTX (`sm_89` 100%-inline SafeGCD 12×62 + SoA `v2.u64` + L2-resident + anti-4-ciclo, 0 spills):** **2157.71 Mops/s (2.158 Gops/s)** — **15.85× vs WGSL**
- **Constante empírica mediana `sota_equiv` ($n \ge 48$, $c = \text{Ops}/\sqrt{N}$):** **2.29** (mín. observado: `0.86`)
- **Validação cega (apenas PubKey → privkey == ground truth):** 100% PASSED até o **Puzzle #70**

### Resultados por Puzzle Real Resolvido
| Puzzle | Backend | Modo | Chave Recuperada | Tempo | Mops/s | $c = \text{Ops}/\sqrt{N}$ | DPs |
|---:|:---|:---|:---|---:|---:|---:|---:|
| #36 | `cpu_12t` | `three_kangaroo` | `9de820a7c` | 0.029 s | 32.23 | 5.13 | 28373 |
| #40 | `cpu_12t` | `three_kangaroo` | `e9ae4933d6` | 0.112 s | 38.99 | 5.88 | 34071 |
| #36 | `cpu_12t` | `sota_equiv` | `9de820a7c` | 0.017 s | 25.17 | 2.30 | 10119 |
| #40 | `cpu_12t` | `sota_equiv` | `e9ae4933d6` | 0.020 s | 34.86 | 0.93 | 5184 |
| #40 | `gpu_wgpu[NVIDIA GeForce RTX 4070 (Dx12)]` | `three_kangaroo` | `e9ae4933d6` | 0.138 s | 30.50 | 5.66 | 57558 |
| #48 | `gpu_wgpu[NVIDIA GeForce RTX 4070 (Dx12)]` | `three_kangaroo` | `ade6d7ce3b9b` | 0.336 s | 62.49 | 1.77 | 153549 |
| #56 | `gpu_wgpu[NVIDIA GeForce RTX 4070 (Dx12)]` | `three_kangaroo` | `9d18b63ac4ffdf` | 2.384 s | 137.22 | 1.72 | 312900 |
| #40 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `three_kangaroo` | `e9ae4933d6` | 0.014 s | 293.49 | 5.66 | 22141 |
| #48 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `three_kangaroo` | `ade6d7ce3b9b` | 0.045 s | 633.03 | 2.39 | 84996 |
| #56 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `three_kangaroo` | `9d18b63ac4ffdf` | 0.440 s | 657.01 | 1.52 | 269865 |
| #40 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `e9ae4933d6` | 0.014 s | 299.50 | 5.66 | 22689 |
| #48 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `ade6d7ce3b9b` | 0.068 s | 517.15 | 2.98 | 116408 |
| #52 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `efae164cb9e3c` | 0.086 s | 1263.18 | 2.29 | 103605 |
| #56 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `9d18b63ac4ffdf` | 0.138 s | 1175.68 | 0.86 | 153890 |
| #60 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `fc07a1825367bbe` | 1.430 s | 1555.33 | 2.93 | 1077885 |
| #64 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `f7051f27b09112d4` | 1.589 s | 1874.47 | 0.98 | 714626 |
| #65 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `1a838b13505b26867` | 3.360 s | 1842.79 | 1.44 | 1505417 |
| #70 | `cuda_ptx_soa[NVIDIA GeForce RTX 4070]` | `sota_equiv` | `349b84b6431a6c4ef1` | 33.424 s | 1965.17 | 2.70 | 3992983 |

## 2. Extrapolação na RTX 4070 — Este Engine PTX (`2.16 Gops/s`) vs WGSL (`136 Mops/s`) vs Limite SOTA (`2.20 Gops/s`)
| Puzzle | $\sqrt{N}$ | Este WGSL (`136 Mops/s`) | Este CUDA PTX (`2.16 Gops/s`, $c=1.80$) | Limite SOTA (`2.20 Gops/s`, $c=1.36$) |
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

## 3. Síntese Criptanalítica — Estatística & Reticulados LLL (#1–#70 e #75–#130)
- Uniformidade $u_n$: KS $p = 0.6834$, CvM $p = 0.5093$ (sem desvio).
- Coorte 5 em 5 vs contígua: KS 2-amostras $p = 0.5618$, Mann–Whitney $p = 0.4480$ (indistinguível).
- Reticulado LLL calibrado (300-bit precision, #75–#130): razão para nulo = `1.099` ($p_{\text{emp}} = 0.952$, sem relação curta).
- Veredito: padrão 5 em 5 advém exclusivamente da exposição deliberada das chaves públicas on-chain + Pollard's Kangaroo ($O(2^{(n-1)/2})$).

## 4. Auditoria Estrutural de PRNG / Seed / Derivação Determinística (Zero Força Bruta)
- **LCG (Determinantes de Hankel 2×2, #33–#70):** GCD global = `1`, 0 hits em $2^{31}-1, 2^{31}, 2^{32}, 2^{48}$.
- **Linearidade $\mathbb{F}_2$ (LFSR/Xorshift/MT):** Berlekamp–Massey 16 bit-planes média `26.69` (esp. `26.5`), stream 512-bit = `257` (esp. `256`), posto matriz 32×32 = `31/32`.
- **Recorrências encadeadas (SHA256/SHA256d/SHA512/MD5/`x(Q_n)`) & seeds canônicas:** `0` hits encadeados, `0` hits de seed.
- **Quantização `float64` / `rand()` & frações contínuas ($n \ge 70$):** `0` hits `float64`, `0` hits CF acima do limite de Dirichlet.
- **Reuso de bitstream 24-bit (2,023 janelas):** `0` colisões entre chaves (esp. `0.122`).
- **Entropia de nibbles & MI:** Shannon = `3.9878 / 4.0000` bits ($\chi^2$ $p = 0.4745$), MI LSB consecutivo permutação $p = 0.1437$.
- **Conclusão:** Nenhuma falha algébrica, de PRNG fraco ou derivação trivial nas 82 chaves; recuperação em chaves expostas depende de algoritmos de grupo $O(\sqrt{N})$.
