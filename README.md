# btcpuzzle-ptx-cryptanalysis

Rust 2024 · CUDA PTX `sm_89` · C++17 · Python 3.11+ · MIT OR Apache-2.0

Inline Ada Lovelace (`sm_89`) CUDA PTX engines for secp256k1 Pollard's Kangaroo, `btcpuzzle.info` `tw-v3` Shared Kangaroo (Puzzle #140), and Bitcoin Puzzle #71 P2PKH scanning, compiled and JIT-loaded directly from Rust via `nvcuda.dll` with no `nvcc` or MSVC toolchain. Includes async `btcpuzzle.info` pool workers (solo range + shared `#140` DP submission), multi-GPU range splitting, a native C++17 BKZ-20 lattice reducer, a 14–32 bit `secp256k1`-isomorphic hypothesis lab, and twelve reproducible cryptanalysis and PTX engineering reports on the Bitcoin Puzzle Challenge (#1–#160).

## Components

- **Kangaroo PTX (`kangaroo_rs/src/ptx_gen.rs`, `src/c_bench.rs`)** — secp256k1 bounded-interval ECDLP solver using warp-uniform early-exit Bernstein–Yang SafeGCD (`k ∈ {9,10,11,12}`), history-free `sota-v2` look-ahead (`undoes`), Sidon-filtered jump tables, and Virtual 2× `±J` jump expansion (`512` jumps in 20 KB smem / `1,024` in 40 KB smem, `112 regs · 0 spills`).
- **`tw-v3` Shared Kangaroo PTX (`kangaroo_rs/src/tw_v3_ptx.rs`, `src/tw_v3.rs`)** — bit-exact `btcpuzzle.info` negation-map engine for Puzzle #140: 512 server jumps in 40 KB dynamic shared memory, history-free look-ahead 2-cycle avoidance (`undoes`), 160-bit signed distances, Brent cycle checkpoints, CPU `verify_dp` + `verify_audit` self-check, single-DMA GPU scatter reseed, and atomic `BPKC3` checkpointing (`140 regs · 0 spills`).
- **Split-Kernel Puzzle #71 PTX (`kangaroo_rs/src/p71_ptx.rs`, `src/p71_cuda.rs`)** — contiguous `C ± i·G` dual-key scanner splitting SafeGCD (`104 regs`) and SHA-256 + RIPEMD-160 + 2-stage 64-bit Bloom (`118 regs · 0 spills`, 5 blocks/SM) for 1–16 simultaneous target/PoW addresses with multi-GPU `--device 0|0,1|all` partitioning.
- **Async Pool Workers (`pool/pool_client.py`, `pool/kangaroo_pool_client.py`)** — async `httpx` clients for `btcpuzzle.info` solo range scanning (`GET/PUT /puzzle/{bits}/range`, `HashedProofKey`), `#140` shared Kangaroo DP streaming (`GET /params`, `GET /job`, `POST /dp`), generic JSON REST pools, and a non-overlapping local range ledger.
- **Lattice and algebra stack (`tools/lattice/`, `analysis/`)** — standalone C++17 LLL/DeepLLL/BKZ-20 binary with 640-bit `FloatMP` and unimodularity verification, plus PARI/GP 2.19, `gmpy2`, `sympy`, and `galois` audit scripts.

## Architecture

```mermaid
flowchart LR
    Solo["pool_client.py (#71)"] -->|"p71-range JSON"| Rust["kangaroo_rs"]
    Shared["kangaroo_pool_client.py (#140)"] <-->|"tw-v3-serve JSONL"| Rust
    Solo <--> Ledger["Local ledger"]
    Shared <--> Ckpt["BPKC3 checkpoint + journal"]
    Rust -->|"inline sm_89 PTX"| Driver["nvcuda.dll"]

    PARI["PARI/GP 2.19"] --> Reports["reports/ (12 audits)"]
    BKZ["C++17 bkz_engine"] --> Reports
    Py["gmpy2 · sympy · galois"] --> Reports
```

## RTX 4070 Benchmarks

All measurements were taken on a single NVIDIA GeForce RTX 4070 (`sm_89`, 46 SMs, 36 MB L2) at `P0` boost clocks.

### Kernel throughput

| Engine | Workload | Backend | Registers / spills | Throughput | vs CPU |
|:---|:---|:---|:---|---:|---:|
| `kangaroo_cpu` | EC add (Montgomery batch) | Rust `rayon` (12 threads) | — | 38.99&nbsp;Mops/s | 1.0× |
| `kangaroo_gpu` | EC add (32-bit limbs) | `wgpu` WGSL (DX12) | — | 136.13&nbsp;Mops/s | 3.5× |
| `tw_v3_cuda` | `#140` `tw-v3` (512 jumps, 40 KB smem) | Inline PTX `sm_89` | `140 regs · 0 spills` | 2,212.27&nbsp;Mops/s | 56.7× |
| `kangaroo_cuda` (`sota-v2`) | EC add (`P ~ -P`, Virtual `±J` 512 jumps, 20 KB) | Inline PTX `sm_89` | `112 regs · 0 spills` | 2,321.00&nbsp;Mops/s | 59.5× |
| `kangaroo_cuda` (early-exit) | EC add (`P ~ -P`, SafeGCD `k ∈ {9..12}`) | Inline PTX `sm_89` | `114 regs · 0 spills` | 2,347.06&nbsp;Mops/s | 60.2× |
| `p71_cuda` (split) | EC + SHA-256 + RIPEMD-160 + Bloom | Inline PTX `sm_89` | `104 / 118 regs · 0 spills` | 2,300.25&nbsp;Mkeys/s | — |

### Verified blind runs and live pool tests

Every puzzle solve below received only the target public key (Kangaroo) or Base58Check address (`p71`), with recovered keys verified locally against `k·G` and ground truth.

| Puzzle | Mode | Key (hex) | Time (s) | Rate | Details |
|---:|:---|:---|---:|---:|:---|
| #24 | `p71-solve` (address) | `dc2a04` | 0.003 | 1.80&nbsp;Gkeys/s | 4-target PoW: 4/4 in 0.005s (1.90&nbsp;Gkeys/s) |
| #32 | `p71-solve` (address) | `b862a62e` | 0.286 | 2.05&nbsp;Gkeys/s | WIF `KwDi…MYTd` |
| #38 | `btcpuzzle_info` live solo | — | 1.914 | 2.25&nbsp;Gkeys/s | Range `3C` (7 targets), 6/6 PoW `isSuccess: true` |
| #56 | `solve cuda sota` (pubkey) | `9d18b63ac4ffdf` | 0.138 | 1.18&nbsp;Gops/s | $c = 0.86$, `dp=10` |
| #60 | `solve cuda sota` (pubkey) | `fc07a1825367bbe` | 1.430 | 1.56&nbsp;Gops/s | $c = 2.93$, `dp=11` |
| #64 | `solve cuda sota-v2` (pubkey) | `f7051f27b09112d4` | 1.861 | 1.94&nbsp;Gops/s | $c = 1.19$, Virtual `±J` 512 jumps |
| #65 | `solve cuda sota-v2` (pubkey) | `1a838b13505b26867` | 1.334 | 2.01&nbsp;Gops/s | $c = 0.62$, Virtual `±J` 512 jumps |
| #70 | `solve cuda sota-v2` (pubkey) | `349b84b6431a6c4ef1` | 16.947 | 2.16&nbsp;Gops/s | $c = 1.51$, 36.6B ops, `dp=14` |
| #71 | `p71-scan` / `local_ledger` | — | 10.030 | 2.27&nbsp;Gkeys/s | 22.76B keys scanned; $2^{45}$ chunk in ~4.3h |
| #140 | `btcpuzzle_info` live `tw-v3` | — | 45.710 | 1.94&nbsp;Gops/s | 88.5B ops (`2.21` peak), 4/4 DPs accepted (`0` invalid/dup), 0.14s `BPKC3` resume |

### PTX design notes

- **Warp-uniform early-exit SafeGCD** exits at $k \in \{9,10,11,12\}$ via `activemask.b32` + `vote.sync.all.pred`, reaching 89.6% of the zero-memory ALU roofline (`2.347 / 2.618 Gops/s`) while keeping Montgomery prefix buffers inside the 36 MB L2 cache.
- **Split-kernel Puzzle #71 pipeline** separates SafeGCD (`p71_pass1_safegcd`, 104 regs) from hashing (`p71_pass2_hash`, 118 regs, 0 spills), increasing occupancy to 5 blocks/SM (`blk=230, M=64`) and scaling across GPUs via `--device 0|0,1|all`.
- **120-byte hot SoA `tw-v3` state** packs `(ahead, frozen, d_neg, neg_e, quiet)` into a single 4-byte `u32` and isolates `checks`, `anchor`, and `last_audit` into cold buffers untouched on 99.6% of steps, fitting 282,624 kangaroos in 32.3 MB of L2 alongside 40 KB dynamic shared memory for 512 server jumps.
- **Specialized single-block hashing** maps 33-byte pubkey SHA-256 and 32-byte RIPEMD-160 onto `shf.r.wrap.b32`, `prmt.b32`, and `lop3.b32`, folds 50% of zero/constant padding words at codegen time, and skips the final 3 RIPEMD-160 rounds whenever `h0` misses the 2-stage 64-bit Bloom filter.
- **Anti-2/4-cycle state** packs `(last_j, last2_j)` into `meta` bits `16..31` for solo SOTA walks and implements history-free `tw-v3` look-ahead (`undoes`) + Brent cycle checkpoints for shared `#140` walks.

## Cryptanalysis Summary

All 160 challenge records were verified independently (`secp256k1`, SHA-256, RIPEMD-160, Base58Check). The every-5th solved pattern (#75–#135) is explained solely by on-chain public-key exposure reducing the problem from $O(N)$ to $O(\sqrt{N})$. No statistical, PRNG, finite-field, lattice, or algebraic shortcut was found in either the 82 solved keys or the five unsolved exposed targets (#140–#160).

| Audit | Key result | Report |
|:---|:---|:---|
| Statistical + 300-bit LLL (82 keys) | KS $p = 0.6834$; 5-step vs contiguous $p = 0.5618$; LLL $p_{\text{emp}} = 0.952$ | [cryptanalysis_report.md](reports/cryptanalysis_report.md) |
| PRNG, seed, and stream reuse | Hankel GCD = 1; 0 hash/seed recurrences; 0 24-bit window collisions | [prng_derivation_report.md](reports/prng_derivation_report.md) |
| C++17 BKZ-20 (`d = 40..82`) | $\delta_0 \approx 1.012$ at $d = 82$; unimodular; HNP and linear $p \in [0.188, 0.923]$ | [bkz_lattice_report.md](reports/bkz_lattice_report.md) |
| PARI/GP curve, twist, and MOV | $p\pm1$, $n\pm1$, twist factored; `ord_n(p) = (n-1)/6` (254b); twist 109.6b | [pari_algebraic_report.md](reports/pari_algebraic_report.md) |
| `gmpy2` + `sympy` + `galois` | BM $\mathbb{F}_2$ `1815/1816.5`, $\mathbb{F}_{2^8}$ `206/205.5`; $\psi_2\text{–}\psi_4$ 9/9; rank `48/48` | [galois_algebraic_report.md](reports/galois_algebraic_report.md) |
| GLV endomorphism & multi-target | 2-fold 1.52×; 6-fold escapes 1D interval (0/30); $M = 16$ batch gives 3.48× | [glv_symmetry_report.md](reports/glv_symmetry_report.md) |
| Semaev $S_3/S_4$ + Gröbner (#140–#160) | Pure IC solves 14–20b curves (`22–827ms`); 99k #140–#160 roots $p = 0.59$; F4/F5 $2^{605}$ | [semaev_groebner_140_160.md](reports/semaev_groebner_140_160.md) |
| Coppersmith-BKZ + BSGS (#140–#160) | Planted $p_{256}$ root recovered; $\alpha_{\max} = 0.113$ (Newton $1/6$ vs $0.50$); 688M BSGS = 0 | [coppersmith_bkz_140_160.md](reports/coppersmith_bkz_140_160.md) |
| Xedni lifts, isogenies, Cheon (#140–#160) | Real $\tilde{E}/\mathbb{Q}$ lifts hit 3056–4980b $\Delta$; $\ell \le 13$ isogenies preserve $n$; 2.83M checks = 0 | [xedni_group_attack_140_160.md](reports/xedni_group_attack_140_160.md) |
| 14–32b Hypothesis Lab (Exp A / B / C) | 100% planted controls; $S_3$ sumset collapse ($\alpha = 0.505$); BKZ zero-leak `0/25` ($4.70\times\text{GH}$); Shared-Tame $\Theta(\sqrt{M})$ (`432/432`, $R^2 = 0.9996$) | [hypothesis_lab_report.md](reports/hypothesis_lab_report.md) |
| Kangaroo $c$ & `sota-v2` PTX engineering | `112 regs · 0 spills`; Virtual `±J` 512 jumps `2.32 Gops/s` (20 KB); $R=250$ $c = 1.37$; `#70` in `16.95 s`; 2D GLV 6-fold `1.663×` ($p = 1.5\times 10^{-5}$) | [constant_c_optimization_report.md](reports/constant_c_optimization_report.md) |
| Consolidated summary | Extrapolations through #160 and 6/6 stack health check | [research_summary.md](reports/research_summary.md) |

Portuguese originals of the initial statistical, PRNG, and consolidated reports are preserved in [reports-pt-br/](reports-pt-br/).

## Quickstart

### Requirements

- NVIDIA RTX 40xx (`sm_89`) with standard NVIDIA driver (`nvcuda.dll`); `nvcc` is not required
- Rust (`cargo`, edition 2024) and Python 3.11+ with `uv`
- Optional for algebraic audits: `PARI/GP` (`tools/pari/gp64.exe`) and GCC / WinLibs MinGW64 (`g++` with `-lquadmath -fopenmp`)

### Setup and verification

```powershell
Copy-Item .env.example .env
uv sync
uv run python -m analysis.fetch_dataset
uv run python -m analysis.verify_algebra_stack
```

### Build and run GPU engines

```powershell
Set-Location kangaroo_rs
cargo test --release

.\target\release\kangaroo_rs.exe devices
.\target\release\kangaroo_rs.exe benchmark
.\target\release\kangaroo_rs.exe ptx-tune
.\target\release\kangaroo_rs.exe p71-tune
.\target\release\kangaroo_rs.exe tw-v3-bench
.\target\release\kangaroo_rs.exe tw-v3-cycle-tune
.\target\release\kangaroo_rs.exe c-bench 44 100
.\target\release\kangaroo_rs.exe c-ab 44 250
.\target\release\kangaroo_rs.exe glv-2d-bench 80

.\target\release\kangaroo_rs.exe solve 70 cuda sota-v2
.\target\release\kangaroo_rs.exe p71-solve 32
.\target\release\kangaroo_rs.exe p71-scan 10
```

### Pool workers and local ledger

```powershell
# Offline E2E test (generic_rest + btcpuzzle_info + real GPU PoW + anti-leak check)
uv run python -m pool.mock_pool_server

# Live test on btcpuzzle.info puzzle #38 (set POOL_USER_TOKEN and POOL_WORKER_NAME in .env)
uv run python -m pool.pool_client --provider btcpuzzle_info --bits 38 --max-ranges 1

# Continuous Puzzle #71 worker on btcpuzzle.info (supports multi-GPU via --device 0,1 or all)
uv run python -m pool.pool_client --provider btcpuzzle_info --bits 71 --device all --max-ranges 0

# Continuous Puzzle #140 tw-v3 Shared Kangaroo worker on btcpuzzle.info (BPKC3 checkpoint + DP journal)
uv run python -m pool.kangaroo_pool_client --bits 140 --device 0

# Solo non-overlapping local ledger (persisted in data/scanned_ranges_p71.json)
uv run python -m pool.pool_client --provider local_ledger --chunk-bits 34 --max-ranges 0
```

### C++17 BKZ-20 build and algebraic audits

```powershell
g++ -O3 -march=native -std=c++17 -fopenmp -static tools\lattice\main.cpp -lquadmath -o tools\lattice\bkz_engine.exe

uv run python -m analysis.run_audit
uv run python -m analysis.prng_derivation_audit
uv run python -m analysis.bkz_lattice_audit
uv run python -m analysis.pari_algebraic_audit
uv run python -m analysis.finite_field_galois_audit
uv run python -m analysis.glv_symmetry_analysis
uv run python -m analysis.semaev_groebner_140_160
uv run python -m analysis.coppersmith_bkz_140_160
uv run python -m analysis.xedni_group_attack_140_160
uv run python -m analysis.hypothesis_lab
uv run python -m analysis.summarize_benchmark
```

> [!CAUTION]
> Never broadcast a Puzzle #71 or #72+ sweep transaction to the public mempool. Exposing the public key before confirmation allows mempool bots to recover the private key via Pollard's Kangaroo and RBF-replace the transaction. Sign offline and submit directly to a mining pool via **MARA Slipstream**. In `pool/pool_client.py`, only proof-of-work hashes (`HashedProofKey`) are transmitted; any recovered target private key is written only to local disk (`reports/p71_found_key.txt`, gitignored).

## Repository Layout

```text
btcpuzzle-ptx-cryptanalysis/
├── kangaroo_rs/src/     # Rust + WGSL + inline sm_89 PTX engines (ptx_gen.rs, p71_ptx.rs, tw_v3_ptx.rs, c_bench.rs)
├── pool/                # Async pool clients (#71 solo + #140 tw-v3 shared + local_ledger) & E2E harness
├── tools/lattice/       # C++17 BigInt + 640-bit FloatMP LLL/DeepLLL/BKZ-20 reducer
├── analysis/            # Dataset verifier, PARI/GP scripts, hypothesis lab, and algebraic cryptanalysis modules
├── reports/             # 12 verified English audit and benchmark reports (.md + .json)
├── reports-pt-br/       # Portuguese (PT-BR) originals of the initial reports
├── .agents/skills/      # Local Antigravity skill (ecdlp-cryptanalysis)
├── .env.example         # Environment variable template
├── LICENSE-MIT
└── LICENSE-APACHE
```

## License

Dual-licensed under [MIT](LICENSE-MIT) or [Apache-2.0](LICENSE-APACHE), at your option.
