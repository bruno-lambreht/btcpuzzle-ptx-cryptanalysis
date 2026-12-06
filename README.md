<div align="center">

# BTCPuzzle — Cryptanalysis Lab & Zero-`nvcc` CUDA PTX (`sm_89`) Engines

**SOTA secp256k1 Pollard's Kangaroo (`2.16 Gops/s`) • Puzzle #71 P2PKH Engine (`2.32 Gkeys/s`) • C++17 BKZ-20 • PARI/GP & Gröbner/Coppersmith Research**

[![License: MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20%7C%20Apache--2.0-blue.svg)](#license)
[![Rust 2024](https://img.shields.io/badge/rust-2024%20edition-orange.svg)](kangaroo_rs/Cargo.toml)
[![CUDA PTX sm_89](https://img.shields.io/badge/CUDA%20PTX-sm__89%20%7C%200%20spills-76b900.svg)](kangaroo_rs/src/p71_ptx.rs)
[![C++17 BKZ-20](https://img.shields.io/badge/C%2B%2B17-BKZ--20%20%CE%B4%E2%82%80%E2%89%881.012-00599C.svg)](tools/lattice/main.cpp)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B%20%7C%20uv-3776AB.svg)](pyproject.toml)

</div>

---

A low-level GPU engineering and mathematical cryptanalysis laboratory targeting the **Bitcoin Puzzle Challenge (#1–#160)**, combining:

- **SOTA Pollard's Kangaroo in Rust + inline `sm_89` CUDA PTX (zero `nvcc` / zero MSVC):** **`2.16 Gops/s`** on a single RTX 4070 (`15.85×` over WGSL), blind-solving **Puzzle #70** from its public key alone in **`33.42 s`**.
- **Puzzle #71 P2PKH Engine (`EC + SHA-256 + RIPEMD-160`) in `sm_89` PTX:** **`2.32 Gkeys/s`** peak (**`2.27 Gkeys/s`** sustained, **0 register spills**), blind-solving **Puzzle #32** from its Base58 address alone in **`0.286 s`**, with a 2-stage 64-bit register Bloom filter supporting **1–16 simultaneous target + Proof-of-Work addresses**.
- **Live-Verified Async HTTP Pool Client + Bayesian Local Ledger:** supports the official **`btcpuzzle.info`** `GET/PUT` header protocol (`HashedProofKey` SHA-256 PoW, live-verified `{"isSuccess": true}` at **`2.245 Gkeys/s`** on test pool `#38`), open `generic_rest`, and a zero-collision `local_ledger` — while **never transmitting any recovered real target private key over HTTP**.
- **Native Windows C++17 `BKZ-20` Engine** (`BigInt` + stack-allocated 640-bit `FloatMP` + exact Schnorr–Euchner enumeration + formal unimodularity proof, $\delta_0 \approx 1.012$ at $d=82$).
- **10 reproducible cryptanalysis & pure-algebraic reports** across all 82 solved keys and the 5 unsolved exposed public keys (**#140, #145, #150, #155, #160**) using **PARI/GP 2.19**, **`gmpy2`**, **`sympy`**, **`galois`**, and **`bkz_engine`**.

---

## Architecture

```mermaid
flowchart LR
    subgraph GPU["Rust + Zero-nvcc CUDA PTX (sm_89)"]
        PTX1["ptx_gen.rs — Kangaroo SOTA (2.16 Gops/s, SafeGCD 12x62)"]
        PTX2["p71_ptx.rs — EC + SHA256 + RIPEMD160 (2.32 Gkeys/s, 1..16 PoW)"]
        DRV["nvcuda.dll FFI (libloading, zero nvcc)"]
        PTX1 --> DRV
        PTX2 --> DRV
    end

    subgraph POOL["Pool & Coordination (Python Async)"]
        CLI["pool/pool_client.py (btcpuzzle_info | generic_rest | local_ledger)"]
        LEDGER["data/scanned_ranges_p71.json (Bayesian Exclusion Ledger)"]
        CLI -->|"p71-range JSON"| DRV
        CLI <--> LEDGER
    end

    subgraph CRYPTO["Local Algebra & Cryptanalysis Stack"]
        PARI["PARI/GP 2.19.1 (Semaev S3/S4, Xedni Lifts, Isogenies)"]
        BKZ["C++17 bkz_engine (LLL / DeepLLL / BKZ-20 d=82)"]
        PY["Python (gmpy2 + sympy + galois — Coppersmith, Grobner, GLV)"]
        PARI --> REP["reports/*.md + *.json (10 verified reports)"]
        BKZ --> REP
        PY --> REP
    end
```

---

## Measured Benchmarks (NVIDIA GeForce RTX 4070 — `sm_89`)

### 1. Engine Throughput Comparison

| Engine | Operation per Step | Backend | Spills / Regs | Throughput | Speedup |
|:---|:---|:---|:---|---:|---:|
| `kangaroo_cpu` | EC Add (Montgomery batch) | Rust `rayon` (12T) | — | 38.99&nbsp;Mops/s | 1.0× |
| `kangaroo_gpu` | EC Add (32-bit emulated) | `wgpu` WGSL (DX12) | — | 136.13&nbsp;Mops/s | 3.5× |
| **`kangaroo_cuda`** | **EC Add SOTA (`P ~ -P`, anti-4-cycle)** | **PTX `sm_89` SafeGCD 12×62** | **0B / 114r** | **2.158&nbsp;Gops/s** | **55.3×** |
| **`p71_cuda`** | **EC + SHA-256 + RIPEMD-160 + Bloom** | **PTX `sm_89` `C ± i·G` SafeGCD** | **0B / 178r** | **2.321&nbsp;Gkeys/s** | **~2.8× vs BitCrack** |

### 2. Verified Blind Solves & Live Pool Proofs (Zero Key Leakage)

| Puzzle | Mode / Input | Recovered Key (`hex`) | Time | Effective Speed | Notes |
|---:|:---|:---|---:|---:|:---|
| **#24** | `p71-solve` (Base58 addr only) | `dc2a04` | 0.005s | 1.22&nbsp;Gkeys/s | 4-target PoW: 4/4 in 5ms (`1.77 Gkeys/s`) |
| **#32** | `p71-solve` (Base58 addr only) | `b862a62e` | 0.286s | 2.05&nbsp;Gkeys/s | Exact WIF `KwDi…MYTd` |
| **#38** | `btcpuzzle_info` **live pool** | *(range `3C`, 7 targets)* | 1.914s | **2.25&nbsp;Gkeys/s** | **6/6 live PoW accepted `{"isSuccess": true}`** |
| **#56** | `solve cuda sota` (PubKey only) | `9d18b63ac4ffdf` | 0.138s | 1.18&nbsp;Gops/s | $c = 0.86$ (`dp=10`) |
| **#60** | `solve cuda sota` (PubKey only) | `fc07a1825367bbe` | 1.430s | 1.56&nbsp;Gops/s | $c = 2.93$ (`dp=11`) |
| **#64** | `solve cuda sota` (PubKey only) | `f7051f27b09112d4` | 1.589s | 1.87&nbsp;Gops/s | $c = 0.98$ (`dp=12`) |
| **#65** | `solve cuda sota` (PubKey only) | `1a838b13505b26867` | 3.360s | 1.84&nbsp;Gops/s | $c = 1.44$ (`dp=12`) |
| **#70** | `solve cuda sota` (PubKey only) | `349b84b6431a6c4ef1` | **33.424s** | **1.97&nbsp;Gops/s** | $c = 2.70$, 3.99M DPs (`dp=14`) |
| **#71** | `p71-scan` / `local_ledger` | *(unsolved)* | 10.03s | **2.27&nbsp;Gkeys/s** | 22.76B keys/10s; $2^{45}$ range in ~4.3h |

### 3. Ada Lovelace (`sm_89`) PTX Engineering Highlights
- **Zero `nvcc` / zero Visual Studio (`cl.exe`):** all kernels are emitted deterministically as 100%-inline PTX from Rust (`src/ptx_gen.rs`, `src/p71_ptx.rs`) — eliminating `CALL.REL.NOINC` and ABI register shuffles — and JIT-loaded directly via `nvcuda.dll`.
- **Bernstein–Yang SafeGCD 12×62:** replaces Fermat inversion $a^{p-2}$ (~270 muls) with 12×62 `divsteps` (~11.6× fewer multiplies), keeping Montgomery prefix products inside the RTX 4070's **36 MB L2 cache**.
- **Dual-key `C ± i·G` symmetry (`#71`):** holds thread center `C` in registers and `[STRIDE_G, 1·G..128·G]` in `__shared__` (`8.5 KB`), producing **257 contiguous keys inside `[2⁷⁰, 2⁷¹)` per single SafeGCD inversion**.
- **Specialized single-block SHA-256 (33B) + RIPEMD-160 (32B):** uses `shf.r.wrap.b32`, `prmt.b32`, `lop3.b32`, compile-time elimination of 50% of zero/constant padding additions, **early `h0` reject** skipping the final 3 RIPEMD-160 rounds on 99.99999998% of keys, and a **2-stage 64-bit register Bloom filter** for up to 16 simultaneous targets with **0 spills**.
- **Anti-2/4-cycle SOTA Kangaroo:** bit-packs `(last_j, last2_j)` into `meta` bits `16..31` to eliminate abelian 2-cycles and 4-cycles under $P \sim -P$ equivalence classes, enabling reliable blind solves through **Puzzle #70**.

---

## Cryptanalysis & Pure-Algebraic Research (10 Verified Reports)

All 160 challenge entries were independently verified (`secp256k1` + SHA-256 + RIPEMD-160 + Base58Check). Audits proved that the every-5th pattern (`#75, #80, …, #160`) stems exclusively from on-chain public-key exposure enabling $O(\sqrt{N})$ Kangaroo, and measured the exact algebraic obstructions on the 5 unsolved exposed targets **`#140–#160`**:

| Audit | Engine / Scope | Key Verified Finding | Report |
|:---|:---|:---|:---|
| **Statistical + 300-bit LLL** | Python `Decimal` LLL + MC null (82 keys) | Uniformity KS $p=0.6834$; 5-step vs contiguous $p=0.5618$; LLL #75–#130 $p_{\text{emp}}=0.952$ | [cryptanalysis_report.md](reports/cryptanalysis_report.md) |
| **PRNG / Seed / Derivation** | LCG Hankel, BM $\mathbb{F}_2$, hashes, float64/CF | Hankel GCD=1; 0 chained/seed hits; 0 24-bit collisions; nibble entropy `3.9878/4.0` bits | [prng_derivation_report.md](reports/prng_derivation_report.md) |
| **High-Dim BKZ-20 (`d=40..82`)** | C++17 `bkz_engine` (`FloatMP 640b`, unimodular) | $\delta_0 \approx 1.012$ at $d=82$ (-39.9% vs LLL); HNP & linear relations $p \in [0.188, 0.923]$ | [bkz_lattice_report.md](reports/bkz_lattice_report.md) |
| **PARI/GP `secp256k1` & Twist** | `PARI/GP 2.19.1` (82 keys + 88 PubKeys) | Complete factorizations of $p\pm1, n\pm1$, twist; `ord_n(p)=(n-1)/6` (254b); twist `109.6b` | [pari_algebraic_report.md](reports/pari_algebraic_report.md) |
| **Finite Fields & Division Polys** | `gmpy2 2.3` + `sympy 1.14` + `galois 0.4` | BM $\mathbb{F}_2$ (`1815/1816.5`) & $\mathbb{F}_{2^8}$ (`206/205.5`); $\psi_2\text{–}\psi_4$ 9/9; 48×48 rank `48/48` | [galois_algebraic_report.md](reports/galois_algebraic_report.md) |
| **GLV Symmetry & Multi-Target** | 2D Gauss–Lagrange + Kangaroo MC sims | 2-fold `1.52×`; 6-fold escapes 1D interval (0/30, crossover `254b`); $M=16$ batch gives `3.48×` | [glv_symmetry_report.md](reports/glv_symmetry_report.md) |
| **Semaev $S_3/S_4$ + Gröbner (`#140–#160`)** | PARI/GP + SymPy `grevlex` + live IC solver | $S_4$ `191/191` monomials; pure IC solves 14–20b (`22–827ms`); 99k `#140–#160` roots $p=0.59$; F4/F5 $2^{605}$ | [semaev_groebner_140_160.md](reports/semaev_groebner_140_160.md) |
| **Coppersmith-BKZ + BSGS (`#140–#160`)** | C++17 `BKZ-20` + `gmpy2` BSGS (688M offsets) | Planted root recovered on $p_{256}$ (`167ms`); barrier $\alpha_{\max}=0.113$ (Newton $1/6$ vs $0.50$); 38/38 res=0; BSGS=0 | [coppersmith_bkz_140_160.md](reports/coppersmith_bkz_140_160.md) |
| **Xedni, Isogenies & Cheon (`#140–#160`)** | PARI/GP $\tilde{E}/\mathbb{Q}$ lifts + `polmodular` | Real `#140–#160` lifts explode $\Delta$ to `3056–4980b`; $\ell\le13$ isogenies preserve `#E'=n`; Cheon $2^{87.7}$; 2.83M checks=0 | [xedni_group_attack_140_160.md](reports/xedni_group_attack_140_160.md) |
| **Consolidated Summary** | RTX 4070 benchmark + extrapolations + health | Full extrapolation to `#160` + 6/6 stack verification (`stack_verification.json`) | [research_summary.md](reports/research_summary.md) |

---

## Quickstart

### Prerequisites
- **NVIDIA GPU** (Ada Lovelace `sm_89` / RTX 40xx; requires only the standard NVIDIA driver `nvcuda.dll`, no `nvcc`).
- **Rust** (`cargo` 1.85+ / edition 2024) and **Python 3.11+** managed via **`uv`**.
- **Optional (algebraic audits):** `PARI/GP` (`tools/pari/gp64.exe`) and GCC / WinLibs MinGW64 (`g++` with `-lquadmath -fopenmp`) to build `tools/lattice/bkz_engine.exe`.

### 1. Setup Python Environment & Verify Stack
```powershell
Copy-Item .env.example .env
uv sync
uv run python -m analysis.fetch_dataset
uv run python -m analysis.verify_algebra_stack
```

### 2. Build & Test Rust + Zero-`nvcc` CUDA PTX Engines (11 Bit-Exact Unit Tests)
```powershell
Set-Location kangaroo_rs
cargo test --release

# GPU peak benchmarks:
.\target\release\kangaroo_rs.exe benchmark     # CPU vs WGSL vs PTX Kangaroo (blind-solves up to #70)
.\target\release\kangaroo_rs.exe ptx-tune      # L2-resident SafeGCD Kangaroo sweep
.\target\release\kangaroo_rs.exe p71-tune      # Puzzle #71 PTX Gkeys/s sweep (EC + SHA-256 + RIPEMD-160)

# Single-target blind proofs:
.\target\release\kangaroo_rs.exe solve 70 cuda sota   # Puzzle #70 from PubKey only (~33s on RTX 4070)
.\target\release\kangaroo_rs.exe p71-solve 32         # Puzzle #32 from Base58 address only (~0.28s)
.\target\release\kangaroo_rs.exe p71-scan 10          # Random 10s smoke scan on #71 (0 = continuous)
```

### 3. Async HTTP Pool Client & Bayesian Local Ledger (`#71`)
```powershell
# Offline E2E test (both generic_rest & btcpuzzle_info adapters + real GPU PoW + zero-leak assertion):
uv run python -m pool.mock_pool_server

# Live test on btcpuzzle.info test pool #38 (~2s on RTX 4070; set POOL_USER_TOKEN & POOL_WORKER_NAME in .env):
uv run python -m pool.pool_client --provider btcpuzzle_info --bits 38 --max-ranges 1

# Production run on btcpuzzle.info Puzzle #71 (live progress every 5s, continuous):
uv run python -m pool.pool_client --provider btcpuzzle_info --bits 71 --max-ranges 0

# Solo Bayesian local ledger (never repeats sub-ranges; persisted in data/scanned_ranges_p71.json):
uv run python -m pool.pool_client --provider local_ledger --chunk-bits 34 --max-ranges 0
```

### 4. Build Native C++17 `BKZ-20` Engine & Run Algebraic Audits
```powershell
# Compile bkz_engine.exe (GCC / WinLibs MinGW64):
g++ -O3 -march=native -std=c++17 -fopenmp -static tools\lattice\main.cpp -lquadmath -o tools\lattice\bkz_engine.exe

# Run cryptanalysis modules:
uv run python -m analysis.run_audit
uv run python -m analysis.prng_derivation_audit
uv run python -m analysis.bkz_lattice_audit
uv run python -m analysis.pari_algebraic_audit
uv run python -m analysis.finite_field_galois_audit
uv run python -m analysis.glv_symmetry_analysis
uv run python -m analysis.semaev_groebner_140_160
uv run python -m analysis.coppersmith_bkz_140_160
uv run python -m analysis.xedni_group_attack_140_160
uv run python -m analysis.summarize_benchmark
```

---

> [!CAUTION]
> **Critical Operational Security (Puzzle #71 / #72+):**
> - **Never** broadcast a standard transaction to the public mempool: once your public key appears in the mempool, automated bots running Pollard's Kangaroo can extract the private key within minutes and RBF-replace your transaction (as happened on Puzzle #69).
> - Construct and sign the sweep transaction offline (e.g., Electrum) and submit the raw signed transaction **directly to a mining pool via MARA Slipstream**.
> - In `pool/pool_client.py`, **only** Proof-of-Work hashes (`HashedProofKey`) or proof keys leave your machine; any recovered real target private key is written **strictly to local disk** (`reports/p71_found_key.txt`, gitignored) and never sent over HTTP.

---

## Repository Layout

```text
btcpuzzle-ptx-cryptanalysis/
├── kangaroo_rs/                 # Rust + WGSL + Zero-nvcc CUDA PTX (sm_89) engines
│   └── src/
│       ├── ptx_gen.rs           # Inline SafeGCD 12x62 Kangaroo PTX generator (2.16 Gops/s)
│       ├── p71_ptx.rs           # Inline EC + SHA-256 + RIPEMD-160 + Bloom PTX (2.32 Gkeys/s)
│       ├── kangaroo_cuda.rs     # Direct nvcuda.dll FFI + SOTA Kangaroo runner
│       ├── p71_cuda.rs          # Multi-target PoW & Puzzle #71 scanner
│       ├── hash160.rs           # Pure-Rust SHA-256, RIPEMD-160, Base58Check, WIF
│       └── field.rs / point.rs  # Exact secp256k1 CPU reference & bit-exact test oracle
├── pool/                        # Async HTTP pool client & E2E verification harness
│   ├── pool_client.py           # Adapters: btcpuzzle_info | generic_rest | local_ledger
│   └── mock_pool_server.py      # E2E GPU + HTTP anti-leak verification suite
├── tools/
│   ├── lattice/                 # Native C++17 BigInt + 640-bit FloatMP LLL/DeepLLL/BKZ-20
│   └── pari/                    # Local PARI/GP binary directory (gitignored)
├── analysis/                    # 14 verification & pure-algebraic cryptanalysis modules
│   └── pari_scripts/            # Native PARI/GP scripts (secp256k1, Semaev S4, Xedni lifts)
├── reports/                     # 10 verified cryptanalysis & benchmark reports (.md + .json)
├── .agents/skills/              # Packaged Antigravity workspace skill (ecdlp-cryptanalysis)
├── .env.example                 # Configuration template (no credentials committed)
├── LICENSE-MIT                  # MIT License
└── LICENSE-APACHE               # Apache License 2.0
```

## License

Dual-licensed under either **MIT** ([LICENSE-MIT](LICENSE-MIT)) or **Apache-2.0** ([LICENSE-APACHE](LICENSE-APACHE)), at your option.
