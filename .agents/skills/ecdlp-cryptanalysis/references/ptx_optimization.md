# Ada Lovelace (`sm_89` / RTX 4070) PTX Optimization Playbook

Architecture and roofline engineering guide for `kangaroo_rs/src/ptx_gen.rs` and `kangaroo_rs/src/kangaroo_cuda.rs`, documenting the verified path from **136 Mops/s** WGSL to **2.16 Gops/s** Native CUDA PTX.

## 1. Target GPU Hardware Envelope (RTX 4070 `sm_89`)

| Resource | Specification | Kernel Design Constraint |
|:---|:---|:---|
| SMs / Compute Capability | 46 SMs (`sm_89`, Ada Lovelace) | Launch multiples of 46 blocks (`92` = 2 blk/SM, `138` = 3, `184` = 4) |
| L2 Cache | **36 MiB** | Keep total SoA kangaroo state `< 36 MiB` to avoid GDDR6X stalls |
| Static `__shared__` / SM | 48 KiB default | Jump table = `10 KiB` -> 4 blocks/SM = `40 KiB <= 48 KiB` (0 occupancy drop) |
| Register File / SM | 65,536 × 32-bit regs | `0` local-memory spills mandatory (`0 bytes spill stores/loads`) |
| GDDR6X Bandwidth | 504 GB/s | Avoided in hot loop once working set fits in 36 MiB L2 |

## 2. Verified Throughput Evolution (RTX 4070)

| Stage | Backend / Kernel Design | Pure Kernel Rate | Speedup vs WGSL | Bottleneck Eliminated |
|:---|:---|---:|---:|:---|
| 0 | CPU `rayon` 12T (Montgomery batch inv) | ~39 Mops/s | 0.29× | Baseline reference |
| 1 | WGSL (`wgpu` DX12, 32-bit `Fe256`) | **136.13 Mops/s** | 1.00× | Emulated 32-bit carry chains + DX12 overhead |
| 2 | Native PTX `sm_89` inline + Fermat $a^{p-2}$ | **~1.43 Gops/s** | ~10.5× | Removed `.func` `CALL.REL.NOINC` & `IMAD.MOV.U32` shuffles; Fermat inversion forced huge batch spilling out of L2 |
| 3 | Native PTX `sm_89` **SafeGCD 12×62 + L2 SoA `v2.u64`** | **2.158 Gops/s** (`2157.71 Mops/s`) | **15.85×** | ~11.6× cheaper inversion shrunk batch to `24–26`, fitting entire SoA state into 36 MiB L2 (`33.9 MiB`) |

- **End-to-end blind solve proof:** Puzzle #70 solved in **33.424 s** at **1.965 Gops/s** (`349b84b6431a6c4ef1`, $c = 2.70$, `3,992,983` DPs).

## 3. Core PTX Architectural Decisions (`kangaroo_rs/src/ptx_gen.rs`)

### 3.1 100%-Inline PTX Emitter & Direct `nvcuda.dll` JIT
- `generate_inline_ptx()` emits `.version 8.0`, `.target sm_89`, `.address_size 64` and loads directly through `nvcuda.dll` (`cuModuleLoadDataEx`) — zero NVCC build dependency.
- Every field operation is emitted inline into `kangaroo_cuda_step`, eliminating all multi-return `.func` `CALL.REL.NOINC` and register-shuffle instructions:
  - `emit_fe_sub`: branchless 10-instruction `(a - b) mod p` using `sub.cc.u64`/`subc.cc.u64` + masked `K = 0x1000003D1`.
  - `emit_fe_mul`: 16× `u64` schoolbook product + inline secp256k1 512→256 reduction (`emit_reduce512`) exploiting $2^{256} \equiv K = 2^{32} + 977 \pmod p$.
  - `emit_fe_sqr`: 10-mul symmetric squaring (6 cross terms doubled via carry chain + 4 diagonal squares + `emit_reduce512`).

### 3.2 Constant-Time Bernstein–Yang SafeGCD 12×62 (`emit_fe_inv_inline`)
- Replaces ~270-op Fermat $a^{p-2}$ exponentiation with **12 outer chunks × 62 inner divsteps = 744 divsteps** (~11.6× fewer 256-bit multiplies).
- Maintains 5-limb signed integers $(f, g)$, 4-limb modular $(d, e)$, and 64-bit signed transition matrix $(u, v; q, r)$ updated strictly branchless via `setp` + `selp`.
- `emit_lin_comb_shift62` computes $(u f + v g) \gg 62$ in signed 6-limb arithmetic; `emit_lin_comb_mod_p` computes $(u d + v e) \bmod p$ with 320→256 reduction.
- **Final-chunk shortcut (`SGCD_LAST`):** 12th chunk only computes final sign `f4` and `d`, skipping `ng` and `ne` updates (-50% final-chunk matrix update cost).
- **Post-normalization:** If `f4 < 0 && d != 0`, negate $d \leftarrow p - d$; finally multiply by precomputed $2^{-744} \bmod p$:
  - `INV_2_744 = [0xd6e223bfb1017899, 0x10d51154f60359fc, 0x8f7c917ca2a4c880, 0xf83445f105208471]`.

### 3.3 L2-Resident SoA Layout & `v2.u64` Coalescing
- Indexing `k_idx = b * num_threads + gid` aligns all 32 warp lanes to contiguous 128-bit `ld.global.v2.u64` / `st.global.v2.u64` transactions across 8 SoA buffers:
  - `x_lo`, `x_hi`, `y_lo`, `y_hi`, `dist`, `pref_lo`, `pref_hi` (7 × 16 B = 112 B) + `meta` (4 B) = **116 bytes / kangaroo**.
- **RTX 4070 sweet spot (`choose_cuda_launch_geometry` for $b > 62$):**
  - `92 blocks × 128 threads × 26 batch = 306,176 kangaroos`
  - Working set: `306,176 × 116 B = 33.87 MiB < 36 MiB L2`
  - `256 steps/dispatch` amortizes host sync + DP drain overhead (`d_dp_counter` + `d_dp_out`).

### 3.4 10 KB `__shared__` Jump Table
- `.shared .align 16 .b8 smem_jumps[10240];` holds `SOTA_JUMP_TABLE_SIZE = 128` entries × 80 bytes (`x[4]`, `y[4]`, `dist_lo`, `dist_hi`).
- Co-loaded once per dispatch (`LOAD_JUMPS_LOOP` + `bar.sync 0`) via 128-bit `v2.u64` vector transfers; subsequent lookups use single-cycle `ld.shared.v2.u64` instead of L1/L2 global traffic.

### 3.5 SOTA Equivalence ($P \sim -P$) & Anti-2/4-Cycle Escape (`meta` Bit Layout)
Under $P \sim -P$ canonicalization (forcing $y$ even after every jump), naive jump functions can trap kangaroos in 2-cycles ($A \leftrightarrow B$) or 4-cycles ($A \to B \to C \to D \to A$).

Exact `u32` `meta` word encoding (`ptx_gen.rs:1156-1180`, `1333-1342`):
- **Bits `0..7`:** `herd` (`0 = Tame`, `1 = Wild+`, `2 = Wild-`)
- **Bits `8..15`:** `last_j` (jump index used 1 step ago; initialized to `0xFF`)
- **Bits `16..23`:** `last2_j` (jump index used 2 steps ago; initialized to `0xFF`)
- **Bits `24..31`:** `cur_j` (jump index selected in Pass 1 and consumed in Pass 2)

Deterministic cycle-escape rule (Pass 1, `SKIP_CYCLE_CHECK`):
1. Compute candidate `j_idx = (u32(px0)) & jump_mask`.
2. If `j_idx == last_j || j_idx == last2_j`, advance `j_idx = (j_idx + 1) & jump_mask` (up to 2 checks, guaranteeing `j_idx ∉ {last_j, last2_j}`).
3. On Pass 2 (`SOTA_EVEN`), if `ry0 & 1 != 0`: negate `ry = p - ry`, negate 128-bit `dist = -dist`, swap `Wild+ <-> Wild-`; then shift history (`new_last2_j = old_last_j`, `new_last_j = cur_j`) into `meta` bits `8..23`.

## 4. Launch Geometry & Roofline Profiling

### Production Geometry (`kangaroo_cuda.rs::choose_cuda_launch_geometry`)
| Puzzle Bits | Blocks | Batch / Thread | Steps / Dispatch | Auto DP Bits | Total Kangaroos | SoA Footprint |
|:---|---:|---:|---:|---:|---:|---:|
| $\le 28$ | 1 | 8 | 16 | 4 | 1,024 | 0.1 MiB |
| $29\text{–}36$ | 4 | 16 | 32 | 5 | 8,192 | 0.9 MiB |
| $37\text{–}44$ | 16 | 16 | 64 | 7 | 32,768 | 3.6 MiB |
| $45\text{–}50$ | 24 | 24 | 96 | 8 | 73,728 | 8.2 MiB |
| $51\text{–}56$ | 46 | 24 | 128 | 10 | 141,312 | 15.6 MiB |
| $57\text{–}62$ | 92 | 24 | 192 | 11 | 282,624 | 31.3 MiB |
| $63\text{–}66$ | 92 | 26 | 256 | 12 | 306,176 | 33.9 MiB |
| $\ge 67$ | 92 | 26 | 256 | 14 | 306,176 | 33.9 MiB |

### Roofline Separation (`cargo run --release -- ptx-tune`)
1. `bench_alu_ceiling` executes `steps × batch` pure-register iterations of `(5 fe_mul + 1 fe_sqr + 6 fe_sub)` + `1 fe_inv` with **zero global memory traffic** to measure the raw `sm_89` ALU ceiling across `batch ∈ {8, 12, 16, 24, 32, 64}`.
2. L2-resident sweep tests `(blocks, batch)` pairs across `92`, `138`, and `184` blocks, displaying exact working-set MiB (`blocks * 128 * batch * 116 / 1048576`) to locate the 36 MiB L2 cliff.

## 5. `ptxas` & `cuobjdump` Verification Protocol

After ANY edit to `kangaroo_rs/src/ptx_gen.rs`, verify both bit-exactness and compiled SASS before benchmarking:

```powershell
$cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin"
Push-Location kangaroo_rs

# 1. Bit-exactness over 512 edge + random vectors against CPU FieldElement
cargo test --release test_ptx_field_arithmetic_bit_exact_against_cpu -- --nocapture
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

# 2. Emit PTX and inspect register/spill/smem diagnostics
cargo run --release -- dump-ptx
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
& (Join-Path $cudaBin "ptxas.exe") -arch=sm_89 -O3 -v target\generated_inline.ptx -o target\generated_inline.cubin
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

# 3. Inspect SASS for forbidden CALL / local spills (STL/LDL) and verify 128-bit coalescing (LDG.E.128 / LDS.128)
& (Join-Path $cudaBin "cuobjdump.exe") --dump-sass target\generated_inline.cubin | Select-String -Pattern "Function :|CALL\.|STL|LDL"
& (Join-Path $cudaBin "cuobjdump.exe") --dump-sass target\generated_inline.cubin | Select-String -Pattern "LDG\.E\.128|STG\.E\.128|LDS\.128" | Measure-Object
Pop-Location
```

**Required pass invariants:**
- `ptxas` output for `kangaroo_cuda_step`: **`0 bytes spill stores, 0 bytes spill loads`** and **`10240 bytes smem`**.
- `cuobjdump` output for `kangaroo_cuda_step`: **`0` matches** for `CALL.REL.NOINC`, `STL`, and `LDL`.
- `cargo test --release`: **6/6 passed**, zero warnings.
