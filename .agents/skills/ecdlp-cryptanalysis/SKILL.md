---
name: ecdlp-cryptanalysis
description: >-
  Use this skill when conducting Bitcoin Puzzle or secp256k1 ECDLP cryptanalysis,
  running statistical and calibrated LLL/BKZ-20 lattice audits, executing PARI/GP,
  Galois, SymPy, or GMPY2 algebraic checks, auditing PRNG/seed derivations, analyzing
  GLV endomorphism symmetry, or benchmarking, inspecting PTX/SASS, verifying bit-exact
  PTX arithmetic, and blind-solving with the Rust/CUDA PTX SafeGCD Pollard's Kangaroo engine.
---

# secp256k1 ECDLP Cryptanalysis & CUDA PTX Kangaroo Workflow

End-to-end procedure for auditing the Bitcoin Puzzle Challenge (#1–#160) without brute force and benchmarking/solving exposed-pubkey ECDLP instances on RTX 4070 (`sm_89`).

## Progressive References & Helpers

- Command cookbook (Windows PowerShell 5.1): [commands.md](./references/commands.md)
- Mathematical attack families & null calibration: [algebraic_attacks.md](./references/algebraic_attacks.md)
- Ada Lovelace `sm_89` SafeGCD PTX optimization playbook: [ptx_optimization.md](./references/ptx_optimization.md)
- Stage-selectable PowerShell 5.1 runner: [run_audit_suite.ps1](./scripts/run_audit_suite.ps1)

## Workflow Stages

Execute individual stages or the full pipeline via [run_audit_suite.ps1](./scripts/run_audit_suite.ps1) (`-Stage <all|verify|stats|prng|algebra|bkz|glv|kangaroo|report> [-DryRun]`), or run module commands from [commands.md](./references/commands.md).

1. **Stack Healthcheck & Dataset Cryptographic Verification (`verify`)**
   - Verify local binaries and math libraries (`uv run python -m analysis.verify_algebra_stack`).
   - Fetch and independently verify all 160 puzzles via secp256k1 point multiplication, SHA-256, pure-Python RIPEMD-160, and Base58Check (`uv run python -m analysis.fetch_dataset`).

2. **Statistical, Bit-Level & Calibrated LLL Audit (`stats`)**
   - Run `uv run python -m analysis.run_audit` to test $u_n$ uniformity (KS, CvM, decile/quartile $\chi^2$), 5-in-5 vs contiguous cohort indistinguishability, autocorrelation/runs/DFT Fisher-$g$, free-bit/Hamming/Bonferroni positional scans, and 300-bit Decimal LLL integer-relation reduction calibrated against matched-range Monte Carlo nulls.

3. **PRNG, Seed & Deterministic Derivation Audit (`prng`)**
   - Run `uv run python -m analysis.prng_derivation_audit` to test LCG 2×2 Hankel determinant GCDs, $\mathbb{F}_2$ Berlekamp–Massey & $32\times 32$ matrix rank, chained hash/pubkey recurrences & canonical 2015 seeds, Dirichlet-safe `float64`/continued-fraction quantization ($b \ge 70$), 24-bit cross-key bitstream reuse, and nibble Shannon entropy / permutation-calibrated mutual information.

4. **PARI/GP, Finite-Field, BKZ-20 & GLV Algebraic Audits (`algebra`, `bkz`, `glv`)**
   - Consult [algebraic_attacks.md](./references/algebraic_attacks.md) before interpreting thresholds or modifying lattice/polynomial formulations.
   - Run PARI/GP curve/twist/MOV checks (`uv run python -m analysis.pari_algebraic_audit`).
   - Run `gmpy2`/`sympy`/`galois` checks including $\mathbb{F}_{2^8}$ Berlekamp–Massey and Semaev summation polynomials $S_2, S_3$ (`uv run python -m analysis.finite_field_galois_audit`).
   - Run high-dimension C++ BKZ-20 lattice reduction calibrated on matched-bit-range synthetic nulls (`uv run python -m analysis.bkz_lattice_audit`).
   - Run secp256k1 GLV endomorphism $\psi(P) = (\beta x, y)$ orbit and decomposition analysis (`uv run python -m analysis.glv_symmetry_analysis`).

5. **Rust / CUDA PTX SafeGCD Kangaroo Verification, Tuning & Blind Solving (`kangaroo`)**
   - Consult [ptx_optimization.md](./references/ptx_optimization.md) before modifying `kangaroo_rs/src/ptx_gen.rs` or launch geometry.
   - Run `cargo test --release` inside `kangaroo_rs/` to validate CPU, WGSL, and 512-vector bit-exact PTX field arithmetic + blind solves (#24, #32).
   - After any PTX edit, dump PTX (`cargo run --release -- dump-ptx`) and inspect register count, spills, and SASS with `ptxas.exe` and `cuobjdump.exe`.
   - Profile roofline & L2 residency (`cargo run --release -- ptx-tune`), run the full benchmark (`cargo run --release -- benchmark`), or blind-solve a target (`cargo run --release -- solve <bits> cuda sota`).

6. **Consolidated Research Report (`report`)**
   - Run `uv run python -m analysis.summarize_benchmark` to regenerate `reports/research_summary.md` with measured throughput, empirical $c = \text{Ops}/\sqrt{N}$, extrapolations, and audit verdicts.

## Mandatory Verification Checklist

Every stage must satisfy its objective pass criteria before reporting results:

- [ ] **Environment & Dataset:** `data/puzzles_verified.json` contains `160` entries, `82` verified private keys (#1–#70, #75–#130 step 5), `88` verified public keys on secp256k1, and `0` Base58Check/curve mismatches; `verify_algebra_stack` confirms real execution of PARI/GP, C++ BKZ binary, `gmpy2`, `sympy`, and `galois`.
- [ ] **Empirical Null Calibration:** Every lattice (LLL/BKZ-20), spectral, and mutual-information test reports an empirical $p$-value against matched-bit-range null Monte Carlo or permutation trials; continued-fraction tests enforce $b \ge 70$ (strictly above the Dirichlet $2^{-62}$ false-positive floor).
- [ ] **Zero Compiler Warnings & 6/6 Rust Tests:** `cargo test --release` in `kangaroo_rs/` compiles with zero warnings and passes all 6 tests:
  1. `field::tests::test_mul_inv_and_batch_inv`
  2. `field::tests::test_sqrt_on_generator_x`
  3. `point::tests::test_puzzle_keys_match_verified_pubkeys`
  4. `kangaroo_gpu::tests::test_gpu_solves_real_puzzle_24`
  5. `kangaroo_cuda::tests::test_ptx_field_arithmetic_bit_exact_against_cpu` (512 edge + random vectors across `fe_sub`, `fe_mul`, `fe_sqr`, `fe_inv`)
  6. `kangaroo_cuda::tests::test_cuda_ptx_sota_solves_real_puzzle_32`
- [ ] **PTX Microarchitecture Invariants:** `ptxas -arch=sm_89 -O3 -v` reports `0 bytes spill stores`, `0 bytes spill loads`, and `10240 bytes smem` for `kangaroo_cuda_step`; `cuobjdump --dump-sass` confirms zero `CALL.REL.NOINC` in the hot loop.
- [ ] **Blind-Solve Cryptographic Proof:** Every solved puzzle verifies `scalar_mul_gen_u128(k) == target_pubkey` ($k \cdot G = Q$), $k \in [2^{b-1}, 2^b - 1]$, and `verified_match_ground_truth == true`.
- [ ] **Runner Validation:** `.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -DryRun` exits with code `0` in Windows PowerShell 5.1.
