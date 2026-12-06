# Windows PowerShell 5.1 Command Cookbook

All commands below assume Windows PowerShell 5.1 from the workspace root `D:\Estudos\Projetos\Ciencia de Dados\BTCPuzzle` (never use bash `&&`/`||`; chain with `;` and verify `$LASTEXITCODE`).

## 1. Orchestrated Audit Runner

```powershell
# Preview every command and check module presence without side effects
.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage all -DryRun

# Run individual stages
.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage verify
.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage stats
.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage prng
.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage algebra
.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage bkz
.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage glv
.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage kangaroo
.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage kangaroo -SolveBits 70 -Backend cuda -Mode sota
.\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage report
```

## 2. Environment Sync & Algebra Stack Healthcheck

```powershell
uv sync; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
uv run python -m analysis.verify_algebra_stack; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

## 3. Dataset Collection & Cryptographic Verification

```powershell
uv run python -m analysis.fetch_dataset; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

## 4. Statistical, Bit-Level & 300-Bit LLL Lattice Audit

```powershell
uv run python -m analysis.run_audit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

## 5. PRNG, Seed & Deterministic Derivation Audit

```powershell
uv run python -m analysis.prng_derivation_audit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

## 6. PARI/GP Algebraic, Twist & MOV Audit

```powershell
uv run python -m analysis.pari_algebraic_audit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Direct PARI/GP CLI verification (quiet batch mode)
$gpExe = Get-ChildItem -Path ".\tools\pari" -Filter "gp*.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object -First 1 -ExpandProperty FullName
if ($gpExe) { 'p=2^256-2^32-977; print(isprime(p)); quit' | & $gpExe -q -f }
```

## 7. Finite-Field, Galois, SymPy & GMPY2 Audit

```powershell
uv run python -m analysis.finite_field_galois_audit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

## 8. High-Dimension C++ BKZ-20 Lattice Audit

```powershell
uv run python -m analysis.bkz_lattice_audit; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

# Verify native lattice solver binary presence
Get-ChildItem -Path ".\tools\lattice" -Filter "*.exe" -Recurse -ErrorAction SilentlyContinue | Select-Object FullName, Length
```

## 9. GLV Endomorphism Symmetry Analysis

```powershell
uv run python -m analysis.glv_symmetry_analysis; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

## 10. Rust / CUDA PTX SafeGCD Kangaroo Engine

### Build & Run Full Verification Suite (6/6 Tests)
```powershell
Push-Location kangaroo_rs
cargo test --release
$ec = $LASTEXITCODE
Pop-Location
if ($ec -ne 0) { exit $ec }
```

### Run Standalone 512-Vector Bit-Exact PTX Arithmetic Verification
```powershell
Push-Location kangaroo_rs
cargo test --release test_ptx_field_arithmetic_bit_exact_against_cpu -- --nocapture
$ec = $LASTEXITCODE
Pop-Location
if ($ec -ne 0) { exit $ec }
```

### Pure ALU Roofline & L2-Resident Batch Sweep (`ptx-tune`)
```powershell
Push-Location kangaroo_rs
cargo run --release -- ptx-tune
$ec = $LASTEXITCODE
Pop-Location
if ($ec -ne 0) { exit $ec }
```

### Full Multi-Backend Benchmark (WGSL vs CUDA PTX + Blind Solves up to #70)
```powershell
Push-Location kangaroo_rs
cargo run --release -- benchmark
$ec = $LASTEXITCODE
Pop-Location
if ($ec -ne 0) { exit $ec }
```

### Blind-Solve Specific Puzzles (PubKey Only -> PrivKey Verification)
```powershell
# Syntax: cargo run --release -- solve <bits> <cpu|gpu|cuda> <standard|three|sota>
Push-Location kangaroo_rs
cargo run --release -- solve 65 cuda sota; if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
cargo run --release -- solve 70 cuda sota; if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
Pop-Location
```

### PTX Dump, `ptxas` Register/Spill Audit & `cuobjdump` SASS Inspection
```powershell
$cudaBin = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\bin"
$ptxas   = Join-Path $cudaBin "ptxas.exe"
$objdump = Join-Path $cudaBin "cuobjdump.exe"

Push-Location kangaroo_rs
cargo run --release -- dump-ptx; if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }
& $ptxas -arch=sm_89 -O3 -v target\generated_inline.ptx -o target\generated_inline.cubin
if ($LASTEXITCODE -ne 0) { Pop-Location; exit $LASTEXITCODE }

# Confirm zero CALL.REL.NOINC and zero local-memory spill instructions (STL/LDL)
& $objdump --dump-sass target\generated_inline.cubin | Select-String -Pattern "Function :|CALL\.|STL|LDL"
Pop-Location
```

## 11. Consolidated Research Report

```powershell
uv run python -m analysis.summarize_benchmark; if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
```

## 12. Output Artifact Map

| Stage | Module / Command | Primary Outputs |
|:---|:---|:---|
| `verify` | `analysis.fetch_dataset` | `data/puzzles_verified.json` |
| `stats` | `analysis.run_audit` | `reports/cryptanalysis_audit.json`, `reports/cryptanalysis_report.md` |
| `prng` | `analysis.prng_derivation_audit` | `reports/prng_derivation_audit.json`, `reports/prng_derivation_report.md` |
| `algebra` | `analysis.pari_algebraic_audit`, `analysis.finite_field_galois_audit` | `reports/pari_algebraic_audit.*`, `reports/finite_field_galois_audit.*` |
| `bkz` | `analysis.bkz_lattice_audit` | `reports/bkz_lattice_audit.*` |
| `glv` | `analysis.glv_symmetry_analysis` | `reports/glv_symmetry_analysis.*` |
| `kangaroo` | `kangaroo_rs` (`benchmark` / `dump-ptx`) | `reports/kangaroo_benchmark.json`, `kangaroo_rs/target/generated_inline.ptx` |
| `report` | `analysis.summarize_benchmark` | `reports/research_summary.md` |
