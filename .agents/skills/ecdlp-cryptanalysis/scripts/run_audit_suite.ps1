<#
.SYNOPSIS
    Stage-selectable Windows PowerShell 5.1 runner for the BTCPuzzle ECDLP cryptanalysis
    and CUDA PTX SafeGCD Kangaroo workflow.
.EXAMPLE
    .\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage all -DryRun
.EXAMPLE
    .\.agents\skills\ecdlp-cryptanalysis\scripts\run_audit_suite.ps1 -Stage kangaroo -SolveBits 70 -Backend cuda -Mode sota
#>
[CmdletBinding()]
param(
    [ValidateSet("all", "verify", "stats", "prng", "algebra", "bkz", "glv", "kangaroo", "report")]
    [string]$Stage = "all",

    [switch]$DryRun,

    [int]$SolveBits = 0,

    [ValidateSet("cpu", "gpu", "cuda")]
    [string]$Backend = "cuda",

    [ValidateSet("standard", "three", "sota")]
    [string]$Mode = "sota"
)

Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

# Named constants
$EXIT_OK = 0
$EXIT_FAIL = 1
$MIN_PUZZLE_BITS = 1
$MAX_PUZZLE_BITS = 160
$WORKSPACE_ROOT = (Resolve-Path (Join-Path $PSScriptRoot "..\..\..\..")).Path
$KANGAROO_DIR = Join-Path $WORKSPACE_ROOT "kangaroo_rs"

function Write-StageHeader {
    param([Parameter(Mandatory = $true)][string]$Title)
    Write-Host ""
    Write-Host ("=== [STAGE] {0} ===" -f $Title) -ForegroundColor Cyan
}

function Invoke-CheckedCommand {
    param(
        [Parameter(Mandatory = $true)][string]$Label,
        [Parameter(Mandatory = $true)][string]$Executable,
        [Parameter(Mandatory = $true)][string[]]$Arguments,
        [Parameter(Mandatory = $true)][string]$WorkingDirectory
    )

    $displayCmd = "{0} {1}" -f $Executable, ($Arguments -join " ")
    if ($DryRun) {
        $dirStatus = if (Test-Path -LiteralPath $WorkingDirectory) { "dir=OK" } else { "dir=MISSING" }
        Write-Host ("[DRY-RUN] ({0} | {1}) {2}" -f $Label, $dirStatus, $displayCmd) -ForegroundColor Yellow
        return
    }

    if (-not (Test-Path -LiteralPath $WorkingDirectory)) {
        throw ("Working directory missing for {0}: {1}" -f $Label, $WorkingDirectory)
    }

    Write-Host ("[RUN] ({0}) {1}" -f $Label, $displayCmd) -ForegroundColor Green
    Push-Location -LiteralPath $WorkingDirectory
    try {
        & $Executable @Arguments
        $code = $LASTEXITCODE
        if ($code -ne $EXIT_OK) {
            throw ("Command failed in stage '{0}' with exit code {1}: {2}" -f $Label, $code, $displayCmd)
        }
    } finally {
        Pop-Location
    }
}

function Invoke-PythonModule {
    param(
        [Parameter(Mandatory = $true)][string]$StageLabel,
        [Parameter(Mandatory = $true)][string]$ModuleName
    )

    $relPath = ($ModuleName -replace "\.", "\") + ".py"
    $moduleFile = Join-Path $WORKSPACE_ROOT $relPath
    $exists = Test-Path -LiteralPath $moduleFile

    if ($DryRun) {
        $status = if ($exists) { "file=OK" } else { "file=PENDING" }
        Write-Host ("[DRY-RUN] ({0} | {1}) uv run python -m {2}" -f $StageLabel, $status, $ModuleName) -ForegroundColor Yellow
        return
    }

    if (-not $exists) {
        throw ("Module file missing for stage '{0}': {1}" -f $StageLabel, $moduleFile)
    }

    Invoke-CheckedCommand `
        -Label $StageLabel `
        -Executable "uv" `
        -Arguments @("run", "python", "-m", $ModuleName) `
        -WorkingDirectory $WORKSPACE_ROOT
}

function Run-StageVerify {
    Write-StageHeader "verify (stack healthcheck + 160-puzzle secp256k1/Base58Check verification)"
    Invoke-PythonModule -StageLabel "verify:stack" -ModuleName "analysis.verify_algebra_stack"
    Invoke-PythonModule -StageLabel "verify:dataset" -ModuleName "analysis.fetch_dataset"
}

function Run-StageStats {
    Write-StageHeader "stats (uniformity, cohort 5-in-5, spectral, bit-plane & 300-bit LLL)"
    Invoke-PythonModule -StageLabel "stats:audit" -ModuleName "analysis.run_audit"
}

function Run-StagePrng {
    Write-StageHeader "prng (LCG Hankel, GF(2) BM, hash/seed chains, Dirichlet CF, stream reuse, MI)"
    Invoke-PythonModule -StageLabel "prng:audit" -ModuleName "analysis.prng_derivation_audit"
}

function Run-StageAlgebra {
    Write-StageHeader "algebra (PARI/GP twist/MOV + gmpy2/sympy/galois GF(2^8) BM & Semaev S2/S3)"
    Invoke-PythonModule -StageLabel "algebra:pari" -ModuleName "analysis.pari_algebraic_audit"
    Invoke-PythonModule -StageLabel "algebra:galois" -ModuleName "analysis.finite_field_galois_audit"
}

function Run-StageBkz {
    Write-StageHeader "bkz (high-dimension C++ BKZ-20 lattice reduction with matched null calibration)"
    Invoke-PythonModule -StageLabel "bkz:lattice" -ModuleName "analysis.bkz_lattice_audit"
}

function Run-StageGlv {
    Write-StageHeader "glv (secp256k1 GLV endomorphism psi(P)=(beta*x, y) orbit & decomposition audit)"
    Invoke-PythonModule -StageLabel "glv:symmetry" -ModuleName "analysis.glv_symmetry_analysis"
}

function Run-StageKangaroo {
    Write-StageHeader "kangaroo (Rust/CUDA PTX SafeGCD 6/6 tests + benchmark or blind solve)"
    Invoke-CheckedCommand `
        -Label "kangaroo:test" `
        -Executable "cargo" `
        -Arguments @("test", "--release") `
        -WorkingDirectory $KANGAROO_DIR

    if ($SolveBits -gt 0) {
        if (($SolveBits -lt $MIN_PUZZLE_BITS) -or ($SolveBits -gt $MAX_PUZZLE_BITS)) {
            throw ("SolveBits must be between {0} and {1}; received {2}" -f $MIN_PUZZLE_BITS, $MAX_PUZZLE_BITS, $SolveBits)
        }
        Invoke-CheckedCommand `
            -Label ("kangaroo:solve#{0}" -f $SolveBits) `
            -Executable "cargo" `
            -Arguments @("run", "--release", "--", "solve", $SolveBits.ToString(), $Backend, $Mode) `
            -WorkingDirectory $KANGAROO_DIR
        return
    }

    Invoke-CheckedCommand `
        -Label "kangaroo:benchmark" `
        -Executable "cargo" `
        -Arguments @("run", "--release", "--", "benchmark") `
        -WorkingDirectory $KANGAROO_DIR
}

function Run-StageReport {
    Write-StageHeader "report (consolidated benchmark + cryptanalysis summary)"
    Invoke-PythonModule -StageLabel "report:summarize" -ModuleName "analysis.summarize_benchmark"
}

function Main {
    if (-not (Test-Path -LiteralPath $WORKSPACE_ROOT)) {
        throw ("Resolved workspace root does not exist: {0}" -f $WORKSPACE_ROOT)
    }

    Write-Host ("Workspace: {0} | Stage: {1} | DryRun: {2}" -f $WORKSPACE_ROOT, $Stage, [bool]$DryRun) -ForegroundColor White

    switch ($Stage) {
        "verify"   { Run-StageVerify; return }
        "stats"    { Run-StageStats; return }
        "prng"     { Run-StagePrng; return }
        "algebra"  { Run-StageAlgebra; return }
        "bkz"      { Run-StageBkz; return }
        "glv"      { Run-StageGlv; return }
        "kangaroo" { Run-StageKangaroo; return }
        "report"   { Run-StageReport; return }
        "all" {
            Run-StageVerify
            Run-StageStats
            Run-StagePrng
            Run-StageAlgebra
            Run-StageBkz
            Run-StageGlv
            Run-StageKangaroo
            Run-StageReport
            return
        }
        default {
            throw ("Unsupported stage: {0}" -f $Stage)
        }
    }
}

try {
    Main
    Write-Host ""
    Write-Host "Audit runner completed successfully." -ForegroundColor Cyan
    exit $EXIT_OK
} catch {
    Write-Error ("Audit runner failed: {0}" -f $_.Exception.Message)
    exit $EXIT_FAIL
}
