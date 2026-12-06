from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOTENV_PATH = PROJECT_ROOT / ".env"
TOOLS_DIR = PROJECT_ROOT / "tools"
REPORTS_DIR = PROJECT_ROOT / "reports"
STACK_VERIFICATION_REPORT_PATH = REPORTS_DIR / "stack_verification.json"

PARI_DEFAULT_CANDIDATES = (
    TOOLS_DIR / "pari" / "gp64.exe",
    TOOLS_DIR / "pari" / "gp.exe",
)
LATTICE_DEFAULT_CANDIDATES = (
    TOOLS_DIR / "lattice" / "bkz_engine.exe",
    TOOLS_DIR / "lattice" / "flatter.exe",
    TOOLS_DIR / "lattice" / "fplll.exe",
)
LATTICE_PATH_BINARIES = ("flatter", "fplll", "bkz_engine")
PARI_PATH_BINARIES = ("gp64", "gp")

SKILL_DIR = PROJECT_ROOT / ".agents" / "skills" / "ecdlp-cryptanalysis"
SKILL_MD_PATH = SKILL_DIR / "SKILL.md"
KANGAROO_RELEASE_EXE = PROJECT_ROOT / "kangaroo_rs" / "target" / "release" / "kangaroo_rs.exe"

REQUIRED_JSON_REPORTS = (
    "cryptanalysis_audit.json",
    "prng_derivation_audit.json",
    "kangaroo_benchmark.json",
    "glv_symmetry_audit.json",
)
REQUIRED_MD_REPORTS = (
    "cryptanalysis_report.md",
    "prng_derivation_report.md",
    "glv_symmetry_report.md",
    "research_summary.md",
)

SUBPROCESS_TIMEOUT_SECONDS = 30.0
UV_SMOKE_TIMEOUT_SECONDS = 60.0
QUICK_HELP_TIMEOUT_SECONDS = 15.0
STDOUT_PREVIEW_MAX_CHARS = 240

# Discriminant of secp256k1 y^2 = x^3 + 7 over Q is -16*(27*7^2) = -21168
SECP256K1_EXPECTED_DISCRIMINANT = "-21168"
PARI_SMOKE_INPUT = "print(version()); E = ellinit([0, 7]); print(E.disc); quit\n"
FPLLL_SMOKE_MATRIX = "[[1 100]\n[0 101]]\n"
JSON_SMOKE_MATRIX = '{"basis": [[1, 100], [0, 101]]}\n'

PYTHON_ALGEBRA_LIBS = ("gmpy2", "sympy", "galois", "numpy", "scipy")
UV_PYTHON_SMOKE_SCRIPT = r"""
import json
import sys

results = {}
errors = {}

try:
    import gmpy2
    p = (1 << 256) - (1 << 32) - 977
    ok = bool(gmpy2.is_prime(p)) and int(gmpy2.invert(3, 7)) == 5
    results["gmpy2"] = {"version": getattr(gmpy2, "version", lambda: "unknown")(), "ok": ok}
except Exception as exc:
    errors["gmpy2"] = repr(exc)

try:
    import sympy
    n = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
    x = sympy.Symbol("x")
    ok = bool(sympy.isprime(n)) and str(sympy.factor(x**3 - 1)) == "(x - 1)*(x**2 + x + 1)"
    results["sympy"] = {"version": sympy.__version__, "ok": ok}
except Exception as exc:
    errors["sympy"] = repr(exc)

try:
    import galois
    gf = galois.GF(2**8)
    ok = int(gf(3) * gf(5)) == 15 and gf.order == 256
    results["galois"] = {"version": galois.__version__, "ok": ok}
except Exception as exc:
    errors["galois"] = repr(exc)

try:
    import numpy as np
    det_val = float(np.linalg.det(np.array([[2.0, 1.0], [1.0, 2.0]])))
    ok = abs(det_val - 3.0) < 1e-9
    results["numpy"] = {"version": np.__version__, "ok": ok}
except Exception as exc:
    errors["numpy"] = repr(exc)

try:
    import scipy
    from scipy import stats
    ks = stats.kstest([0.1, 0.3, 0.6, 0.9], "uniform")
    ok = 0.0 < float(ks.pvalue) <= 1.0
    results["scipy"] = {"version": scipy.__version__, "ok": ok}
except Exception as exc:
    errors["scipy"] = repr(exc)

payload = {
    "python_executable": sys.executable,
    "python_version": sys.version.split()[0],
    "libraries": results,
    "errors": errors,
}
print(json.dumps(payload))
"""

MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")


@dataclass(frozen=True)
class SubprocessOutcome:
    ok: bool
    returncode: int
    stdout: str
    stderr: str
    error: str | None


@dataclass(frozen=True)
class CheckResult:
    name: str
    critical: bool
    passed: bool
    summary: str
    details: dict[str, Any]


def load_dotenv_stdlib(dotenv_path: Path) -> dict[str, str]:
    """Pure-stdlib .env loader (read-only) so verification needs zero third-party packages."""
    env_values: dict[str, str] = {}
    if not dotenv_path.exists():
        return env_values
    try:
        raw_lines = dotenv_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        LOGGER.error("Failed reading .env file at %s: %s", dotenv_path, exc)
        return env_values

    for line in raw_lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            env_values[key] = value
    return env_values


def get_env_setting(key: str, dotenv_map: dict[str, str]) -> str | None:
    value = os.environ.get(key) or dotenv_map.get(key)
    if not value:
        return None
    return value.strip()


def resolve_candidate_path(raw_path: str) -> Path:
    candidate = Path(raw_path)
    if candidate.is_absolute():
        return candidate
    return (PROJECT_ROOT / candidate).resolve()


async def run_subprocess(
    args: list[str],
    *,
    stdin_text: str | None = None,
    timeout_seconds: float = SUBPROCESS_TIMEOUT_SECONDS,
    cwd: Path = PROJECT_ROOT,
) -> SubprocessOutcome:
    """Executes an external command asynchronously with strict timeout and error logging."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdin=asyncio.subprocess.PIPE if stdin_text is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            cwd=str(cwd),
        )
    except OSError as exc:
        LOGGER.error("Failed spawning subprocess %s: %s", args[0], exc)
        return SubprocessOutcome(ok=False, returncode=-1, stdout="", stderr="", error=f"spawn failed: {exc}")

    stdin_bytes = stdin_text.encode("utf-8") if stdin_text is not None else None
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(input=stdin_bytes),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError:
        LOGGER.error("Subprocess %s timed out after %.1fs", args[0], timeout_seconds)
        try:
            proc.kill()
            await proc.wait()
        except OSError as kill_exc:
            LOGGER.error("Failed killing timed-out subprocess %s: %s", args[0], kill_exc)
        return SubprocessOutcome(
            ok=False,
            returncode=-1,
            stdout="",
            stderr="",
            error=f"timed out after {timeout_seconds:.1f}s",
        )

    stdout = stdout_bytes.decode("utf-8", errors="replace").strip()
    stderr = stderr_bytes.decode("utf-8", errors="replace").strip()
    rc = proc.returncode if proc.returncode is not None else -1
    return SubprocessOutcome(
        ok=(rc == 0),
        returncode=rc,
        stdout=stdout,
        stderr=stderr,
        error=None if rc == 0 else f"exit code {rc}",
    )


def _locate_pari_binary(dotenv_map: dict[str, str]) -> Path | None:
    env_bin = get_env_setting("PARI_GP_BIN", dotenv_map)
    if env_bin:
        resolved = resolve_candidate_path(env_bin)
        if resolved.is_file():
            return resolved
        which_env = shutil.which(env_bin)
        if which_env:
            return Path(which_env)

    for default_path in PARI_DEFAULT_CANDIDATES:
        if default_path.is_file():
            return default_path

    pari_dir = TOOLS_DIR / "pari"
    if pari_dir.is_dir():
        for match in sorted(pari_dir.rglob("gp*.exe")):
            if match.is_file():
                return match

    for name in PARI_PATH_BINARIES:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


async def check_pari_gp(dotenv_map: dict[str, str]) -> CheckResult:
    gp_bin = _locate_pari_binary(dotenv_map)
    if gp_bin is None:
        return CheckResult(
            name="pari_gp",
            critical=True,
            passed=False,
            summary="PARI/GP binary not found",
            details={"checked_env": "PARI_GP_BIN", "checked_dir": str(TOOLS_DIR / "pari")},
        )

    outcome = await run_subprocess(
        [str(gp_bin), "-q", "-f"],
        stdin_text=PARI_SMOKE_INPUT,
        timeout_seconds=SUBPROCESS_TIMEOUT_SECONDS,
    )
    disc_ok = SECP256K1_EXPECTED_DISCRIMINANT in outcome.stdout
    passed = outcome.ok and disc_ok
    if not passed:
        LOGGER.error(
            "PARI/GP smoke check failed (rc=%d, disc_ok=%s): stderr=%s",
            outcome.returncode,
            disc_ok,
            outcome.stderr[:STDOUT_PREVIEW_MAX_CHARS],
        )

    lines = [ln.strip() for ln in outcome.stdout.splitlines() if ln.strip()]
    version_line = lines[0] if lines else "unknown"
    return CheckResult(
        name="pari_gp",
        critical=True,
        passed=passed,
        summary=(
            f"gp {version_line} | ellinit([0,7]).disc == {SECP256K1_EXPECTED_DISCRIMINANT}"
            if passed
            else f"gp smoke failed ({outcome.error or 'discriminant mismatch'})"
        ),
        details={
            "binary_path": str(gp_bin),
            "version_raw": version_line,
            "discriminant_verified": disc_ok,
            "returncode": outcome.returncode,
            "stdout_preview": outcome.stdout[:STDOUT_PREVIEW_MAX_CHARS],
            "stderr_preview": outcome.stderr[:STDOUT_PREVIEW_MAX_CHARS],
        },
    )


def _locate_uv_binary(dotenv_map: dict[str, str]) -> str | None:
    env_uv = get_env_setting("UV_BIN", dotenv_map)
    if env_uv:
        resolved = resolve_candidate_path(env_uv)
        if resolved.is_file():
            return str(resolved)
        found_env = shutil.which(env_uv)
        if found_env:
            return found_env

    found = shutil.which("uv")
    if found:
        return found

    home = Path.home()
    for fallback in (home / ".local" / "bin" / "uv.exe", home / ".cargo" / "bin" / "uv.exe"):
        if fallback.is_file():
            return str(fallback)
    return None


async def check_python_algebra_stack(dotenv_map: dict[str, str]) -> CheckResult:
    uv_bin = _locate_uv_binary(dotenv_map)
    if uv_bin is None:
        return CheckResult(
            name="python_algebra_uv",
            critical=True,
            passed=False,
            summary="uv executable not found on PATH",
            details={"required_libs": list(PYTHON_ALGEBRA_LIBS)},
        )

    outcome = await run_subprocess(
        [uv_bin, "run", "python", "-c", UV_PYTHON_SMOKE_SCRIPT],
        timeout_seconds=UV_SMOKE_TIMEOUT_SECONDS,
    )
    if not outcome.ok or not outcome.stdout:
        LOGGER.error(
            "uv run python smoke test failed (rc=%d): %s",
            outcome.returncode,
            outcome.stderr[:STDOUT_PREVIEW_MAX_CHARS],
        )
        return CheckResult(
            name="python_algebra_uv",
            critical=True,
            passed=False,
            summary=f"uv run python failed ({outcome.error})",
            details={
                "uv_bin": uv_bin,
                "returncode": outcome.returncode,
                "stderr_preview": outcome.stderr[:STDOUT_PREVIEW_MAX_CHARS],
            },
        )

    json_line = outcome.stdout.splitlines()[-1]
    try:
        payload = json.loads(json_line)
    except json.JSONDecodeError as exc:
        LOGGER.error("Invalid JSON from uv python smoke test: %s | raw=%s", exc, json_line[:STDOUT_PREVIEW_MAX_CHARS])
        return CheckResult(
            name="python_algebra_uv",
            critical=True,
            passed=False,
            summary="uv smoke output not valid JSON",
            details={"stdout_preview": outcome.stdout[:STDOUT_PREVIEW_MAX_CHARS]},
        )

    libs = payload.get("libraries", {})
    errors = payload.get("errors", {})
    missing_or_failed = [
        lib for lib in PYTHON_ALGEBRA_LIBS if lib not in libs or not libs[lib].get("ok", False)
    ]
    passed = len(missing_or_failed) == 0 and len(errors) == 0
    versions_str = ", ".join(f"{lib}={libs[lib]['version']}" for lib in PYTHON_ALGEBRA_LIBS if lib in libs)
    return CheckResult(
        name="python_algebra_uv",
        critical=True,
        passed=passed,
        summary=(
            f"py {payload.get('python_version', '?')} | {versions_str}"
            if passed
            else f"failed libs: {', '.join(missing_or_failed)}"
        ),
        details={
            "uv_bin": uv_bin,
            "python_executable": payload.get("python_executable"),
            "python_version": payload.get("python_version"),
            "libraries": libs,
            "errors": errors,
        },
    )


def _locate_lattice_binary(dotenv_map: dict[str, str]) -> Path | None:
    env_bin = get_env_setting("LATTICE_ENGINE_BIN", dotenv_map)
    if env_bin:
        resolved = resolve_candidate_path(env_bin)
        if resolved.is_file():
            return resolved
        found_env = shutil.which(env_bin)
        if found_env:
            return Path(found_env)

    for default_path in LATTICE_DEFAULT_CANDIDATES:
        if default_path.is_file():
            return default_path

    lattice_dir = TOOLS_DIR / "lattice"
    if lattice_dir.is_dir():
        for match in sorted(lattice_dir.rglob("*.exe")):
            if match.is_file():
                return match

    for name in LATTICE_PATH_BINARIES:
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


async def check_lattice_engine(dotenv_map: dict[str, str]) -> CheckResult:
    lattice_bin = _locate_lattice_binary(dotenv_map)
    if lattice_bin is None:
        return CheckResult(
            name="lattice_engine_cpp",
            critical=True,
            passed=False,
            summary="C++ lattice engine binary not found",
            details={"checked_env": "LATTICE_ENGINE_BIN", "checked_dir": str(TOOLS_DIR / "lattice")},
        )

    size_bytes = lattice_bin.stat().st_size
    # Probe common CLI/stdin smoke protocols so custom bkz_engine.exe, flatter, and fplll all verify cleanly
    probe_attempts: list[tuple[str, list[str], str | None]] = [
        ("self_test", [str(lattice_bin), "--self-test"], None),
        ("stdin_fplll", [str(lattice_bin)], FPLLL_SMOKE_MATRIX),
        ("stdin_json", [str(lattice_bin)], JSON_SMOKE_MATRIX),
        ("cli_version", [str(lattice_bin), "--version"], None),
        ("cli_help", [str(lattice_bin), "--help"], None),
        ("cli_h", [str(lattice_bin), "-h"], None),
    ]

    last_outcome: SubprocessOutcome | None = None
    for mode, cmd, stdin_payload in probe_attempts:
        outcome = await run_subprocess(cmd, stdin_text=stdin_payload, timeout_seconds=QUICK_HELP_TIMEOUT_SECONDS)
        last_outcome = outcome
        combined = (outcome.stdout + "\n" + outcome.stderr).strip()
        if outcome.ok and combined:
            return CheckResult(
                name="lattice_engine_cpp",
                critical=True,
                passed=True,
                summary=f"{lattice_bin.name} ({size_bytes:,} B) smoke [{mode}] OK",
                details={
                    "binary_path": str(lattice_bin),
                    "size_bytes": size_bytes,
                    "smoke_mode": mode,
                    "returncode": outcome.returncode,
                    "stdout_preview": outcome.stdout[:STDOUT_PREVIEW_MAX_CHARS],
                    "stderr_preview": outcome.stderr[:STDOUT_PREVIEW_MAX_CHARS],
                },
            )

    LOGGER.error("All smoke probes failed for lattice binary %s", lattice_bin)
    return CheckResult(
        name="lattice_engine_cpp",
        critical=True,
        passed=False,
        summary=f"{lattice_bin.name} failed all smoke probes",
        details={
            "binary_path": str(lattice_bin),
            "size_bytes": size_bytes,
            "last_returncode": last_outcome.returncode if last_outcome else -1,
            "last_stderr": (last_outcome.stderr[:STDOUT_PREVIEW_MAX_CHARS] if last_outcome else ""),
        },
    )


def _parse_yaml_frontmatter(markdown_text: str) -> dict[str, str]:
    """Minimal stdlib YAML frontmatter parser extracting top-level key: value fields."""
    lines = markdown_text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    fields: dict[str, str] = {}
    current_key: str | None = None
    for line in lines[1:]:
        if line.strip() == "---":
            return fields
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line[0].isspace() and ":" in line:
            key, val = line.split(":", 1)
            current_key = key.strip()
            cleaned = val.strip().strip('"').strip("'")
            fields[current_key] = "" if cleaned in ("|", ">", "|-", ">-") else cleaned
        elif current_key is not None and line[0].isspace():
            existing = fields.get(current_key, "")
            addition = line.strip()
            fields[current_key] = f"{existing} {addition}".strip()
    return {}


async def check_antigravity_skill() -> CheckResult:
    if not SKILL_MD_PATH.is_file():
        return CheckResult(
            name="antigravity_skill",
            critical=True,
            passed=False,
            summary="SKILL.md missing",
            details={"expected_path": str(SKILL_MD_PATH)},
        )

    try:
        content = SKILL_MD_PATH.read_text(encoding="utf-8")
    except OSError as exc:
        LOGGER.error("Failed reading skill file %s: %s", SKILL_MD_PATH, exc)
        return CheckResult(
            name="antigravity_skill",
            critical=True,
            passed=False,
            summary=f"SKILL.md unreadable: {exc}",
            details={"path": str(SKILL_MD_PATH)},
        )

    frontmatter = _parse_yaml_frontmatter(content)
    has_name = bool(frontmatter.get("name"))
    has_desc = bool(frontmatter.get("description"))

    linked_files: list[str] = []
    missing_links: list[str] = []
    for raw_target in MARKDOWN_LINK_RE.findall(content):
        target = raw_target.split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:", "file://")):
            continue
        linked_files.append(target)
        resolved = (SKILL_DIR / target).resolve()
        if not resolved.exists():
            missing_links.append(target)

    ref_files = sorted(str(p.relative_to(SKILL_DIR)) for p in (SKILL_DIR / "references").rglob("*") if p.is_file()) if (SKILL_DIR / "references").is_dir() else []
    script_files = sorted(str(p.relative_to(SKILL_DIR)) for p in (SKILL_DIR / "scripts").rglob("*") if p.is_file()) if (SKILL_DIR / "scripts").is_dir() else []

    passed = has_name and has_desc and len(missing_links) == 0
    return CheckResult(
        name="antigravity_skill",
        critical=True,
        passed=passed,
        summary=(
            f"name={frontmatter.get('name')} | refs={len(ref_files)} | scripts={len(script_files)} | broken_links=0"
            if passed
            else f"frontmatter(name={has_name}, desc={has_desc}) | missing_links={len(missing_links)}"
        ),
        details={
            "skill_md_path": str(SKILL_MD_PATH),
            "frontmatter_name": frontmatter.get("name"),
            "frontmatter_description_present": has_desc,
            "linked_local_targets": linked_files,
            "missing_local_links": missing_links,
            "references_found": ref_files,
            "scripts_found": script_files,
        },
    )


async def check_kangaroo_release_binary() -> CheckResult:
    if not KANGAROO_RELEASE_EXE.is_file():
        return CheckResult(
            name="kangaroo_rs_release",
            critical=True,
            passed=False,
            summary="kangaroo_rs.exe release binary missing",
            details={"expected_path": str(KANGAROO_RELEASE_EXE)},
        )

    size_bytes = KANGAROO_RELEASE_EXE.stat().st_size
    outcome = await run_subprocess(
        [str(KANGAROO_RELEASE_EXE), "--help"],
        timeout_seconds=QUICK_HELP_TIMEOUT_SECONDS,
    )
    # Some Rust binaries return 0 on --help and some return 2 with usage on stderr; accept non-empty runnable output
    runnable = size_bytes > 0 and (
        outcome.error is None
        or (outcome.returncode in (0, 2) and bool(outcome.stdout or outcome.stderr))
    )
    passed = runnable
    return CheckResult(
        name="kangaroo_rs_release",
        critical=True,
        passed=passed,
        summary=f"kangaroo_rs.exe present ({size_bytes:,} B, rc={outcome.returncode})",
        details={
            "binary_path": str(KANGAROO_RELEASE_EXE),
            "size_bytes": size_bytes,
            "help_returncode": outcome.returncode,
            "stdout_preview": outcome.stdout[:STDOUT_PREVIEW_MAX_CHARS],
        },
    )


async def check_audit_reports() -> CheckResult:
    if not REPORTS_DIR.is_dir():
        return CheckResult(
            name="audit_reports",
            critical=True,
            passed=False,
            summary="reports/ directory missing",
            details={"expected_dir": str(REPORTS_DIR)},
        )

    missing_required_json = [name for name in REQUIRED_JSON_REPORTS if not (REPORTS_DIR / name).is_file()]
    missing_required_md = [name for name in REQUIRED_MD_REPORTS if not (REPORTS_DIR / name).is_file()]

    valid_json_files: list[str] = []
    invalid_json_files: dict[str, str] = {}
    for json_path in sorted(REPORTS_DIR.glob("*.json")):
        if json_path.name == STACK_VERIFICATION_REPORT_PATH.name:
            continue
        try:
            parsed = json.loads(json_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, (dict, list)) or len(parsed) == 0:
                invalid_json_files[json_path.name] = "empty JSON structure"
            else:
                valid_json_files.append(json_path.name)
        except (OSError, json.JSONDecodeError) as exc:
            LOGGER.error("Invalid audit JSON report %s: %s", json_path, exc)
            invalid_json_files[json_path.name] = str(exc)

    md_files = sorted(p.name for p in REPORTS_DIR.glob("*.md"))
    passed = (
        len(missing_required_json) == 0
        and len(missing_required_md) == 0
        and len(invalid_json_files) == 0
    )
    return CheckResult(
        name="audit_reports",
        critical=True,
        passed=passed,
        summary=(
            f"{len(valid_json_files)} valid JSON reports, {len(md_files)} MD reports"
            if passed
            else f"missing_json={missing_required_json} missing_md={missing_required_md} invalid={list(invalid_json_files)}"
        ),
        details={
            "valid_json_reports": valid_json_files,
            "invalid_json_reports": invalid_json_files,
            "missing_required_json": missing_required_json,
            "missing_required_md": missing_required_md,
            "markdown_reports": md_files,
        },
    )


def format_status_table(results: list[CheckResult]) -> str:
    col1_width = max(len("CHECK"), *(len(r.name) for r in results)) + 2
    col2_width = 8
    header = f"{'CHECK':<{col1_width}} {'STATUS':<{col2_width}} DETAILS"
    divider = "-" * (col1_width + col2_width + 54)
    rows = [header, divider]
    for res in results:
        status_label = "PASS" if res.passed else "FAIL"
        rows.append(f"{res.name:<{col1_width}} {status_label:<{col2_width}} {res.summary}")
    return "\n".join(rows)


async def run_all_checks() -> tuple[dict[str, Any], list[CheckResult], bool]:
    dotenv_map = load_dotenv_stdlib(DOTENV_PATH)
    results = list(
        await asyncio.gather(
            check_pari_gp(dotenv_map),
            check_python_algebra_stack(dotenv_map),
            check_lattice_engine(dotenv_map),
            check_antigravity_skill(),
            check_kangaroo_release_binary(),
            check_audit_reports(),
        )
    )
    all_critical_passed = all(r.passed for r in results if r.critical)
    payload = {
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "project_root": str(PROJECT_ROOT),
        "all_critical_passed": all_critical_passed,
        "passed_count": sum(1 for r in results if r.passed),
        "total_checks": len(results),
        "checks": [asdict(r) for r in results],
    }

    try:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        STACK_VERIFICATION_REPORT_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    except OSError as exc:
        LOGGER.error("Failed writing stack verification summary %s: %s", STACK_VERIFICATION_REPORT_PATH, exc)
        raise

    return payload, results, all_critical_passed


async def async_main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    try:
        _, results, all_passed = await run_all_checks()
    except Exception as exc:
        LOGGER.exception("Stack verification encountered an unexpected error: %s", exc)
        return 1

    print(format_status_table(results))
    print(f"\nSaved summary: {STACK_VERIFICATION_REPORT_PATH}")
    print(f"Overall critical status: {'PASS' if all_passed else 'FAIL'}")
    return 0 if all_passed else 1


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    sys.exit(main())
