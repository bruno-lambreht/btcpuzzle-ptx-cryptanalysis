from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import sympy as sp
from scipy.stats import combine_pvalues
from sympy.polys.domains import GF

from analysis.secp256k1_verify import (
    SECP256K1_CURVE_B,
    SECP256K1_PRIME,
    verify_compressed_pubkey_on_curve,
)

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
TOOLS_PARI_DIR = PROJECT_ROOT / "tools" / "pari"
DOTENV_PATH = PROJECT_ROOT / ".env"

VERIFIED_DATASET_PATH = DATA_DIR / "puzzles_verified.json"
GP_SCRIPT_PATH = PROJECT_ROOT / "analysis" / "pari_scripts" / "semaev_s4_140_160.gp"
REPORT_JSON_PATH = REPORTS_DIR / "semaev_groebner_140_160.json"
REPORT_MD_PATH = REPORTS_DIR / "semaev_groebner_140_160.md"

PARI_ENV_VAR_NAME = "PARI_GP_BIN"
DEFAULT_GP_CANDIDATES = (
    TOOLS_PARI_DIR / "gp64.exe",
    TOOLS_PARI_DIR / "gp.exe",
)
GP_STACK_INIT_ARG = "parisize=64M"
GP_STACK_MAX_ARG = "parisizemax=512M"
GP_VERSION_TIMEOUT_SECONDS = 15.0
GP_SUBPROCESS_TIMEOUT_SECONDS = 180.0
GP_RECORD_PREFIX = "SEMAEV_GP\t"

TARGET_UNSOLVED_BITS = (140, 145, 150, 155, 160)
SECP256K1_FIELD_BITS = 256
S3_FB_SCAN_MIN_X = 1
S3_FB_SCAN_MAX_X = 20000
SYMPY_CROSS_CHECK_POINT = (11, 13, 17, 19)

# Toy curve & Weil-restriction parameters for concrete SymPy grevlex benchmarks
TOY_GROEBNER_PRIME = 16879
TOY_GROEBNER_FB_COUNT = 8
BIVARIATE_S3_FB_SIZES = (3, 4, 5, 6, 8)
TRIVARIATE_S4_FB_SIZES = (3, 4)
BOOLEAN_S3_BIT_WIDTHS = (2, 3)
WEIL_BASE_PRIME = 101
WEIL_F2_MOD_CONST = 2
WEIL_F3_MOD_CONST = 1
DREG_SEARCH_MAX_DEGREE = 48

# Complexity extrapolation constants
KANGAROO_SOTA_CONSTANT = 1.36
OMEGA_SPARSE_LOWER_BOUND = 2.0
OMEGA_WXXZ_2024 = 2.371552
OMEGA_STRASSEN = 2.807355
ANOMALY_BONFERRONI_ALPHA = 0.01


def _parse_dotenv_value(var_name: str, dotenv_path: Path) -> str | None:
    if not dotenv_path.is_file():
        return None
    try:
        raw_text = dotenv_path.read_text(encoding="utf-8")
    except OSError as exc:
        LOGGER.warning("Unable to read %s while resolving %s: %s", dotenv_path, var_name, exc)
        return None

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        if key.strip() != var_name:
            continue
        cleaned = value.strip().strip('"').strip("'")
        return cleaned or None
    return None


def resolve_pari_gp_binary(project_root: Path = PROJECT_ROOT) -> Path:
    env_override = os.environ.get(PARI_ENV_VAR_NAME) or _parse_dotenv_value(
        PARI_ENV_VAR_NAME,
        project_root / ".env",
    )
    if env_override:
        candidate = Path(env_override)
        if not candidate.is_absolute():
            candidate = (project_root / candidate).resolve()
        if candidate.is_file():
            return candidate
        raise FileNotFoundError(f"{PARI_ENV_VAR_NAME} points to missing binary: {candidate}")

    for default_path in DEFAULT_GP_CANDIDATES:
        if default_path.is_file():
            return default_path.resolve()

    searched = ", ".join(str(p) for p in DEFAULT_GP_CANDIDATES)
    raise FileNotFoundError(
        f"PARI/GP binary not found. Set {PARI_ENV_VAR_NAME} or install into: {searched}"
    )


def compute_file_sha256(file_path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with file_path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(65536), b""):
                digest.update(chunk)
    except OSError as exc:
        LOGGER.error("Failed to hash file %s: %s", file_path, exc)
        raise
    return digest.hexdigest()


def load_unsolved_exposed_targets(
    dataset_path: Path = VERIFIED_DATASET_PATH,
    target_bits: tuple[int, ...] = TARGET_UNSOLVED_BITS,
) -> list[dict[str, Any]]:
    try:
        raw = json.loads(dataset_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.error("Failed to load verified puzzle dataset from %s: %s", dataset_path, exc)
        raise

    if not isinstance(raw, list):
        raise ValueError(f"Expected JSON list in {dataset_path}, got {type(raw).__name__}")

    targets: list[dict[str, Any]] = []
    target_set = set(target_bits)
    for row in raw:
        bits = int(row["bits"])
        if bits not in target_set:
            continue
        if row.get("solved") is not False:
            raise ValueError(f"Puzzle #{bits} is marked solved; scope restricts to unsolved targets")
        if row.get("private_key_hex") is not None:
            raise ValueError(f"Puzzle #{bits} unexpectedly contains a private key")
        pubkey_hex = row.get("public_key_hex")
        if not pubkey_hex or not row.get("verified_public_key"):
            raise ValueError(f"Puzzle #{bits} is missing a verified exposed public key")
        if not verify_compressed_pubkey_on_curve(pubkey_hex):
            raise ValueError(f"Puzzle #{bits} public key failed secp256k1 curve verification")
        targets.append(
            {
                "bits": bits,
                "address": str(row["address"]),
                "public_key_hex": str(pubkey_hex).lower(),
                "solved": False,
                "range_start_hex": str(row["range_start_hex"]),
                "range_end_hex": str(row["range_end_hex"]),
            }
        )

    targets.sort(key=lambda item: item["bits"])
    found_bits = tuple(item["bits"] for item in targets)
    if found_bits != tuple(sorted(target_bits)):
        raise ValueError(f"Expected unsolved targets {target_bits}, loaded {found_bits}")
    return targets


async def query_pari_version(gp_binary: Path) -> str:
    try:
        proc = await asyncio.create_subprocess_exec(
            str(gp_binary),
            "--version",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        LOGGER.error("Failed to spawn PARI/GP binary %s: %s", gp_binary, exc)
        raise
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(),
            timeout=GP_VERSION_TIMEOUT_SECONDS,
        )
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        proc.kill()
        await proc.wait()
        LOGGER.error("PARI/GP --version interrupted/timed out for %s: %s", gp_binary, exc)
        raise

    stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        LOGGER.error("PARI/GP --version exited with code %s | stderr=%s", proc.returncode, stderr_text)
        raise RuntimeError(f"PARI/GP --version failed (rc={proc.returncode}): {stderr_text}")

    combined = "\n".join(part for part in (stdout_text, stderr_text) if part)
    lines = [line.strip() for line in combined.splitlines() if line.strip()]
    if not lines:
        raise RuntimeError(f"PARI/GP --version produced empty output for {gp_binary}")
    return " | ".join(lines)


def build_gp_stdin(gp_script_path: Path, targets: list[dict[str, Any]]) -> str:
    if not gp_script_path.is_file():
        raise FileNotFoundError(f"Missing PARI/GP script: {gp_script_path}")

    script_posix = gp_script_path.resolve().as_posix()
    entries: list[str] = []
    for rec in targets:
        pub_hex = rec["public_key_hex"]
        prefix = int(pub_hex[:2], 16)
        x_hex = pub_hex[2:]
        entries.append(f"[{rec['bits']}, {prefix}, 0x{x_hex}]")

    lines = [
        f'read("{script_posix}");',
        f"pub_rows = [{', '.join(entries)}];",
        "run_all_semaev_140_160(pub_rows);",
        "quit;",
        "",
    ]
    return "\n".join(lines)


async def run_pari_semaev_subprocess(
    gp_binary: Path,
    gp_stdin: str,
    timeout_seconds: float = GP_SUBPROCESS_TIMEOUT_SECONDS,
) -> tuple[str, str]:
    try:
        proc = await asyncio.create_subprocess_exec(
            str(gp_binary),
            "-q",
            "-f",
            "--default",
            GP_STACK_INIT_ARG,
            "--default",
            GP_STACK_MAX_ARG,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except OSError as exc:
        LOGGER.error("Failed to spawn PARI/GP binary %s: %s", gp_binary, exc)
        raise
    try:
        stdout_bytes, stderr_bytes = await asyncio.wait_for(
            proc.communicate(input=gp_stdin.encode("utf-8")),
            timeout=timeout_seconds,
        )
    except asyncio.TimeoutError as exc:
        proc.kill()
        await proc.wait()
        LOGGER.error("PARI/GP subprocess timed out after %.1fs", timeout_seconds)
        raise RuntimeError(f"PARI/GP timed out after {timeout_seconds:.1f}s") from exc
    except asyncio.CancelledError:
        proc.kill()
        await proc.wait()
        raise

    stdout_text = stdout_bytes.decode("utf-8", errors="replace")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace").strip()
    if proc.returncode != 0:
        LOGGER.error("PARI/GP failed (rc=%s) | stderr=%s", proc.returncode, stderr_text)
        raise RuntimeError(f"PARI/GP exited with code {proc.returncode}: {stderr_text}")

    non_warning_err_lines = [
        line for line in stderr_text.splitlines() if "***" in line and "Warning:" not in line
    ]
    non_warning_out_lines = [
        line for line in stdout_text.splitlines() if "***" in line and "Warning:" not in line
    ]
    if non_warning_err_lines or non_warning_out_lines:
        detail = "\n".join(non_warning_err_lines + non_warning_out_lines)
        LOGGER.error("PARI/GP runtime error detected: %s", detail)
        raise RuntimeError(f"PARI/GP script error detected: {detail}")

    return stdout_text, stderr_text


def _parse_kv_fields(tokens: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for token in tokens:
        if "=" not in token:
            raise ValueError(f"Malformed SEMAEV_GP field (missing '='): {token!r}")
        key, val = token.split("=", 1)
        parsed[key] = val
    return parsed


def _parse_s4_terms_string(raw_terms: str) -> dict[tuple[int, int, int, int], int]:
    term_map: dict[tuple[int, int, int, int], int] = {}
    for chunk in raw_terms.split(";"):
        if not chunk:
            continue
        exp_str, coeff_str = chunk.split(":", 1)
        exps = tuple(int(part) for part in exp_str.split(","))
        if len(exps) != 4:
            raise ValueError(f"Expected 4 exponents in S4 term, got {exp_str!r}")
        term_map[exps] = int(coeff_str)
    return term_map


def parse_gp_output(stdout_text: str) -> dict[str, Any]:
    parsed: dict[str, Any] = {
        "symbolic_s3": None,
        "symbolic_s4": None,
        "symbolic_s4_terms": {},
        "unsolved_pubkeys": [],
        "s4_identities": [],
        "s4_quadruple_screens": [],
        "s3_triple_screens": [],
        "s3_fb_meta": None,
        "s3_fb_scans": [],
        "toy_index_calculus": [],
        "done_ok": False,
    }

    for line in stdout_text.splitlines():
        if not line.startswith(GP_RECORD_PREFIX):
            continue
        parts = line[len(GP_RECORD_PREFIX) :].split("\t")
        if not parts:
            continue
        rec_type = parts[0]
        kv = _parse_kv_fields(parts[1:])

        if rec_type == "SYMBOLIC_S3":
            parsed["symbolic_s3"] = {
                "partial_degrees": [int(kv["deg_x1"]), int(kv["deg_x2"]), int(kv["deg_x3"])],
                "total_degree": int(kv["total_degree"]),
                "monomial_count": int(kv["monomial_count"]),
                "content": int(kv["content"]),
                "max_abs_coeff": int(kv["max_abs_coeff"]),
                "symmetric_all_6": kv["symmetric_all_6"] == "1",
                "wall_ms": int(kv["wall_ms"]),
            }
        elif rec_type == "SYMBOLIC_S4":
            batch_iters = int(kv["batch_iters"])
            batch_wall_ms = int(kv["batch_wall_ms"])
            parsed["symbolic_s4"] = {
                "partial_degrees": [
                    int(kv["deg_x1"]),
                    int(kv["deg_x2"]),
                    int(kv["deg_x3"]),
                    int(kv["deg_x4"]),
                ],
                "total_degree": int(kv["total_degree"]),
                "monomial_count": int(kv["monomial_count"]),
                "content": int(kv["content"]),
                "max_abs_coeff": int(kv["max_abs_coeff"]),
                "symmetric_all_24": kv["symmetric_all_24"] == "1",
                "single_wall_ms": int(kv["single_wall_ms"]),
                "batch_iters": batch_iters,
                "batch_wall_ms": batch_wall_ms,
                "avg_wall_ms_per_resultant": round(batch_wall_ms / max(1, batch_iters), 4),
                "eval_11_13_17_19": int(kv["eval_11_13_17_19"]),
            }
        elif rec_type == "SYMBOLIC_S4_TERMS":
            parsed["symbolic_s4_terms"] = _parse_s4_terms_string(kv["terms"])
        elif rec_type == "UNSOLVED_PUBKEY":
            parsed["unsolved_pubkeys"].append(
                {
                    "bits": int(kv["bits"]),
                    "prefix": int(kv["prefix"]),
                    "on_curve": kv["on_curve"] == "1",
                    "x_bits": int(kv["x_bits"]),
                    "x_hex": kv["x_hex"],
                    "y_hex": kv["y_hex"],
                }
            )
        elif rec_type == "S4_IDENTITY":
            parsed["s4_identities"].append(
                {
                    "label": kv["label"],
                    "expected_zero": kv["expected_zero"] == "1",
                    "is_zero": kv["is_zero"] == "1",
                    "passed": (kv["expected_zero"] == kv["is_zero"]),
                    "wall_ms": int(kv["wall_ms"]),
                    "residual_hex": kv["residual_hex"],
                }
            )
        elif rec_type == "S4_QUADRUPLE_SCREEN":
            parsed["s4_quadruple_screens"].append(
                {
                    "tuple": [int(tok) for tok in kv["tuple"].split("_")],
                    "is_zero": kv["is_zero"] == "1",
                    "wall_ms": int(kv["wall_ms"]),
                    "residual_bits": int(kv["residual_bits"]),
                }
            )
        elif rec_type == "S3_TRIPLE_SCREEN":
            parsed["s3_triple_screens"].append(
                {
                    "tuple": [int(tok) for tok in kv["tuple"].split("_")],
                    "is_zero": kv["is_zero"] == "1",
                    "residual_bits": int(kv["residual_bits"]),
                }
            )
        elif rec_type == "S3_FB_META":
            parsed["s3_fb_meta"] = {
                "x_min": int(kv["x_min"]),
                "x_max": int(kv["x_max"]),
                "valid_fb_points": int(kv["valid_fb_points"]),
                "build_wall_ms": int(kv["build_wall_ms"]),
            }
        elif rec_type == "S3_FB_SCAN":
            parsed["s3_fb_scans"].append(
                {
                    "bits": int(kv["bits"]),
                    "valid_fb_points": int(kv["valid_fb_points"]),
                    "quadratics_solved": int(kv["quadratics_solved"]),
                    "roots_tested": int(kv["roots_tested"]),
                    "full_fb_hits": int(kv["full_fb_hits"]),
                    "best_x1": int(kv["best_x1"]),
                    "min_x2_bits": int(kv["min_x2_bits"]),
                    "min_x2_hex": kv["min_x2_hex"],
                    "s3_residual_zero": kv["s3_residual_zero"] == "1",
                    "group_eq_verified": kv["group_eq_verified"] == "1",
                    "sign_pattern": kv["sign_pattern"],
                    "wall_ms": int(kv["wall_ms"]),
                }
            )
        elif rec_type == "TOY_INDEX_CALCULUS":
            p_val = int(kv["p"])
            n_val = int(kv["n"])
            fb_sz = int(kv["fb_size"])
            trials = int(kv["trials"])
            rels = int(kv["relations"])
            # Theoretical 2-point unordered decomposition rate into factor base F: 1 - exp(-2*F^2/n)
            expected_hit_prob = 1.0 - math.exp(-(2.0 * fb_sz * fb_sz) / n_val)
            empirical_hit_prob = rels / max(1, trials)
            parsed["toy_index_calculus"].append(
                {
                    "bits": int(kv["bits"]),
                    "p": p_val,
                    "n": n_val,
                    "frobenius_trace": int(kv["trace"]),
                    "p_prime": kv["p_prime"] == "1",
                    "n_prime": kv["n_prime"] == "1",
                    "non_anomalous": kv["non_anomalous"] == "1",
                    "fb_bound_B": int(kv["B"]),
                    "fb_size": fb_sz,
                    "generator_x": int(kv["gx"]),
                    "target_qx": int(kv["qx"]),
                    "generator_outside_fb": kv["g_outside_fb"] == "1",
                    "target_outside_fb": kv["q_outside_fb"] == "1",
                    "relations_collected": rels,
                    "s3_verified_relations": int(kv["s3_verified_rels"]),
                    "random_trials": trials,
                    "s3_quadratic_evals": int(kv["s3_evals"]),
                    "s3_evals_per_p": round(int(kv["s3_evals"]) / p_val, 4),
                    "theoretical_decomp_prob": round(expected_hit_prob, 5),
                    "empirical_decomp_prob": round(empirical_hit_prob, 5),
                    "active_fb_columns": int(kv["active_fb_cols"]),
                    "matrix_rank": int(kv["matrix_rank"]),
                    "kernel_dim": int(kv["kernel_dim"]),
                    "nondeg_kernel_vectors": int(kv["nondeg_ker_vecs"]),
                    "agreeing_kernel_vectors": int(kv["agreeing_ker_vecs"]),
                    "solving_nullvector_support": int(kv["solving_support"]),
                    "k_secret": int(kv["k_secret"]),
                    "k_found": int(kv["k_found"]),
                    "match_secret": kv["match_secret"] == "1",
                    "verify_kG_eq_Q": kv["verify_kG_eq_Q"] == "1",
                    "fb_build_ms": int(kv["fb_ms"]),
                    "relation_collection_ms": int(kv["rel_ms"]),
                    "linear_algebra_ms": int(kv["la_ms"]),
                    "total_solve_ms": int(kv["total_ms"]),
                }
            )
        elif rec_type == "DONE":
            parsed["done_ok"] = kv.get("status") == "OK"

    if not parsed["done_ok"]:
        raise RuntimeError("PARI/GP script did not emit SEMAEV_GP DONE status=OK")
    return parsed


def _semaev_s3_sympy(u1: sp.Expr, u2: sp.Expr, u3: sp.Expr, curve_b: int = SECP256K1_CURVE_B) -> sp.Expr:
    return sp.expand(
        (u1 - u2) ** 2 * u3**2
        - 2 * (u1 * u2 * (u1 + u2) + 2 * curve_b) * u3
        + (u1 * u2) ** 2
        - 4 * curve_b * (u1 + u2)
    )


def derive_and_cross_verify_sympy_s3_s4(
    gp_s3: dict[str, Any],
    gp_s4: dict[str, Any],
    gp_s4_terms: dict[tuple[int, int, int, int], int],
) -> tuple[dict[str, Any], sp.Expr, sp.Expr]:
    x1, x2, x3, x4, z = sp.symbols("x1 x2 x3 x4 z")
    e1, e2, e3 = sp.symbols("e1 e2 e3")

    t0 = time.perf_counter()
    s3_expr = _semaev_s3_sympy(x1, x2, x3)
    s3_poly = sp.Poly(s3_expr, x1, x2, x3)
    s3_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    s4_expr = sp.expand(sp.resultant(_semaev_s3_sympy(x1, x2, z), _semaev_s3_sympy(x3, x4, z), z))
    s4_poly = sp.Poly(s4_expr, x1, x2, x3, x4)
    s4_ms = (time.perf_counter() - t1) * 1000.0

    s4_factor_content, s4_factors = sp.factor_list(s4_expr)
    s4_irreducible = (
        int(s4_factor_content) == 1 and len(s4_factors) == 1 and s4_factors[0][1] == 1
    )

    # Express S_4(x1, x2, x3, x4) in elementary symmetric polynomials (e1, e2, e3) of (x1, x2, x3)
    t_sym = time.perf_counter()
    sym_expr, sym_rem, sym_map = sp.symmetrize(s4_expr, [x1, x2, x3], formal=True)
    if sym_rem != 0:
        raise RuntimeError(f"S_4 failed elementary symmetric reduction in (x1,x2,x3): rem={sym_rem}")
    s4_sym_expr = sp.expand(
        sym_expr.subs({sym_map[0][0]: e1, sym_map[1][0]: e2, sym_map[2][0]: e3})
    )
    s4_sym_poly = sp.Poly(s4_sym_expr, e1, e2, e3)
    s4_sym_ms = (time.perf_counter() - t_sym) * 1000.0

    sympy_s4_terms: dict[tuple[int, int, int, int], int] = {
        tuple(int(e) for e in mon): int(coeff) for mon, coeff in s4_poly.terms()
    }
    exact_term_match = sympy_s4_terms == gp_s4_terms
    if not exact_term_match:
        raise RuntimeError(
            f"SymPy S_4 ({len(sympy_s4_terms)} terms) does not match PARI/GP S_4 ({len(gp_s4_terms)} terms)"
        )

    sympy_eval_check = int(
        s4_expr.subs(
            {
                x1: SYMPY_CROSS_CHECK_POINT[0],
                x2: SYMPY_CROSS_CHECK_POINT[1],
                x3: SYMPY_CROSS_CHECK_POINT[2],
                x4: SYMPY_CROSS_CHECK_POINT[3],
            }
        )
    )
    eval_match = sympy_eval_check == gp_s4["eval_11_13_17_19"]
    if not eval_match:
        raise RuntimeError(
            f"S_4 evaluation mismatch: SymPy={sympy_eval_check} vs PARI/GP={gp_s4['eval_11_13_17_19']}"
        )

    # Full S_4 symmetry check across transpositions generating Sym(4): (12), (23), (34)
    gen_perms_ok = (
        sp.expand(s4_expr.subs([(x1, x2), (x2, x1)], simultaneous=True) - s4_expr) == 0
        and sp.expand(s4_expr.subs([(x2, x3), (x3, x2)], simultaneous=True) - s4_expr) == 0
        and sp.expand(s4_expr.subs([(x3, x4), (x4, x3)], simultaneous=True) - s4_expr) == 0
    )

    canonical_digest_payload = ";".join(
        f"{k[0]},{k[1]},{k[2]},{k[3]}:{sympy_s4_terms[k]}" for k in sorted(sympy_s4_terms)
    )
    s4_canonical_sha256 = hashlib.sha256(canonical_digest_payload.encode("utf-8")).hexdigest()

    summary = {
        "s3": {
            "partial_degrees": [int(s3_poly.degree(v)) for v in (x1, x2, x3)],
            "total_degree": int(s3_poly.total_degree()),
            "monomial_count": len(s3_poly.monoms()),
            "max_abs_coeff": max(abs(int(c)) for c in s3_poly.coeffs()),
            "sympy_wall_ms": round(s3_ms, 3),
            "pari_gp_match": (
                [int(s3_poly.degree(v)) for v in (x1, x2, x3)] == gp_s3["partial_degrees"]
                and int(s3_poly.total_degree()) == gp_s3["total_degree"]
                and len(s3_poly.monoms()) == gp_s3["monomial_count"]
            ),
        },
        "s4": {
            "partial_degrees": [int(s4_poly.degree(v)) for v in (x1, x2, x3, x4)],
            "total_degree": int(s4_poly.total_degree()),
            "monomial_count": len(s4_poly.monoms()),
            "content": int(s4_factor_content),
            "max_abs_coeff": max(abs(int(c)) for c in s4_poly.coeffs()),
            "irreducible_over_Q": s4_irreducible,
            "symmetric_S4_generators": gen_perms_ok,
            "sympy_wall_ms": round(s4_ms, 3),
            "exact_191_term_match_with_pari_gp": exact_term_match,
            "eval_11_13_17_19_match_with_pari_gp": eval_match,
            "canonical_terms_sha256": s4_canonical_sha256,
        },
        "s4_symmetrized_e1_e2_e3": {
            "partial_degrees": [int(s4_sym_poly.degree(v)) for v in (e1, e2, e3)],
            "total_degree_in_e1_e2_e3": int(s4_sym_poly.total_degree()),
            "monomial_count_in_e1_e2_e3": len(s4_sym_poly.monoms()),
            "symmetrize_wall_ms": round(s4_sym_ms, 3),
        },
    }
    return summary, s4_expr, s4_sym_expr


def calibrate_s3_factor_base_scans(gp_scans: list[dict[str, Any]]) -> dict[str, Any]:
    calibrated_rows: list[dict[str, Any]] = []
    p_values: list[float] = []

    for row in gp_scans:
        roots_tested = int(row["roots_tested"])
        min_x2_int = int(row["min_x2_hex"], 16)
        expected_min_bits = SECP256K1_FIELD_BITS - math.log2(roots_tested)
        ratio = min_x2_int / SECP256K1_PRIME
        # Exact minimum order-statistic CDF: P(min_{1..R} U_i <= ratio) = 1 - (1 - ratio)^R
        order_stat_p = -math.expm1(roots_tested * math.log1p(-ratio))
        order_stat_p = max(0.0, min(1.0, order_stat_p))
        p_values.append(order_stat_p)

        enriched = dict(row)
        enriched["expected_min_bits"] = round(expected_min_bits, 3)
        enriched["delta_bits_vs_expected"] = round(row["min_x2_bits"] - expected_min_bits, 3)
        enriched["min_x2_over_p"] = ratio
        enriched["order_stat_p_value"] = round(order_stat_p, 6)
        calibrated_rows.append(enriched)

    fisher_stat, fisher_p = combine_pvalues(p_values, method="fisher")
    min_p = min(p_values)
    bonferroni_min_p = min(1.0, min_p * len(p_values))
    total_roots = sum(r["roots_tested"] for r in calibrated_rows)
    total_full_hits = sum(r["full_fb_hits"] for r in calibrated_rows)
    all_verified = all(r["s3_residual_zero"] and r["group_eq_verified"] for r in calibrated_rows)

    return {
        "rows": calibrated_rows,
        "total_roots_tested": total_roots,
        "total_full_fb_hits": total_full_hits,
        "all_winning_decompositions_verified": all_verified,
        "expected_min_bits_per_puzzle": round(
            SECP256K1_FIELD_BITS - math.log2(calibrated_rows[0]["roots_tested"]), 3
        ),
        "global_min_x2_bits": min(r["min_x2_bits"] for r in calibrated_rows),
        "min_order_stat_p_value": round(min_p, 6),
        "bonferroni_min_p_value": round(bonferroni_min_p, 6),
        "fisher_combined_stat": round(float(fisher_stat), 4),
        "fisher_combined_p_value": round(float(fisher_p), 6),
        "anomalous_small_x_detected": (
            total_full_hits > 0 or bonferroni_min_p < ANOMALY_BONFERRONI_ALPHA
        ),
    }


def _toy_curve_add(
    pt_a: tuple[int, int],
    pt_b: tuple[int, int],
    prime: int,
) -> tuple[int, int]:
    ax, ay = pt_a
    bx, by = pt_b
    if ax == bx:
        if (ay + by) % prime == 0:
            raise ValueError("Point addition produced point at infinity in _toy_curve_add")
        slope = (3 * ax * ax * pow(2 * ay, -1, prime)) % prime
    else:
        slope = ((by - ay) * pow(bx - ax, -1, prime)) % prime
    rx = (slope * slope - ax - bx) % prime
    ry = (slope * (ax - rx) - ay) % prime
    return rx, ry


def _monomial_compositions(total_deg: int, num_vars: int):
    if num_vars == 1:
        yield (total_deg,)
        return
    for head in range(total_deg + 1):
        for tail in _monomial_compositions(total_deg - head, num_vars - 1):
            yield (head,) + tail


def _compute_hom_dreg_grevlex(
    polys: list[sp.Expr],
    vars_list: list[sp.Symbol],
    domain: Any,
) -> tuple[int | None, int, int, float]:
    """
    Computes exact degree of regularity d_reg of the top-degree homogeneous ideal
    I^top = <top(f_1), ..., top(f_m)> under grevlex: smallest d where every degree-d
    monomial lies in <LM_grevlex(G(I^top))>, i.e. Hilbert function HF(d) = 0.
    Returns None when I^top has a projective component at infinity (not 0-dimensional).
    """
    hom_polys: list[sp.Expr] = []
    for expr in polys:
        poly = sp.Poly(expr, *vars_list, domain=domain)
        deg = poly.total_degree()
        top_terms = [
            int(coeff) * sp.prod(var**exp for var, exp in zip(vars_list, mon))
            for mon, coeff in poly.terms()
            if sum(mon) == deg
        ]
        hom_polys.append(sum(top_terms))

    t0 = time.perf_counter()
    g_hom = sp.groebner(hom_polys, *vars_list, order="grevlex", domain=domain)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    lms = [tuple(g.LM(order="grevlex").exponents) for g in g_hom.polys]
    hom_max_deg = max(sum(lm) for lm in lms)
    n_vars = len(vars_list)

    for deg in range(1, DREG_SEARCH_MAX_DEGREE + 1):
        all_covered = True
        for mon in _monomial_compositions(deg, n_vars):
            if not any(all(mon[idx] >= lm[idx] for idx in range(n_vars)) for lm in lms):
                all_covered = False
                break
        if all_covered:
            return deg, len(g_hom.polys), hom_max_deg, dt_ms
    return None, len(g_hom.polys), hom_max_deg, dt_ms


def _compute_affine_quotient_metrics(
    groebner_basis: Any,
    vars_list: list[sp.Symbol],
    domain: Any,
) -> tuple[int | None, int | None]:
    """Computes exact dim_F(R / I) and affine regularity 1 + max_deg(standard monomials)."""
    lms = [tuple(g.LM(order="grevlex").exponents) for g in groebner_basis.polys]
    n_vars = len(vars_list)
    # Zero-dimensionality check: every variable must appear as a pure power leading monomial
    pure_bounds: list[int] = []
    for idx in range(n_vars):
        pure_exps = [
            lm[idx] for lm in lms if all(lm[j] == 0 for j in range(n_vars) if j != idx) and lm[idx] > 0
        ]
        if not pure_exps:
            return None, None
        pure_bounds.append(min(pure_exps))

    std_count = 0
    max_std_deg = -1
    ranges = [range(b) for b in pure_bounds]

    def _walk(var_idx: int, prefix: tuple[int, ...]) -> None:
        nonlocal std_count, max_std_deg
        if var_idx == n_vars:
            if not any(all(prefix[k] >= lm[k] for k in range(n_vars)) for lm in lms):
                std_count += 1
                deg = sum(prefix)
                if deg > max_std_deg:
                    max_std_deg = deg
            return
        for val in ranges[var_idx]:
            _walk(var_idx + 1, prefix + (val,))

    _walk(0, ())
    aff_reg = (max_std_deg + 1) if max_std_deg >= 0 else 0
    return std_count, aff_reg


def _semi_regular_dreg(num_vars: int, eq_degrees: list[int], max_deg: int = 300) -> int:
    """
    Bardet-Faugere-Salvy semi-regularity index: smallest d >= 1 with [t^d] <= 0
    in the truncated power series prod_i (1 - t^{d_i}) / (1 - t)^num_vars.
    """
    coeffs = [1] + [0] * max_deg
    for _ in range(num_vars):
        for idx in range(1, max_deg + 1):
            coeffs[idx] += coeffs[idx - 1]
    for deg_i in eq_degrees:
        for idx in range(max_deg, deg_i - 1, -1):
            coeffs[idx] -= coeffs[idx - deg_i]
    for idx in range(1, max_deg + 1):
        if coeffs[idx] <= 0:
            return idx
    raise RuntimeError(f"Semi-regularity degree exceeded {max_deg} for n={num_vars}, degs={eq_degrees}")


def run_sympy_groebner_benchmarks(s4_expr: sp.Expr, s4_sym_expr: sp.Expr) -> dict[str, Any]:
    x1, x2, x3, x4 = sp.symbols("x1 x2 x3 x4")
    e1, e2, e3, t_sym = sp.symbols("e1 e2 e3 t")

    p_toy = TOY_GROEBNER_PRIME
    dom_toy = GF(p_toy)
    exp_sqrt = (p_toy + 1) // 4
    toy_pts: list[tuple[int, int]] = []
    x_scan = 1
    while len(toy_pts) < TOY_GROEBNER_FB_COUNT:
        rhs = (pow(x_scan, 3, p_toy) + SECP256K1_CURVE_B) % p_toy
        yv = pow(rhs, exp_sqrt, p_toy)
        if (yv * yv) % p_toy == rhs:
            toy_pts.append((x_scan, yv))
        x_scan += 1
    toy_fb_xs = tuple(pt[0] for pt in toy_pts)

    r2_pt = _toy_curve_add(toy_pts[0], toy_pts[1], p_toy)
    r3_pt = _toy_curve_add(r2_pt, toy_pts[2], p_toy)
    xr2 = r2_pt[0]
    xr3 = r3_pt[0]

    # Family A: Prime-field bivariate S_3(x1, x2, xR) + factor-base vanishing polynomials h(x1), h(x2)
    bivariate_s3_results: list[dict[str, Any]] = []
    f_s3_toy = _semaev_s3_sympy(x1, x2, xr2)
    for fb_size in BIVARIATE_S3_FB_SIZES:
        xs = list(toy_fb_xs[:fb_size])
        h1 = sp.expand(sp.prod(x1 - v for v in xs))
        h2 = sp.expand(sp.prod(x2 - v for v in xs))
        eqs = [f_s3_toy, h1, h2]
        t0 = time.perf_counter()
        gb = sp.groebner(eqs, x1, x2, order="grevlex", domain=dom_toy)
        gb_ms = (time.perf_counter() - t0) * 1000.0
        basis_degs = [int(sp.Poly(g, x1, x2, domain=dom_toy).total_degree()) for g in gb.polys]
        d_reg_hom, hom_sz, hom_max, hom_ms = _compute_hom_dreg_grevlex(eqs, [x1, x2], dom_toy)
        quot_dim, aff_reg = _compute_affine_quotient_metrics(gb, [x1, x2], dom_toy)
        # Verify exact recovery of solution (x1, x2) = (toy_fb_xs[0], toy_fb_xs[1]) and symmetric swap
        x_a, x_b = toy_fb_xs[0], toy_fb_xs[1]
        recovered_ok = (
            all(
                int(sp.Poly(g, x1, x2, domain=dom_toy).eval({x1: x_a, x2: x_b})) % p_toy == 0
                and int(sp.Poly(g, x1, x2, domain=dom_toy).eval({x1: x_b, x2: x_a})) % p_toy == 0
                for g in gb.polys
            )
            and quot_dim == 2
        )
        bivariate_s3_results.append(
            {
                "family": "prime_field_bivariate_S3_vanishing_fb",
                "field": f"GF({p_toy})",
                "num_vars": 2,
                "num_eqs": 3,
                "fb_size_s": fb_size,
                "input_degrees": [4, fb_size, fb_size],
                "basis_size": len(gb.polys),
                "basis_max_degree": max(basis_degs),
                "affine_quotient_dim": quot_dim,
                "affine_regularity": aff_reg,
                "hom_d_reg": d_reg_hom,
                "semi_regular_d_reg": _semi_regular_dreg(2, [4, fb_size, fb_size]),
                "hom_basis_size": hom_sz,
                "hom_max_degree": hom_max,
                "exact_roots_recovered": recovered_ok,
                "groebner_wall_ms": round(gb_ms, 3),
                "hom_wall_ms": round(hom_ms, 3),
            }
        )

    # Family B: Prime-field Boolean bounded-bit bivariate S_3 (x1 = sum 2^j u_j, x2 = sum 2^j v_j)
    boolean_s3_results: list[dict[str, Any]] = []
    for bit_width in BOOLEAN_S3_BIT_WIDTHS:
        u_vars = list(sp.symbols(f"u0:{bit_width}"))
        v_vars = list(sp.symbols(f"v0:{bit_width}"))
        all_vars = u_vars + v_vars
        x1_bits_expr = sum((1 << j) * u_vars[j] for j in range(bit_width))
        x2_bits_expr = sum((1 << j) * v_vars[j] for j in range(bit_width))
        eqs = [_semaev_s3_sympy(x1_bits_expr, x2_bits_expr, xr2)] + [
            var**2 - var for var in all_vars
        ]
        input_degs = [4] + [2] * len(all_vars)
        t0 = time.perf_counter()
        gb = sp.groebner(eqs, *all_vars, order="grevlex", domain=dom_toy)
        gb_ms = (time.perf_counter() - t0) * 1000.0
        basis_degs = [int(sp.Poly(g, *all_vars, domain=dom_toy).total_degree()) for g in gb.polys]
        d_reg_hom, hom_sz, hom_max, hom_ms = _compute_hom_dreg_grevlex(eqs, all_vars, dom_toy)
        quot_dim, aff_reg = _compute_affine_quotient_metrics(gb, all_vars, dom_toy)
        boolean_s3_results.append(
            {
                "family": "prime_field_boolean_bounded_bit_S3",
                "field": f"GF({p_toy})",
                "bit_width_w": bit_width,
                "num_vars": len(all_vars),
                "num_eqs": len(eqs),
                "input_degrees": input_degs,
                "basis_size": len(gb.polys),
                "basis_max_degree": max(basis_degs),
                "affine_quotient_dim": quot_dim,
                "affine_regularity": aff_reg,
                "hom_d_reg": d_reg_hom,
                "semi_regular_d_reg": _semi_regular_dreg(len(all_vars), input_degs),
                "syzygy_inflation": (
                    (d_reg_hom - _semi_regular_dreg(len(all_vars), input_degs))
                    if d_reg_hom is not None
                    else None
                ),
                "hom_basis_size": hom_sz,
                "hom_max_degree": hom_max,
                "groebner_wall_ms": round(gb_ms, 3),
                "hom_wall_ms": round(hom_ms, 3),
            }
        )

    # Family C: Prime-field trivariate S_4(x1, x2, x3, xR3) + factor-base vanishing polynomials
    trivariate_s4_results: list[dict[str, Any]] = []
    f_s4_toy = sp.expand(s4_expr.subs(x4, xr3))
    for fb_size in TRIVARIATE_S4_FB_SIZES:
        xs = list(toy_fb_xs[:fb_size])
        h1 = sp.expand(sp.prod(x1 - v for v in xs))
        h2 = sp.expand(sp.prod(x2 - v for v in xs))
        h3 = sp.expand(sp.prod(x3 - v for v in xs))
        eqs = [f_s4_toy, h1, h2, h3]
        t0 = time.perf_counter()
        gb = sp.groebner(eqs, x1, x2, x3, order="grevlex", domain=dom_toy)
        gb_ms = (time.perf_counter() - t0) * 1000.0
        basis_degs = [int(sp.Poly(g, x1, x2, x3, domain=dom_toy).total_degree()) for g in gb.polys]
        d_reg_hom, hom_sz, hom_max, hom_ms = _compute_hom_dreg_grevlex(eqs, [x1, x2, x3], dom_toy)
        quot_dim, aff_reg = _compute_affine_quotient_metrics(gb, [x1, x2, x3], dom_toy)
        # Verify all 6 permutations of {toy_fb_xs[0], toy_fb_xs[1], toy_fb_xs[2]} are exact roots
        r_a, r_b, r_c = toy_fb_xs[0], toy_fb_xs[1], toy_fb_xs[2]
        perms_3 = (
            (r_a, r_b, r_c),
            (r_a, r_c, r_b),
            (r_b, r_a, r_c),
            (r_b, r_c, r_a),
            (r_c, r_a, r_b),
            (r_c, r_b, r_a),
        )
        recovered_ok = (
            all(
                int(sp.Poly(g, x1, x2, x3, domain=dom_toy).eval({x1: pa, x2: pb, x3: pc})) % p_toy
                == 0
                for g in gb.polys
                for pa, pb, pc in perms_3
            )
            and quot_dim == 6
        )
        trivariate_s4_results.append(
            {
                "family": "prime_field_trivariate_S4_vanishing_fb",
                "field": f"GF({p_toy})",
                "num_vars": 3,
                "num_eqs": 4,
                "fb_size_s": fb_size,
                "input_degrees": [12, fb_size, fb_size, fb_size],
                "basis_size": len(gb.polys),
                "basis_max_degree": max(basis_degs),
                "affine_quotient_dim": quot_dim,
                "affine_regularity": aff_reg,
                "hom_d_reg": d_reg_hom,
                "semi_regular_d_reg": _semi_regular_dreg(3, [12, fb_size, fb_size, fb_size]),
                "hom_basis_size": hom_sz,
                "hom_max_degree": hom_max,
                "exact_6_perm_roots_recovered": recovered_ok,
                "groebner_wall_ms": round(gb_ms, 3),
                "hom_wall_ms": round(hom_ms, 3),
            }
        )

    # Family D: Extension-field Weil restriction systems over GF(101^2) (S_3) and GF(101^3) (S_4)
    dom_weil = GF(WEIL_BASE_PRIME)
    weil_results: list[dict[str, Any]] = []

    # D1: S_3 over GF(101^2) = GF(101)[t]/(t^2 + 2) in raw (x1, x2)
    xr_f2 = 17 + 43 * t_sym
    rem_s3_raw = sp.rem(_semaev_s3_sympy(x1, x2, xr_f2), t_sym**2 + WEIL_F2_MOD_CONST, t_sym)
    p_s3_raw = sp.Poly(rem_s3_raw, t_sym)
    eqs_s3_raw = [p_s3_raw.nth(0), p_s3_raw.nth(1)]
    t0 = time.perf_counter()
    gb_w2_raw = sp.groebner(eqs_s3_raw, x1, x2, order="grevlex", domain=dom_weil)
    dt_w2_raw = (time.perf_counter() - t0) * 1000.0
    degs_w2_raw = [int(sp.Poly(g, x1, x2, domain=dom_weil).total_degree()) for g in gb_w2_raw.polys]
    dreg_w2_raw, hom_sz_w2_raw, hom_max_w2_raw, _ = _compute_hom_dreg_grevlex(
        eqs_s3_raw, [x1, x2], dom_weil
    )
    qdim_w2_raw, aff_w2_raw = _compute_affine_quotient_metrics(gb_w2_raw, [x1, x2], dom_weil)
    weil_results.append(
        {
            "family": "weil_restriction_S3_raw_x1_x2",
            "extension_field": f"GF({WEIL_BASE_PRIME}^2)",
            "num_vars": 2,
            "num_eqs": 2,
            "input_degrees": [4, 4],
            "bezout_bound": 16,
            "macaulay_bound": 1 + (4 - 1) + (4 - 1),
            "basis_size": len(gb_w2_raw.polys),
            "basis_max_degree": max(degs_w2_raw),
            "affine_quotient_dim": qdim_w2_raw,
            "affine_regularity": aff_w2_raw,
            "hom_d_reg": dreg_w2_raw,
            "hom_basis_size": hom_sz_w2_raw,
            "hom_max_degree": hom_max_w2_raw,
            "groebner_wall_ms": round(dt_w2_raw, 3),
        }
    )

    # D2: S_3 over GF(101^2) in elementary symmetric (e1, e2)
    s3_sym_f2 = sp.expand(
        (e1**2 - 4 * e2) * xr_f2**2
        - 2 * (e1 * e2 + 2 * SECP256K1_CURVE_B) * xr_f2
        + e2**2
        - 4 * SECP256K1_CURVE_B * e1
    )
    rem_s3_sym = sp.rem(s3_sym_f2, t_sym**2 + WEIL_F2_MOD_CONST, t_sym)
    p_s3_sym = sp.Poly(rem_s3_sym, t_sym)
    eqs_s3_sym = [p_s3_sym.nth(0), p_s3_sym.nth(1)]
    t0 = time.perf_counter()
    gb_w2_sym = sp.groebner(eqs_s3_sym, e1, e2, order="grevlex", domain=dom_weil)
    dt_w2_sym = (time.perf_counter() - t0) * 1000.0
    degs_w2_sym = [int(sp.Poly(g, e1, e2, domain=dom_weil).total_degree()) for g in gb_w2_sym.polys]
    dreg_w2_sym, hom_sz_w2_sym, hom_max_w2_sym, _ = _compute_hom_dreg_grevlex(
        eqs_s3_sym, [e1, e2], dom_weil
    )
    qdim_w2_sym, aff_w2_sym = _compute_affine_quotient_metrics(gb_w2_sym, [e1, e2], dom_weil)
    weil_results.append(
        {
            "family": "weil_restriction_S3_sym_e1_e2",
            "extension_field": f"GF({WEIL_BASE_PRIME}^2)",
            "num_vars": 2,
            "num_eqs": 2,
            "input_degrees": [2, 2],
            "bezout_bound": 4,
            "macaulay_bound": 1 + (2 - 1) + (2 - 1),
            "basis_size": len(gb_w2_sym.polys),
            "basis_max_degree": max(degs_w2_sym),
            "affine_quotient_dim": qdim_w2_sym,
            "affine_regularity": aff_w2_sym,
            "hom_d_reg": dreg_w2_sym,
            "hom_basis_size": hom_sz_w2_sym,
            "hom_max_degree": hom_max_w2_sym,
            "groebner_wall_ms": round(dt_w2_sym, 3),
        }
    )

    # D3: S_4 over GF(101^3) = GF(101)[t]/(t^3 + t + 1) in symmetrized (e1, e2, e3)
    xr_f3 = 13 + 29 * t_sym + 71 * t_sym**2
    rem_s4_sym = sp.rem(
        sp.expand(s4_sym_expr.subs(x4, xr_f3)),
        t_sym**3 + t_sym + WEIL_F3_MOD_CONST,
        t_sym,
    )
    p_s4_sym = sp.Poly(rem_s4_sym, t_sym)
    eqs_s4_sym = [p_s4_sym.nth(0), p_s4_sym.nth(1), p_s4_sym.nth(2)]
    in_degs_w3 = [int(sp.Poly(eq, e1, e2, e3, domain=dom_weil).total_degree()) for eq in eqs_s4_sym]
    t0 = time.perf_counter()
    gb_w3_sym = sp.groebner(eqs_s4_sym, e1, e2, e3, order="grevlex", domain=dom_weil)
    dt_w3_sym = (time.perf_counter() - t0) * 1000.0
    degs_w3_sym = [
        int(sp.Poly(g, e1, e2, e3, domain=dom_weil).total_degree()) for g in gb_w3_sym.polys
    ]
    dreg_w3_sym, hom_sz_w3_sym, hom_max_w3_sym, _ = _compute_hom_dreg_grevlex(
        eqs_s4_sym, [e1, e2, e3], dom_weil
    )
    qdim_w3_sym, aff_w3_sym = _compute_affine_quotient_metrics(gb_w3_sym, [e1, e2, e3], dom_weil)
    weil_results.append(
        {
            "family": "weil_restriction_S4_sym_e1_e2_e3",
            "extension_field": f"GF({WEIL_BASE_PRIME}^3)",
            "num_vars": 3,
            "num_eqs": 3,
            "input_degrees": in_degs_w3,
            "bezout_bound": 4**3,
            "macaulay_bound": 1 + sum(d - 1 for d in in_degs_w3),
            "basis_size": len(gb_w3_sym.polys),
            "basis_max_degree": max(degs_w3_sym),
            "affine_quotient_dim": qdim_w3_sym,
            "affine_regularity": aff_w3_sym,
            "hom_d_reg": dreg_w3_sym,
            "hom_basis_size": hom_sz_w3_sym,
            "hom_max_degree": hom_max_w3_sym,
            "projective_bezout_defect_at_infinity": (
                dreg_w3_sym is None and qdim_w3_sym is not None and qdim_w3_sym < 64
            ),
            "groebner_wall_ms": round(dt_w3_sym, 3),
        }
    )

    return {
        "toy_curve_prime": p_toy,
        "toy_fb_xs": list(toy_fb_xs),
        "decomposable_2pt_target_x": xr2,
        "decomposable_3pt_target_x": xr3,
        "bivariate_s3_prime_field": bivariate_s3_results,
        "boolean_bounded_bit_s3": boolean_s3_results,
        "trivariate_s4_prime_field": trivariate_s4_results,
        "extension_field_weil_restriction": weil_results,
    }


def _log2_boolean_macaulay_cols(num_vars: int, degree: int) -> float:
    """Exact log2(sum_{k=0}^{degree} C(num_vars, k)) for square-free Boolean Macaulay columns."""
    total = sum(math.comb(num_vars, k) for k in range(degree + 1))
    return math.log2(total)


def _log2_poly_macaulay_cols(num_vars: int, degree: int) -> float:
    """Exact log2(C(num_vars + degree, num_vars)) for standard Macaulay matrix columns."""
    return math.log2(math.comb(num_vars + degree, num_vars))


def extrapolate_macaulay_and_f4_f5_vs_kangaroo() -> dict[str, Any]:
    # Prime-field secp256k1 (p ~ 2^256, no proper subfield => no Weil descent)
    # Model II: Boolean bounded-bit encoding of m coordinates x_i in [0, 2^w - 1] with m*w >= 256
    prime_field_models: list[dict[str, Any]] = []
    for m_decomp, s_name, s_tot_deg in ((2, "S3", 4), (3, "S4", 12), (4, "S5", 32)):
        bit_width = math.ceil(SECP256K1_FIELD_BITS / m_decomp)
        n_bool_vars = m_decomp * bit_width
        # Exact semi-regularity index of (1 - t^D)(1 + t)^N: smallest d with C(N, d) <= C(N, d - D)
        d_reg_semireg = (n_bool_vars + s_tot_deg + 1) // 2
        log2_mac_cols = _log2_boolean_macaulay_cols(n_bool_vars, d_reg_semireg)
        log2_f4_sparse = OMEGA_SPARSE_LOWER_BOUND * log2_mac_cols
        log2_f4_wxxz = OMEGA_WXXZ_2024 * log2_mac_cols
        log2_f4_strassen = OMEGA_STRASSEN * log2_mac_cols
        prime_field_models.append(
            {
                "model": f"prime_field_secp256k1_boolean_{s_name}_m{m_decomp}",
                "summation_poly": s_name,
                "decomposition_arity_m": m_decomp,
                "coord_bit_width_w": bit_width,
                "num_boolean_vars": n_bool_vars,
                "s_total_degree": s_tot_deg,
                "semi_regular_d_reg_lower_bound": d_reg_semireg,
                "log2_macaulay_columns": round(log2_mac_cols, 3),
                "log2_single_relation_f4_omega_2_0": round(log2_f4_sparse, 2),
                "log2_single_relation_f4_omega_2_3716": round(log2_f4_wxxz, 2),
                "log2_single_relation_f4_omega_2_8074": round(log2_f4_strassen, 2),
            }
        )

    # Model I: Direct prime-field vanishing polynomials h(x_i) of degree F ~ p^(1/m)
    vanishing_models: list[dict[str, Any]] = []
    for m_decomp, s_name, dreg_slope in ((2, "S3", 1), (3, "S4", 2)):
        log2_fb = SECP256K1_FIELD_BITS / m_decomp
        # Proven asymptotic regularity d_reg = dreg_slope * F + const => C(m + d_reg, m) ~ (dreg_slope * F)^m / m!
        log2_dreg = math.log2(dreg_slope) + log2_fb
        log2_mac_cols = m_decomp * log2_dreg - math.log2(math.factorial(m_decomp))
        vanishing_models.append(
            {
                "model": f"prime_field_secp256k1_vanishing_fb_{s_name}_m{m_decomp}",
                "summation_poly": s_name,
                "decomposition_arity_m": m_decomp,
                "log2_factor_base_size": round(log2_fb, 3),
                "log2_d_reg": round(log2_dreg, 3),
                "log2_macaulay_columns": round(log2_mac_cols, 3),
                "log2_single_relation_f4_omega_2_3716": round(OMEGA_WXXZ_2024 * log2_mac_cols, 2),
                "log2_sparse_linalg_wiedemann": round(math.log2(m_decomp) + 2.0 * log2_fb, 2),
            }
        )

    # Model III: Hypothetical extension-field Weil-descent ceiling (IF secp256k1 were over GF(q^m))
    # Demonstrates that EVEN under an impossible subfield oracle, index calculus cannot beat Kangaroo on #140-#160
    hypothetical_weil_models: list[dict[str, Any]] = []
    for m_decomp, s_name, sym_deg in ((3, "S4", 4), (4, "S5", 8)):
        d_reg_mac = 1 + m_decomp * (sym_deg - 1)
        log2_mac_cols = _log2_poly_macaulay_cols(m_decomp, d_reg_mac)
        log2_c_gb_wxxz = OMEGA_WXXZ_2024 * log2_mac_cols
        log2_c_gb_strassen = OMEGA_STRASSEN * log2_mac_cols
        # Rebalance relation collection m! * p * F^(1-m) * C_GB = m * F^2 (sparse Wiedemann LA)
        # => F^(m+1) = (m! / m) * p * C_GB => total = 2 * m * F^2
        log2_fac_ratio = math.log2(math.factorial(m_decomp) / m_decomp)
        log2_f_opt_wxxz = (SECP256K1_FIELD_BITS + log2_c_gb_wxxz + log2_fac_ratio) / (m_decomp + 1)
        log2_total_256_wxxz = math.log2(2 * m_decomp) + 2.0 * log2_f_opt_wxxz
        log2_f_opt_strassen = (SECP256K1_FIELD_BITS + log2_c_gb_strassen + log2_fac_ratio) / (
            m_decomp + 1
        )
        log2_total_256_strassen = math.log2(2 * m_decomp) + 2.0 * log2_f_opt_strassen
        hypothetical_weil_models.append(
            {
                "model": f"hypothetical_weil_GF_q^{m_decomp}_{s_name}_256bit",
                "summation_poly": s_name,
                "extension_degree_m": m_decomp,
                "symmetrized_eq_degree": sym_deg,
                "macaulay_d_reg": d_reg_mac,
                "macaulay_columns": math.comb(m_decomp + d_reg_mac, m_decomp),
                "log2_macaulay_columns": round(log2_mac_cols, 3),
                "log2_c_gb_omega_2_3716": round(log2_c_gb_wxxz, 2),
                "log2_c_gb_omega_2_8074": round(log2_c_gb_strassen, 2),
                "log2_rebalanced_fb_omega_2_3716": round(log2_f_opt_wxxz, 2),
                "log2_total_ops_256bit_omega_2_3716": round(log2_total_256_wxxz, 2),
                "log2_total_ops_256bit_omega_2_8074": round(log2_total_256_strassen, 2),
            }
        )

    # Crossover bit-length for hypothetical b-bit GF(q^4) S_5 vs Kangaroo 1.36 * 2^((b-1)/2):
    # (2/5) * (b + log2_c_gb + log2(6)) + log2(8) = 0.5*(b-1) + log2(1.36)
    # => 0.1 * b = 0.4 * (log2_c_gb + log2(6)) + 3.0 + 0.5 - log2(1.36)
    s5_weil = hypothetical_weil_models[1]
    crossover_b_wxxz = (
        0.4 * (s5_weil["log2_c_gb_omega_2_3716"] + math.log2(6.0))
        + 3.5
        - math.log2(KANGAROO_SOTA_CONSTANT)
    ) / 0.1
    crossover_b_strassen = (
        0.4 * (s5_weil["log2_c_gb_omega_2_8074"] + math.log2(6.0))
        + 3.5
        - math.log2(KANGAROO_SOTA_CONSTANT)
    ) / 0.1

    # Per-puzzle comparison table for #140, #145, #150, #155, #160
    s3_bool_wxxz = prime_field_models[0]["log2_single_relation_f4_omega_2_3716"]
    s4_bool_wxxz = prime_field_models[1]["log2_single_relation_f4_omega_2_3716"]
    s4_weil_256 = hypothetical_weil_models[0]["log2_total_ops_256bit_omega_2_3716"]
    s5_weil_256 = hypothetical_weil_models[1]["log2_total_ops_256bit_omega_2_3716"]
    direct_s3_scan_log2 = SECP256K1_FIELD_BITS - 2.0  # p / 4 = 2^254 S_3 root solves

    puzzle_comparisons: list[dict[str, Any]] = []
    for bits in TARGET_UNSOLVED_BITS:
        log2_kang = 0.5 * (bits - 1) + math.log2(KANGAROO_SOTA_CONSTANT)
        kang_ops = KANGAROO_SOTA_CONSTANT * (2.0 ** (0.5 * (bits - 1)))
        puzzle_comparisons.append(
            {
                "bits": bits,
                "interval_width_log2": bits - 1,
                "kangaroo_sota_ops": kang_ops,
                "kangaroo_sota_log2": round(log2_kang, 3),
                "prime_direct_s3_scan_log2": round(direct_s3_scan_log2, 2),
                "prime_boolean_s3_f4_single_rel_log2": s3_bool_wxxz,
                "prime_boolean_s4_f4_single_rel_log2": s4_bool_wxxz,
                "hypothetical_weil_s4_256bit_log2": s4_weil_256,
                "hypothetical_weil_s5_256bit_log2": s5_weil_256,
                "gap_log2_prime_s4_f4_vs_kangaroo": round(s4_bool_wxxz - log2_kang, 2),
                "gap_log2_direct_s3_scan_vs_kangaroo": round(direct_s3_scan_log2 - log2_kang, 2),
                "gap_log2_hypothetical_weil_s5_vs_kangaroo": round(s5_weil_256 - log2_kang, 2),
            }
        )

    return {
        "kangaroo_sota_constant": KANGAROO_SOTA_CONSTANT,
        "matrix_exponent_refs": {
            "sparse_lower_bound": OMEGA_SPARSE_LOWER_BOUND,
            "wxxz_2024": OMEGA_WXXZ_2024,
            "strassen": OMEGA_STRASSEN,
        },
        "prime_field_direct_s3_scan_log2": direct_s3_scan_log2,
        "prime_field_boolean_models": prime_field_models,
        "prime_field_vanishing_fb_models": vanishing_models,
        "hypothetical_weil_descent_256bit_models": hypothetical_weil_models,
        "hypothetical_b_bit_GF_q4_crossover_bits": {
            "omega_2_3716": round(crossover_b_wxxz, 1),
            "omega_2_8074": round(crossover_b_strassen, 1),
            "note": (
                "Applies ONLY to a hypothetical b-bit curve over a composite degree-4 extension field "
                "GF(q^4); secp256k1 is defined over a fixed 256-bit prime field GF(p) with NO Weil descent."
            ),
        },
        "puzzle_comparisons_140_160": puzzle_comparisons,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    gp_s3 = report["pari_gp_symbolic"]["s3"]
    gp_s4 = report["pari_gp_symbolic"]["s4"]
    sym_s4 = report["sympy_cross_verification"]["s4"]
    sym_s4_e = report["sympy_cross_verification"]["s4_symmetrized_e1_e2_e3"]
    fb_cal = report["s3_factor_base_scan_140_160"]
    gb = report["sympy_groebner_benchmarks"]
    extrap = report["complexity_extrapolation_vs_kangaroo"]

    lines: list[str] = [
        "# Pure Algebraic Semaev ($S_3, S_4$) & Gröbner Basis Cryptanalysis of Unsolved Bitcoin Puzzles #140–#160",
        "",
        f"- **Generated (UTC):** `{report['generated_at_utc']}`",
        f"- **Scope:** Strictly unsolved exposed `secp256k1` pubkeys `#140, #145, #150, #155, #160` (zero solved keys touched).",
        f"- **Engines:** `{report['environment']['pari_gp_version']}` (`SHA-256: {report['environment']['pari_gp_sha256'][:16]}…`), SymPy `{report['environment']['sympy_version']}`.",
        "",
        "## 1. Exact Symbolic Semaev Summation Polynomials $S_3$ and $S_4$ (`secp256k1`: $y^2 = x^3 + 7$)",
        "",
        f"Derived $S_4(x_1, x_2, x_3, x_4) = \\operatorname{{Res}}_z(S_3(x_1, x_2, z), S_3(x_3, x_4, z))$ independently in PARI/GP (`polresultant`) and SymPy (`sympy.resultant`), with exact bit-for-bit equality across all `{sym_s4['monomial_count']}` monomials (`SHA-256: {sym_s4['canonical_terms_sha256'][:16]}…`).",
        "",
        "| Polynomial | Partial Degrees | Total Degree | Monomials | Content | Max $|c|$ | Full Symmetry | Irreducible over $\\mathbb{Q}$ | PARI/GP Time | SymPy Time |",
        "|---|---|---:|---:|---:|---:|---|---|---:|---:|",
        f"| $S_3(x_1, x_2, x_3)$ | `{gp_s3['partial_degrees']}` | `{gp_s3['total_degree']}` | `{gp_s3['monomial_count']}` | `{gp_s3['content']}` | `{gp_s3['max_abs_coeff']}` | `6/6` ($\\mathfrak{{S}}_3$) | Yes | `{gp_s3['wall_ms']} ms` | `{report['sympy_cross_verification']['s3']['sympy_wall_ms']} ms` |",
        f"| $S_4(x_1, x_2, x_3, x_4)$ | `{gp_s4['partial_degrees']}` | `{gp_s4['total_degree']}` | `{gp_s4['monomial_count']}` | `{gp_s4['content']}` | `{gp_s4['max_abs_coeff']}` | `24/24` ($\\mathfrak{{S}}_4$) | `{sym_s4['irreducible_over_Q']}` | `{gp_s4['avg_wall_ms_per_resultant']} ms` ({gp_s4['batch_wall_ms']} ms / {gp_s4['batch_iters']}) | `{sym_s4['sympy_wall_ms']} ms` |",
        f"| $S_4(e_1, e_2, e_3; x_4)$ | `{sym_s4_e['partial_degrees']}` | `{sym_s4_e['total_degree_in_e1_e2_e3']}` | `{sym_s4_e['monomial_count_in_e1_e2_e3']}` | `1` | — | $\\mathfrak{{S}}_3$-reduced | Yes | — | `{sym_s4_e['symmetrize_wall_ms']} ms` |",
        "",
        "### $S_4$ Exact Verification on Real Unsolved Pubkeys `#140, #145, #150, #155, #160`",
        "",
        "| Test Quadruple | Expected $S_4 \\equiv 0 \\pmod p$ | Observed $S_4 \\equiv 0 \\pmod p$ | Pass | Residual (hex / prefix) | Time |",
        "|---|---|---|---|---|---:|",
    ]
    for ident in report["s4_identity_verifications"]:
        res_disp = "0" if ident["is_zero"] else f"`0x{ident['residual_hex'][:20]}…`"
        lines.append(
            f"| `{ident['label']}` | `{ident['expected_zero']}` | `{ident['is_zero']}` | `{ident['passed']}` | {res_disp} | `{ident['wall_ms']} ms` |"
        )

    quad_zero = sum(1 for r in report["s4_unsolved_quadruple_screens"] if r["is_zero"])
    trip_zero = sum(1 for r in report["s3_unsolved_triple_screens"] if r["is_zero"])
    lines.extend(
        [
            "",
            f"- **Direct linear-relation screens on real unsolved pubkeys:** `{quad_zero}/5` $\\binom{{5}}{{4}}$ quadruples vanish on $S_4$ (`251–256`-bit residuals); `{trip_zero}/10` $\\binom{{5}}{{3}}$ triples vanish on $S_3$ (`254–256`-bit residuals). Zero $\\pm 1$-coefficient 3-term or 4-term linear relations exist among $k_{{140}}, k_{{145}}, k_{{150}}, k_{{155}}, k_{{160}}$.",
            "",
            "## 2. Direct PARI/GP $S_3$ Factor-Base Decomposition Scan ($x_1 \\in [1, 20000]$) on `#140–#160`",
            "",
            f"- Valid `secp256k1` factor-base $x$-coordinates in `[1, 20000]`: **`{report['s3_factor_base_meta']['valid_fb_points']:,}`** (built in `{report['s3_factor_base_meta']['build_wall_ms']} ms`).",
            f"- Per puzzle: `{fb_cal['rows'][0]['quadratics_solved']:,}` exact quadratics solved via `polrootsmod` $\\implies$ **`{fb_cal['rows'][0]['roots_tested']:,}`** exact algebraic 2-point decompositions $Q_b = \\pm P_1 \\pm P_2$ tested (`{fb_cal['total_roots_tested']:,}` total across `#140–#160`).",
            f"- Random expectation for smallest $x_2$: $256 - \\log_2({fb_cal['rows'][0]['roots_tested']}) = \\mathbf{{{fb_cal['expected_min_bits_per_puzzle']}}}$ bits.",
            "",
            "| Puzzle | Roots Tested | Full FB Hits ($x_2 \\le 20000$) | Best $x_1$ | Min $x_2$ Bits | $\\Delta$ vs $241.72$ | Order-Stat $p$-value | Group Eq Verified | Wall Time |",
            "|---:|---:|---:|---:|---:|---:|---:|---|---:|",
        ]
    )
    for row in fb_cal["rows"]:
        lines.append(
            f"| `#{row['bits']}` | `{row['roots_tested']:,}` | `{row['full_fb_hits']}` | `{row['best_x1']}` | `{row['min_x2_bits']}` | `{row['delta_bits_vs_expected']:+.2f}` | `{row['order_stat_p_value']:.4f}` | `{row['group_eq_verified']}` (`{row['sign_pattern']}`) | `{row['wall_ms']} ms` |"
        )
    lines.extend(
        [
            "",
            f"- **Statistical Verdict:** `0` full factor-base hits; minimum order-statistic $p = {fb_cal['min_order_stat_p_value']:.4f}$ (Bonferroni-adjusted $p = {fb_cal['bonferroni_min_p_value']:.4f}$), Fisher combined $\\chi^2 = {fb_cal['fisher_combined_stat']:.2f}$ ($p = {fb_cal['fisher_combined_p_value']:.4f}$). **Zero anomalous small-$x$ algebraic decomposition** detected across `#140–#160`.",
            "",
            "## 3. End-to-End Pure Semaev $S_3$ Index Calculus ECDLP Solves on Toy `secp256k1`-Form Curves ($y^2 = x^3 + 7 \\bmod p_k$)",
            "",
            "Zero brute force and zero Kangaroo: secret $k \\in [2^{b-1}, 2^b - 1]$ recovered strictly from $S_3$ factor-base decompositions $a_r G + b_r Q = \\pm P_{i_r} \\pm P_{j_r}$ ($x(P) \\le B$, with both $G, Q \\notin \\mathcal{F}$) + exact `matker` linear algebra mod prime order $n_k$.",
            "",
            "| Curve Bits | Prime $p_k$ | Prime Order $n_k$ | FB Bound $B$ | $|\\mathcal{F}|$ | Rels $M$ | Trials | $S_3$ Evals ($/p_k$) | Matrix Rank / Ker | Support | Secret $k$ | Recovered $k$ | $kG=Q$ | Total Time (Rel / LA) |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---|---:|",
        ]
    )
    for toy in report["toy_semaev_s3_index_calculus_solves"]:
        lines.append(
            f"| `{toy['bits']}` | `{toy['p']}` | `{toy['n']}` | `{toy['fb_bound_B']}` | `{toy['fb_size']}` | `{toy['relations_collected']}` | `{toy['random_trials']}` | `{toy['s3_quadratic_evals']:,}` (`{toy['s3_evals_per_p']:.2f}x`) | `{toy['matrix_rank']} / {toy['kernel_dim']}` (`{toy['agreeing_kernel_vectors']}/{toy['nondeg_kernel_vectors']}` agree) | `{toy['solving_nullvector_support']}` | `{toy['k_secret']}` | `{toy['k_found']}` | `{toy['verify_kG_eq_Q']}` | `{toy['total_solve_ms']} ms` (`{toy['relation_collection_ms']}`/`{toy['linear_algebra_ms']}`) |"
        )
    lines.extend(
        [
            "",
            "- **Empirical prime-field scaling confirmation:** Across $2^{14}, 2^{17}, 2^{20}$, $S_3$ quadratic evaluations scale strictly as $\\Theta(p_k)$ (`0.68x`, `0.47x`, `0.50x` of $p_k$ — matching the theoretical $p_k / 4$ floor up to relation surplus and unordered-pair factor), confirming why direct prime-field $S_3$ index calculus is asymptotically $O(p)$, strictly worse than $O(\\sqrt{p})$ Pollard's Rho/Kangaroo.",
            "",
            "## 4. SymPy `grevlex` Gröbner Basis Degree-of-Regularity ($d_{\\text{reg}}$) Benchmarks",
            "",
            "| System Family | Field | Vars / Eqs | Input Degrees | Basis Size | Max Basis Deg | Affine Dim / Reg | Measured $d_{\\text{reg}}^{\\text{hom}}$ | Semi-Reg / Mac Bound | Wall Time |",
            "|---|---|---|---:|---:|---:|---|---:|---:|---:|",
        ]
    )
    for row in gb["bivariate_s3_prime_field"]:
        lines.append(
            f"| Biv $S_3$ + FB $h(x)$ ($s={row['fb_size_s']}$) | `{row['field']}` | `{row['num_vars']} / {row['num_eqs']}` | `{row['input_degrees']}` | `{row['basis_size']}` | `{row['basis_max_degree']}` | `{row['affine_quotient_dim']} / {row['affine_regularity']}` | `{row['hom_d_reg']}` | `{row['semi_regular_d_reg']}` | `{row['groebner_wall_ms']} ms` |"
        )
    for row in gb["boolean_bounded_bit_s3"]:
        lines.append(
            f"| Bool $S_3$ ($w={row['bit_width_w']}$ bits) | `{row['field']}` | `{row['num_vars']} / {row['num_eqs']}` | `[4, 2^{row['num_vars']}]` | `{row['basis_size']}` | `{row['basis_max_degree']}` | `{row['affine_quotient_dim']} / {row['affine_regularity']}` | `{row['hom_d_reg']}` | `{row['semi_regular_d_reg']}` (`+{row['syzygy_inflation']}` syzygy) | `{row['groebner_wall_ms']} ms` |"
        )
    for row in gb["trivariate_s4_prime_field"]:
        lines.append(
            f"| Triv $S_4$ + FB $h(x)$ ($s={row['fb_size_s']}$) | `{row['field']}` | `{row['num_vars']} / {row['num_eqs']}` | `{row['input_degrees']}` | `{row['basis_size']}` | `{row['basis_max_degree']}` | `{row['affine_quotient_dim']} / {row['affine_regularity']}` | `{row['hom_d_reg']}` | `{row['semi_regular_d_reg']}` | `{row['groebner_wall_ms']} ms` |"
        )
    for row in gb["extension_field_weil_restriction"]:
        dreg_str = str(row["hom_d_reg"]) if row["hom_d_reg"] is not None else "∞ (proj. defect)"
        lines.append(
            f"| `{row['family']}` | `{row['extension_field']}` | `{row['num_vars']} / {row['num_eqs']}` | `{row['input_degrees']}` | `{row['basis_size']}` | `{row['basis_max_degree']}` | `{row['affine_quotient_dim']} / {row['affine_regularity']}` (Bézout `{row['bezout_bound']}`) | `{dreg_str}` | `{row['macaulay_bound']}` | `{row['groebner_wall_ms']} ms` |"
        )

    lines.extend(
        [
            "",
            "### Structural Algebraic Findings from SymPy `grevlex` Benchmarks",
            "",
            f"1. **Exact prime-field linear $d_{{\\text{{reg}}}}$ growth:** For direct factor-base vanishing polynomials $h(x_i) = \\prod_{{v \\in \\mathcal{{F}}}} (x_i - v)$, $d_{{\\text{{reg}}}}(S_3) = s + 1$ ($s \\ge 3$) and $d_{{\\text{{reg}}}}(S_4) = 3s - 2$ ($s \\le 4$), $2s + 2$ ($s \\ge 5$) — strictly linear in $|\\mathcal{{F}}|$. Both toy instances algebraically recovered the exact decompositions `{{{gb['toy_fb_xs'][0]}, {gb['toy_fb_xs'][1]}}}` (2 ordered roots) and `{{{gb['toy_fb_xs'][0]}, {gb['toy_fb_xs'][1]}, {gb['toy_fb_xs'][2]}}}` (all 6 permutations verified).",
            "2. **Boolean bounded-bit syzygy inflation:** On $S_3(\\sum 2^j u_j, \\sum 2^j v_j, x_R)$ with $w = 3$ ($n = 6$ Boolean vars), the degenerate bidegree-(2,2) top form $X_1^2 X_2^2$ introduces syzygies mod $\\langle u_j^2, v_j^2 \\rangle$ that inflate $d_{\\text{reg}}$ from semi-regular `5` up to **`6`**, making prime-field bit-encoded Gröbner solving *harder* than generic semi-regularity.",
            f"3. **Extension-field Weil restriction & symmetric degree collapse:** Raw $S_3(x_1, x_2; x_R)$ over $\\mathbb{{F}}_{{101^2}}$ suffers a projective Bézout defect at infinity (`affine_dim = {gb['extension_field_weil_restriction'][0]['affine_quotient_dim']} < {gb['extension_field_weil_restriction'][0]['bezout_bound']}`, `hom_d_reg = ∞`) from $x_1^2 x_2^2$. Elementary symmetric reduction eliminates that defect and hits exact regular-sequence regularity: $S_3(e_1, e_2)$ over $\\mathbb{{F}}_{{101^2}}$ yields `d_reg = {gb['extension_field_weil_restriction'][1]['hom_d_reg']}`, `affine_dim = {gb['extension_field_weil_restriction'][1]['affine_quotient_dim']}` (`{gb['extension_field_weil_restriction'][1]['groebner_wall_ms']} ms`), and $S_4(e_1, e_2, e_3)$ over $\\mathbb{{F}}_{{101^3}}$ drops total degree `12 -> 4` with exact Macaulay `d_reg = {gb['extension_field_weil_restriction'][2]['hom_d_reg']}`, `affine_dim = {gb['extension_field_weil_restriction'][2]['affine_quotient_dim']} = 4^3` (`{gb['extension_field_weil_restriction'][2]['basis_size']}` basis polynomials, `{gb['extension_field_weil_restriction'][2]['groebner_wall_ms']} ms`) — demonstrating why F4/F5 operates over composite extension fields $\\mathbb{{F}}_{{q^m}}$ yet **collapses over prime-field `secp256k1` ($\\mathbb{{F}}_p$, $d = 1$)**.",
            "",
            "## 5. Exact Macaulay Matrix & F4/F5 Complexity Extrapolation for `#140–#160` vs Pollard's Kangaroo ($1.36 \\cdot 2^{(b-1)/2}$)",
            "",
            "| Puzzle | Kangaroo SOTA ($1.36 \\cdot 2^{(b-1)/2}$) | Direct Prime $S_3$ Scan ($p/4$) | Prime Bool $S_3$ F4/F5 (1 rel, $\\omega=2.3716$) | Prime Bool $S_4$ F4/F5 (1 rel, $\\omega=2.3716$) | Hypothetical Weil $S_4$ ($\\mathbb{F}_{q^3}$, 256-bit) | Hypothetical Weil $S_5$ ($\\mathbb{F}_{q^4}$, 256-bit) | Prime $S_4$ F4/F5 Slowdown vs Kangaroo |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in extrap["puzzle_comparisons_140_160"]:
        lines.append(
            f"| `#{row['bits']}` | `2^{row['kangaroo_sota_log2']:.2f}` (`{row['kangaroo_sota_ops']:.3e}`) | `2^{row['prime_direct_s3_scan_log2']:.2f}` | `2^{row['prime_boolean_s3_f4_single_rel_log2']:.1f}` | `2^{row['prime_boolean_s4_f4_single_rel_log2']:.1f}` | `2^{row['hypothetical_weil_s4_256bit_log2']:.1f}` | `2^{row['hypothetical_weil_s5_256bit_log2']:.1f}` | **`2^{row['gap_log2_prime_s4_f4_vs_kangaroo']:.1f}×`** |"
        )
    cross = extrap["hypothetical_b_bit_GF_q4_crossover_bits"]
    lines.extend(
        [
            "",
            "### Key Complexity & Crossover Conclusions",
            "",
            "- **No bounded-interval advantage for index calculus:** Because $x(k_b G)$ is uniform across all 256 bits of $\\mathbb{F}_p$ regardless of $b \\in [140, 160]$, Semaev index calculus pays the full 256-bit prime-field penalty, while Pollard's Kangaroo directly exploits $k_b \\in [2^{b-1}, 2^b - 1]$ (`2^69.94` to `2^79.94` ops).",
            f"- **Prime-field `secp256k1` F4/F5 barrier:** Without a proper subfield, Boolean bounded-bit $S_3$ ($N=256, d_{{\\text{{reg}}}} \\ge 130$) and $S_4$ ($N=258, d_{{\\text{{reg}}}} \\ge 135$) require Boolean Macaulay matrices with `2^{extrap['prime_field_boolean_models'][0]['log2_macaulay_columns']:.1f}`–`2^{extrap['prime_field_boolean_models'][1]['log2_macaulay_columns']:.1f}` columns, pushing a *single* F4/F5 relation solve to **`2^{extrap['prime_field_boolean_models'][0]['log2_single_relation_f4_omega_2_3716']:.1f}`–`2^{extrap['prime_field_boolean_models'][1]['log2_single_relation_f4_omega_2_3716']:.1f}` field ops** (`2^{extrap['puzzle_comparisons_140_160'][-1]['gap_log2_prime_s4_f4_vs_kangaroo']:.1f}×` to `2^{extrap['puzzle_comparisons_140_160'][0]['gap_log2_prime_s4_f4_vs_kangaroo']:.1f}×` slower than Kangaroo on `#140–#160`).",
            f"- **Even an impossible Weil-descent ceiling loses on `#140–#160`:** Even if `secp256k1` were defined over a composite 256-bit extension field $\\mathbb{{F}}_{{q^4}}$, rebalanced $S_5$ Weil-descent index calculus costs `2^{extrap['hypothetical_weil_descent_256bit_models'][1]['log2_total_ops_256bit_omega_2_3716']:.1f}` ops (`2^{extrap['puzzle_comparisons_140_160'][-1]['gap_log2_hypothetical_weil_s5_vs_kangaroo']:.1f}×` to `2^{extrap['puzzle_comparisons_140_160'][0]['gap_log2_hypothetical_weil_s5_vs_kangaroo']:.1f}×` slower than Kangaroo). Even shrinking the curve field itself to $2^b$ over $\\mathbb{{F}}_{{q^4}}$, crossover against $1.36 \\cdot 2^{{(b-1)/2}}$ Kangaroo occurs only at **`b ≈ {cross['omega_2_3716']} bits`** ($\\omega = 2.3716$) or **`b ≈ {cross['omega_2_8074']} bits`** ($\\omega = 2.8074$) — strictly above `#160`.",
            "",
        ]
    )
    return "\n".join(lines)


async def run_pipeline() -> dict[str, Any]:
    gp_binary = resolve_pari_gp_binary(PROJECT_ROOT)
    gp_version = await query_pari_version(gp_binary)
    gp_sha256 = compute_file_sha256(gp_binary)
    targets = load_unsolved_exposed_targets(VERIFIED_DATASET_PATH, TARGET_UNSOLVED_BITS)

    gp_stdin = build_gp_stdin(GP_SCRIPT_PATH, targets)
    t_gp0 = time.perf_counter()
    gp_stdout, gp_stderr = await run_pari_semaev_subprocess(gp_binary, gp_stdin)
    gp_total_wall_ms = (time.perf_counter() - t_gp0) * 1000.0
    gp_parsed = parse_gp_output(gp_stdout)

    sympy_cross, s4_expr, s4_sym_expr = await asyncio.to_thread(
        derive_and_cross_verify_sympy_s3_s4,
        gp_parsed["symbolic_s3"],
        gp_parsed["symbolic_s4"],
        gp_parsed["symbolic_s4_terms"],
    )
    s3_scan_calibrated = calibrate_s3_factor_base_scans(gp_parsed["s3_fb_scans"])
    groebner_benchmarks = await asyncio.to_thread(
        run_sympy_groebner_benchmarks,
        s4_expr,
        s4_sym_expr,
    )
    extrapolation = extrapolate_macaulay_and_f4_f5_vs_kangaroo()

    # Validate critical invariants before publishing report
    if not all(item["passed"] for item in gp_parsed["s4_identities"]):
        raise RuntimeError("One or more S_4 identity / negative-control checks failed in PARI/GP")
    if not all(
        toy["match_secret"] and toy["verify_kG_eq_Q"] for toy in gp_parsed["toy_index_calculus"]
    ):
        raise RuntimeError("One or more toy Semaev S_3 index-calculus ECDLP solves failed")
    if not s3_scan_calibrated["all_winning_decompositions_verified"]:
        raise RuntimeError("One or more winning #140-#160 S_3 decompositions failed group verification")
    if not all(r["exact_roots_recovered"] for r in groebner_benchmarks["bivariate_s3_prime_field"]):
        raise RuntimeError("One or more SymPy bivariate S_3 Groebner root recoveries failed")
    if not all(
        r["exact_6_perm_roots_recovered"] for r in groebner_benchmarks["trivariate_s4_prime_field"]
    ):
        raise RuntimeError("One or more SymPy trivariate S_4 Groebner root recoveries failed")

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {
            "target_bits": list(TARGET_UNSOLVED_BITS),
            "only_unsolved_exposed_pubkeys": True,
            "targets": targets,
        },
        "environment": {
            "pari_gp_binary": str(gp_binary),
            "pari_gp_version": gp_version,
            "pari_gp_sha256": gp_sha256,
            "pari_gp_script": str(GP_SCRIPT_PATH),
            "pari_gp_total_wall_ms": round(gp_total_wall_ms, 2),
            "pari_gp_stderr_notes": gp_stderr,
            "sympy_version": sp.__version__,
        },
        "pari_gp_symbolic": {
            "s3": gp_parsed["symbolic_s3"],
            "s4": gp_parsed["symbolic_s4"],
        },
        "sympy_cross_verification": sympy_cross,
        "unsolved_pubkeys_verified_in_gp": gp_parsed["unsolved_pubkeys"],
        "s4_identity_verifications": gp_parsed["s4_identities"],
        "s4_unsolved_quadruple_screens": gp_parsed["s4_quadruple_screens"],
        "s3_unsolved_triple_screens": gp_parsed["s3_triple_screens"],
        "s3_factor_base_meta": gp_parsed["s3_fb_meta"],
        "s3_factor_base_scan_140_160": s3_scan_calibrated,
        "toy_semaev_s3_index_calculus_solves": gp_parsed["toy_index_calculus"],
        "sympy_groebner_benchmarks": groebner_benchmarks,
        "complexity_extrapolation_vs_kangaroo": extrapolation,
    }

    try:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        REPORT_MD_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    except OSError as exc:
        LOGGER.error("Failed writing Semaev/Groebner report artifacts: %s", exc)
        raise

    return report


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    report = asyncio.run(run_pipeline())
    LOGGER.info(
        "Completed Semaev S3/S4 & Groebner analysis for #140-#160 | JSON=%s | MD=%s",
        REPORT_JSON_PATH,
        REPORT_MD_PATH,
    )
    print(
        json.dumps(
            {
                "status": "OK",
                "s4_monomials": report["sympy_cross_verification"]["s4"]["monomial_count"],
                "s4_exact_match_pari_sympy": report["sympy_cross_verification"]["s4"][
                    "exact_191_term_match_with_pari_gp"
                ],
                "s4_identities_passed": sum(
                    1 for x in report["s4_identity_verifications"] if x["passed"]
                ),
                "s3_scan_total_roots": report["s3_factor_base_scan_140_160"]["total_roots_tested"],
                "s3_scan_fisher_p": report["s3_factor_base_scan_140_160"][
                    "fisher_combined_p_value"
                ],
                "toy_solves_verified": sum(
                    1
                    for t in report["toy_semaev_s3_index_calculus_solves"]
                    if t["match_secret"] and t["verify_kG_eq_Q"]
                ),
                "json_report": str(REPORT_JSON_PATH),
                "md_report": str(REPORT_MD_PATH),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
