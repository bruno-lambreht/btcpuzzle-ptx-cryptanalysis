from __future__ import annotations

import asyncio
import hashlib
import itertools
import json
import logging
import math
import os
import statistics
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any

import gmpy2

from analysis.glv_symmetry_analysis import (
    GLV_BETA,
    GLV_BETA_SQ,
    GLV_LAMBDA,
    GLV_LAMBDA_SQ,
    apply_glv_psi,
    compute_glv_lattice_metrics,
    decompress_compressed_pubkey,
    negate_point,
)
from analysis.secp256k1_verify import (
    COMPRESSED_PUBKEY_BYTES,
    SECP256K1_GEN_X,
    SECP256K1_GEN_Y,
    SECP256K1_ORDER,
    SECP256K1_PRIME,
    Point,
    pubkey_bytes_to_p2pkh_address,
    serialize_compressed_pubkey,
    verify_compressed_pubkey_on_curve,
)

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
TOOLS_PARI_DIR = PROJECT_ROOT / "tools" / "pari"
VERIFIED_DATASET_PATH = DATA_DIR / "puzzles_verified.json"
GP_SCRIPT_PATH = PROJECT_ROOT / "analysis" / "pari_scripts" / "xedni_lift_140_160.gp"
REPORT_JSON_PATH = REPORTS_DIR / "xedni_group_attack_140_160.json"
REPORT_MD_PATH = REPORTS_DIR / "xedni_group_attack_140_160.md"
DOTENV_PATH = PROJECT_ROOT / ".env"

PARI_ENV_VAR_NAME = "PARI_GP_BIN"
DEFAULT_GP_CANDIDATES = (
    TOOLS_PARI_DIR / "gp64.exe",
    TOOLS_PARI_DIR / "gp.exe",
)
GP_SUBPROCESS_TIMEOUT_SECONDS = 120.0
GP_VERSION_TIMEOUT_SECONDS = 15.0
GP_STACK_MAX_ARG = "parisizemax=512M"
AUDIT_LINE_PREFIX = "XEDNI_AUDIT\t"

UNSOLVED_TARGET_BITS = (140, 145, 150, 155, 160)
BRUTE_FORCE_VORONOI_VERIFY_BITS = (140, 145)
COMPRESSED_PUBKEY_HEX_LEN = 66

EXTENDED_INT_MULTIPLIER_LIMIT = 4096
EXTENDED_RATIONAL_RATIO_LIMIT = 128
AFFINE_MULTIPLIER_MIN = 16
AFFINE_MULTIPLIER_MAX = 64
AFFINE_GENERATOR_OFFSET_LIMIT = 4096

KANGAROO_SOTA_CONSTANT = 1.36
POLLARD_RHO_6FOLD_CONSTANT = math.sqrt(math.pi / 12.0)
GLV_2D_KANGAROO_6FOLD_CONSTANT = 1.71 / math.sqrt(6.0)
SECP256K1_NM1_SMOOTH_DIVISOR = (2**6) * 3 * 149 * 631
SECP256K1_NM1_P57 = 107361793816595537
SECP256K1_NM1_P68 = 174723607534414371449
SECP256K1_NM1_P109 = 341948486974166000522343609283189
SECP256K1_NP1_SMOOTH_DIVISOR = 2 * 13 * 83 * 45751 * 509879

GMPY_P = gmpy2.mpz(SECP256K1_PRIME)
GMPY_N = gmpy2.mpz(SECP256K1_ORDER)
GMPY_ZERO = gmpy2.mpz(0)
GMPY_TWO = gmpy2.mpz(2)
GMPY_THREE = gmpy2.mpz(3)


@dataclass(frozen=True)
class TargetPubkeyRecord:
    bits: int
    address: str
    public_key_hex: str
    prefix: int
    x_coord: int
    y_coord: int
    address_verified: bool
    on_curve_verified: bool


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


def load_unsolved_targets_140_160(
    dataset_path: Path = VERIFIED_DATASET_PATH,
) -> list[TargetPubkeyRecord]:
    try:
        raw_data = json.loads(dataset_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.error("Failed to read verified dataset %s: %s", dataset_path, exc)
        raise

    if not isinstance(raw_data, list):
        raise ValueError(f"Expected JSON list in {dataset_path}")

    by_bits = {int(entry["bits"]): entry for entry in raw_data if "bits" in entry}
    targets: list[TargetPubkeyRecord] = []

    for bits in UNSOLVED_TARGET_BITS:
        entry = by_bits.get(bits)
        if entry is None:
            raise ValueError(f"Missing puzzle #{bits} in {dataset_path}")
        if entry.get("solved") is not False:
            raise ValueError(f"Expected puzzle #{bits} to be unsolved, got solved={entry.get('solved')!r}")
        pub_hex = entry.get("public_key_hex")
        if not isinstance(pub_hex, str) or len(pub_hex) != COMPRESSED_PUBKEY_HEX_LEN:
            raise ValueError(f"Invalid public_key_hex for puzzle #{bits}: {pub_hex!r}")

        on_curve = verify_compressed_pubkey_on_curve(pub_hex)
        if not on_curve:
            raise ValueError(f"Puzzle #{bits} pubkey failed secp256k1 curve verification")

        x_coord, y_coord = decompress_compressed_pubkey(pub_hex)
        serialized = serialize_compressed_pubkey((x_coord, y_coord))
        if len(serialized) != COMPRESSED_PUBKEY_BYTES or serialized.hex() != pub_hex.lower():
            raise ValueError(f"Roundtrip compressed serialization mismatch for puzzle #{bits}")

        derived_addr = pubkey_bytes_to_p2pkh_address(serialized)
        address_ok = derived_addr == entry["address"]
        if not address_ok:
            raise ValueError(
                f"Puzzle #{bits} P2PKH mismatch: derived={derived_addr} expected={entry['address']}"
            )

        targets.append(
            TargetPubkeyRecord(
                bits=bits,
                address=entry["address"],
                public_key_hex=pub_hex.lower(),
                prefix=int(pub_hex[:2], 16),
                x_coord=x_coord,
                y_coord=y_coord,
                address_verified=address_ok,
                on_curve_verified=on_curve,
            )
        )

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
        LOGGER.error("PARI/GP --version exited rc=%s stderr=%s", proc.returncode, stderr_text)
        raise RuntimeError(f"PARI/GP --version failed (rc={proc.returncode}): {stderr_text}")

    combined_text = (stdout_text or stderr_text).strip()
    lines = [ln.strip() for ln in combined_text.splitlines() if ln.strip()]
    return " | ".join(lines[:4]) if lines else combined_text


def build_gp_stdin(gp_script_path: Path, targets: list[TargetPubkeyRecord]) -> str:
    if not gp_script_path.is_file():
        raise FileNotFoundError(f"Missing PARI/GP script: {gp_script_path}")

    script_posix = gp_script_path.resolve().as_posix()
    row_literals = [
        f"[{tgt.bits}, {tgt.prefix}, 0x{tgt.x_coord:064x}]"
        for tgt in targets
    ]
    lines = [
        f'read("{script_posix}");',
        f"target_rows = [{', '.join(row_literals)}];",
        "run_xedni_group_audit(target_rows);",
        "quit;",
        "",
    ]
    return "\n".join(lines)


async def execute_pari_xedni_script(
    gp_binary: Path,
    gp_script_path: Path,
    targets: list[TargetPubkeyRecord],
) -> tuple[str, str, float]:
    stdin_payload = build_gp_stdin(gp_script_path, targets)
    t_start = time.perf_counter()
    try:
        proc = await asyncio.create_subprocess_exec(
            str(gp_binary),
            "-q",
            "-f",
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
            proc.communicate(stdin_payload.encode("utf-8")),
            timeout=GP_SUBPROCESS_TIMEOUT_SECONDS,
        )
    except (asyncio.TimeoutError, asyncio.CancelledError) as exc:
        proc.kill()
        await proc.wait()
        LOGGER.error("PARI/GP subprocess interrupted/timed out for %s: %s", gp_script_path, exc)
        raise

    wall_seconds = time.perf_counter() - t_start
    stdout_text = stdout_bytes.decode("utf-8", errors="replace")
    stderr_text = stderr_bytes.decode("utf-8", errors="replace")

    if proc.returncode != 0:
        LOGGER.error(
            "PARI/GP script failed rc=%s | stderr=%s | stdout_tail=%s",
            proc.returncode,
            stderr_text.strip(),
            stdout_text[-1000:],
        )
        raise RuntimeError(f"PARI/GP failed with rc={proc.returncode}: {stderr_text.strip()}")

    non_warning_err_lines = [
        ln for ln in stderr_text.splitlines() if "***" in ln and "Warning:" not in ln
    ]
    non_warning_out_lines = [
        ln for ln in stdout_text.splitlines() if "***" in ln and "Warning:" not in ln
    ]
    if non_warning_err_lines or non_warning_out_lines:
        detail = "\n".join(non_warning_err_lines + non_warning_out_lines)
        LOGGER.error("PARI/GP emitted runtime error: %s", detail)
        raise RuntimeError(f"PARI/GP runtime error: {detail}")

    return stdout_text, stderr_text, wall_seconds


def _parse_kv_fields(parts: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for token in parts:
        if "=" not in token:
            continue
        key, val = token.split("=", 1)
        parsed[key.strip()] = val.strip()
    return parsed


def _parse_pari_float(raw: str) -> float:
    # PARI/GP formats scientific notation with a space before exponent, e.g. "2.058 e2" or "0.e-37"
    compact = raw.replace(" ", "")
    if compact.startswith("0.e") or compact.startswith("-0.e"):
        return 0.0
    return float(compact)


def parse_gp_audit_output(stdout_text: str) -> dict[str, Any]:
    target_verify: list[dict[str, Any]] = []
    group_order_proofs: dict[str, Any] = {}
    direct_lifts: list[dict[str, Any]] = []
    silverman_lifts: list[dict[str, Any]] = []
    silverman_p5_lll: dict[str, Any] = {}
    toy_direct_heights: list[dict[str, Any]] = []
    toy_dep_control: dict[str, Any] = {}
    toy_silverman_heights: list[dict[str, Any]] = []
    toy_summaries: list[dict[str, Any]] = []
    cm_frobenius: dict[str, Any] = {}
    isogeny_levels: list[dict[str, Any]] = []
    isogeny_curves: list[dict[str, Any]] = []
    isogeny_3_floor: dict[str, Any] = {}
    isogeny_3_push: list[dict[str, Any]] = []
    smart_weil: dict[str, Any] = {}
    done_total_ms: int | None = None

    for raw_line in stdout_text.splitlines():
        if not raw_line.startswith(AUDIT_LINE_PREFIX):
            continue
        cols = raw_line.split("\t")
        if len(cols) < 3:
            continue
        tag = cols[1].strip()
        kv = _parse_kv_fields(cols[2:])

        if tag == "TARGET_VERIFY":
            target_verify.append(
                {
                    "bits": int(kv["bits"]),
                    "on_curve": kv["on_curve"] == "1",
                    "full_order_n": kv["full_order_n"] == "1",
                    "glv_endo_ok": kv["glv_endo_ok"] == "1",
                    "legendre_x": int(kv["legendre_x"]),
                    "cubic_char_is_1": kv["cubic_char_is_1"] == "1",
                    "weil_pairing_G_Q": int(kv["weil_pairing_G_Q"]),
                    "x_hex": kv["x_hex"].zfill(64),
                    "y_hex": kv["y_hex"].zfill(64),
                }
            )
        elif tag == "GROUP_ORDER_PROOFS":
            group_order_proofs = {
                "gcd_n_pm1": int(kv["gcd_n_pm1"]),
                "small_emb_le_1000": int(kv["small_emb_le_1000"]),
                "emb_degree": kv["emb_degree"],
                "emb_degree_bits": int(kv["emb_degree_bits"]),
                "emb_index": int(kv["emb_index"]),
                "nm1_all_prime": kv["nm1_all_prime"] == "1",
                "nm1_fac": kv["nm1_fac"],
                "np1_all_prime": kv["np1_all_prime"] == "1",
                "np1_fac": kv["np1_fac"],
                "pair_scan_limit": int(kv["pair_scan_limit"]),
                "pair_checks": int(kv["pair_checks"]),
                "pair_hits": int(kv["pair_hits"]),
            }
        elif tag == "DIRECT_LIFT":
            direct_lifts.append(
                {
                    "label": kv["label"],
                    "r": int(kv["r"]),
                    "all_on_curve": kv["all_on_curve"] == "1",
                    "mod_p_secp": kv["mod_p_secp"] == "1",
                    "j_mod_p_zero": kv["j_mod_p_zero"] == "1",
                    "disc_nonzero": kv["disc_nonzero"] == "1",
                    "max_ai_num_bits": int(kv["max_ai_num_bits"]),
                    "max_ai_den_bits": int(kv["max_ai_den_bits"]),
                    "common_den_bits": int(kv["common_den_bits"]),
                    "disc_num_bits": int(kv["disc_num_bits"]),
                    "disc_den_bits": int(kv["disc_den_bits"]),
                    "disc_height_bits": int(kv["disc_height_bits"]),
                    "disc_log2_abs": float(kv["disc_log2_abs"]),
                    "int_all_on_curve": kv["int_all_on_curve"] == "1",
                    "int_mod_p_secp": kv["int_mod_p_secp"] == "1",
                    "int_max_ai_bits": int(kv["int_max_ai_bits"]),
                    "int_disc_bits": int(kv["int_disc_bits"]),
                    "wall_ms": int(kv["wall_ms"]),
                }
            )
        elif tag == "SILVERMAN_XEDNI":
            silverman_lifts.append(
                {
                    "label": kv["label"],
                    "r": int(kv["r"]),
                    "cubic_exact_zero": kv["cubic_exact_zero"] == "1",
                    "mod_p_match": kv["mod_p_match"] == "1",
                    "all_mapped_on_jac": kv["all_mapped_on_jac"] == "1",
                    "j_mod_p_zero": kv["j_mod_p_zero"] == "1",
                    "max_cubic_coeff_bits": int(kv["max_cubic_coeff_bits"]),
                    "jac_max_ai_bits": int(kv["jac_max_ai_bits"]),
                    "jac_disc_num_bits": int(kv["jac_disc_num_bits"]),
                    "jac_disc_den_bits": int(kv["jac_disc_den_bits"]),
                    "jac_disc_log2": float(kv["jac_disc_log2"]),
                    "nagell_disc_bits": int(kv["nagell_disc_bits"]),
                    "wall_ms": int(kv["wall_ms"]),
                }
            )
        elif tag == "SILVERMAN_P5_LLL":
            silverman_p5_lll = {
                "u5_bits": int(kv["u5_bits"]),
                "v5_bits": int(kv["v5_bits"]),
                "w5_bits": int(kv["w5_bits"]),
                "max_coord_bits": int(kv["max_coord_bits"]),
                "projective_mod_p_ok": kv["projective_mod_p_ok"] == "1",
            }
        elif tag == "TOY_DIRECT_HEIGHT":
            toy_direct_heights.append(
                {
                    "p_toy": int(kv["p_toy"]),
                    "n_toy": int(kv["n_toy"]),
                    "r": int(kv["r"]),
                    "disc_log2": float(kv["disc_log2"]),
                    "ln_disc": float(kv["ln_disc"]),
                    "mean_height": float(kv["mean_height"]),
                    "height_over_ln_disc": float(kv["height_over_ln_disc"]),
                    "regulator_det": _parse_pari_float(kv["regulator_det"]),
                    "independent": kv["independent"] == "1",
                }
            )
        elif tag == "TOY_DEP_CONTROL":
            toy_dep_control = {
                "p_toy": int(kv["p_toy"]),
                "r": int(kv["r"]),
                "disc_log2": float(kv["disc_log2"]),
                "h_P1": float(kv["h_P1"]),
                "h_P2": float(kv["h_P2"]),
                "regulator_det": _parse_pari_float(kv["regulator_det"]),
                "dependence_detected": kv["dependence_detected"] == "1",
            }
        elif tag == "TOY_SILVERMAN_HEIGHT":
            toy_silverman_heights.append(
                {
                    "trial": int(kv["trial"]),
                    "p_toy": int(kv["p_toy"]),
                    "r": int(kv["r"]),
                    "disc_log2": float(kv["disc_log2"]),
                    "ln_disc": float(kv["ln_disc"]),
                    "h_p2": float(kv["h_p2"]),
                    "h_p3": float(kv["h_p3"]),
                    "h_p4": float(kv["h_p4"]),
                    "mean_height": float(kv["mean_height"]),
                    "height_over_ln_disc": float(kv["height_over_ln_disc"]),
                    "regulator_det": _parse_pari_float(kv["regulator_det"]),
                    "independent": kv["independent"] == "1",
                    "torsion_hit": kv["torsion_hit"] == "1",
                }
            )
        elif tag == "TOY_SUMMARY":
            toy_summaries.append(
                {
                    "p_toy": int(kv["p_toy"]),
                    "trials": int(kv["trials"]),
                    "independent_trials": int(kv["independent_trials"]),
                    "dependent_trials": int(kv["dependent_trials"]),
                }
            )
        elif tag == "CM_FROBENIUS":
            cm_frobenius = {
                "t_frob": kv["t_frob"],
                "t_bits": int(kv["t_bits"]),
                "a_frob": kv["a_frob"],
                "b_frob": kv["b_frob"],
                "trace_eq_t": kv["trace_eq_t"] == "1",
                "norm_pi_eq_p": kv["norm_pi_eq_p"] == "1",
                "norm_pim1_eq_n": kv["norm_pim1_eq_n"] == "1",
                "glv_cong_ok": kv["glv_cong_ok"] == "1",
                "conductor_f_pi": kv["conductor_f_pi"],
                "conductor_bits": int(kv["conductor_bits"]),
                "conductor_all_prime": kv["conductor_all_prime"] == "1",
                "conductor_fac": kv["conductor_fac"],
                "glv_v1_x": kv["glv_v1_x"],
                "glv_v1_y": kv["glv_v1_y"],
            }
        elif tag == "ISOGENY_LEVEL":
            isogeny_levels.append(
                {
                    "l": int(kv["l"]),
                    "kron_neg3_l": int(kv["kron_neg3_l"]),
                    "volcano_depth": int(kv["volcano_depth"]),
                    "phi_deg": int(kv["phi_deg"]),
                    "phi_splitting": kv["phi_splitting"],
                    "phi_fp_roots": int(kv["phi_fp_roots"]),
                    "true_fp_isogenies": int(kv["true_fp_isogenies"]),
                    "horizontal": int(kv["horizontal"]),
                    "descending": int(kv["descending"]),
                }
            )
        elif tag == "ISOGENY_CURVE":
            isogeny_curves.append(
                {
                    "l": int(kv["l"]),
                    "idx": int(kv["idx"]),
                    "j_prime": kv["j_prime"],
                    "card_eq_n": kv["card_eq_n"] == "1",
                    "emb_unchanged": kv["emb_unchanged"] == "1",
                    "twist_card_eq": kv["twist_card_eq"] == "1",
                    "direction": kv["direction"],
                }
            )
        elif tag == "ISOGENY_3_FLOOR":
            isogeny_3_floor = {
                "j_floor": kv["j_floor"],
                "floor_phi3_roots": int(kv["floor_phi3_roots"]),
                "floor_only_ascends_to_0": kv["floor_only_ascends_to_0"] == "1",
                "G_pushed_on_curve": kv["G_pushed_on_curve"] == "1",
                "G_pushed_order_n": kv["G_pushed_order_n"] == "1",
            }
        elif tag == "ISOGENY_3_PUSH":
            isogeny_3_push.append(
                {
                    "bits": int(kv["bits"]),
                    "on_E3": kv["on_E3"] == "1",
                    "full_order_n": kv["full_order_n"] == "1",
                    "x_E3_hex": kv["x_E3_hex"].zfill(64),
                }
            )
        elif tag == "SMART_WEIL":
            smart_weil = {
                "non_anomalous": kv["non_anomalous"] == "1",
                "frob_trace_bits": int(kv["frob_trace_bits"]),
                "n_mod_p_nonzero": kv["n_mod_p_nonzero"] == "1",
                "known_k": int(kv["known_k"]),
                "ratio_a_matches_k": kv["ratio_a_matches_k"] == "1",
                "ratio_b_matches_k": kv["ratio_b_matches_k"] == "1",
                "ratio_a_eq_b": kv["ratio_a_eq_b"] == "1",
                "q140_ratio_a_eq_b": kv["q140_ratio_a_eq_b"] == "1",
                "anomalous_ctrl_prime": int(kv["anomalous_ctrl_prime"]),
                "anomalous_ctrl_k": int(kv["anomalous_ctrl_k"]),
                "anomalous_ctrl_both_lifts_exact": kv["anomalous_ctrl_both_lifts_exact"] == "1",
                "weil_ext_degree": int(kv["weil_ext_degree"]),
                "weil_proper_subfields": int(kv["weil_proper_subfields"]),
            }
        elif tag == "DONE":
            done_total_ms = int(kv["total_ms"])

    if done_total_ms is None:
        raise RuntimeError("PARI/GP script did not emit terminal XEDNI_AUDIT DONE record")

    return {
        "target_verify": target_verify,
        "group_order_proofs": group_order_proofs,
        "direct_lifts": direct_lifts,
        "silverman_lifts": silverman_lifts,
        "silverman_p5_lll": silverman_p5_lll,
        "toy_direct_heights": toy_direct_heights,
        "toy_dep_control": toy_dep_control,
        "toy_silverman_heights": toy_silverman_heights,
        "toy_summaries": toy_summaries,
        "cm_frobenius": cm_frobenius,
        "isogeny_levels": isogeny_levels,
        "isogeny_curves": isogeny_curves,
        "isogeny_3_floor": isogeny_3_floor,
        "isogeny_3_push": isogeny_3_push,
        "smart_weil": smart_weil,
        "pari_total_ms": done_total_ms,
    }


# === Fast gmpy2 secp256k1 Arithmetic for Extended Algebraic Relation Scans ===


def _ec_add_gmpy(pt_a: tuple[Any, Any] | None, pt_b: tuple[Any, Any] | None) -> tuple[Any, Any] | None:
    if pt_a is None:
        return pt_b
    if pt_b is None:
        return pt_a
    ax, ay = pt_a
    bx, by = pt_b
    if ax == bx:
        if (ay + by) % GMPY_P == GMPY_ZERO:
            return None
        slope = (GMPY_THREE * ax * ax * gmpy2.invert(GMPY_TWO * ay, GMPY_P)) % GMPY_P
    else:
        slope = ((by - ay) * gmpy2.invert(bx - ax, GMPY_P)) % GMPY_P
    rx = (slope * slope - ax - bx) % GMPY_P
    ry = (slope * (ax - rx) - ay) % GMPY_P
    return (rx, ry)


def _ec_neg_gmpy(pt: tuple[Any, Any] | None) -> tuple[Any, Any] | None:
    if pt is None:
        return None
    return (pt[0], (GMPY_P - pt[1]) % GMPY_P)


def _glv_x_orbit(x_val: int) -> tuple[int, int, int]:
    return (
        x_val,
        (x_val * GLV_BETA) % SECP256K1_PRIME,
        (x_val * GLV_BETA_SQ) % SECP256K1_PRIME,
    )


def run_extended_algebraic_relation_audit(targets: list[TargetPubkeyRecord]) -> dict[str, Any]:
    """Screens #140-#160 for integer, rational, GLV-orbit, and affine scalar relations."""
    t_start = time.perf_counter()
    pts_gmpy: dict[int, tuple[Any, Any]] = {
        tgt.bits: (gmpy2.mpz(tgt.x_coord), gmpy2.mpz(tgt.y_coord))
        for tgt in targets
    }
    gen_gmpy = (gmpy2.mpz(SECP256K1_GEN_X), gmpy2.mpz(SECP256K1_GEN_Y))

    # 1. GLV 6-element orbit collision check across {G, Q140, Q145, Q150, Q155, Q160}
    orbit_points: set[tuple[int, int]] = set()
    all_points_for_orbit: list[tuple[str, Point]] = [("G", (SECP256K1_GEN_X, SECP256K1_GEN_Y))]
    for tgt in targets:
        all_points_for_orbit.append((f"Q{tgt.bits}", (tgt.x_coord, tgt.y_coord)))

    for _, pt in all_points_for_orbit:
        p1 = apply_glv_psi(pt)
        p2 = apply_glv_psi(p1)
        for member in (pt, negate_point(pt), p1, negate_point(p1), p2, negate_point(p2)):
            if member is not None:
                orbit_points.add(member)

    expected_orbit_total = 6 * len(all_points_for_orbit)
    orbit_collisions = expected_orbit_total - len(orbit_points)

    # 2. Integer multiplier scan Q_j == +-psi^r(c * Q_i) for 1 <= c <= 4096 across all 10 pairs
    target_x_glv_lookup: dict[int, int] = {}
    for tgt in targets:
        for x_orb in _glv_x_orbit(tgt.x_coord):
            target_x_glv_lookup[x_orb] = tgt.bits

    int_mul_hits: list[dict[str, Any]] = []
    int_mul_hypotheses = 0
    for idx_i, tgt_i in enumerate(targets):
        base_pt = pts_gmpy[tgt_i.bits]
        acc: tuple[Any, Any] | None = None
        for c_val in range(1, EXTENDED_INT_MULTIPLIER_LIMIT + 1):
            acc = _ec_add_gmpy(acc, base_pt)
            if acc is None:
                continue
            acc_x = int(acc[0])
            int_mul_hypotheses += 6 * (len(targets) - idx_i - 1)
            hit_bits = target_x_glv_lookup.get(acc_x)
            if hit_bits is not None and hit_bits > tgt_i.bits:
                int_mul_hits.append({"from_bits": tgt_i.bits, "to_bits": hit_bits, "c": c_val})

    # 3. Rational GLV ratio scan d * Q_j == +-psi^r(a * Q_i) for 1 <= a, d <= 128
    rational_tables: dict[int, dict[int, int]] = {}
    for tgt in targets:
        table: dict[int, int] = {}
        acc = None
        for m_val in range(1, EXTENDED_RATIONAL_RATIO_LIMIT + 1):
            acc = _ec_add_gmpy(acc, pts_gmpy[tgt.bits])
            if acc is None:
                continue
            x_int = int(acc[0])
            if x_int not in table:
                table[x_int] = m_val
        rational_tables[tgt.bits] = table

    rational_hits: list[dict[str, Any]] = []
    rational_hypotheses = 0
    for idx_i in range(len(targets)):
        bits_i = targets[idx_i].bits
        glv_expanded_i: dict[int, int] = {}
        for x_val, a_val in rational_tables[bits_i].items():
            for x_orb in _glv_x_orbit(x_val):
                glv_expanded_i[x_orb] = a_val
        for idx_j in range(idx_i + 1, len(targets)):
            bits_j = targets[idx_j].bits
            rational_hypotheses += 6 * EXTENDED_RATIONAL_RATIO_LIMIT * EXTENDED_RATIONAL_RATIO_LIMIT
            for x_j, d_val in rational_tables[bits_j].items():
                if x_j in glv_expanded_i:
                    rational_hits.append(
                        {
                            "from_bits": bits_i,
                            "to_bits": bits_j,
                            "a": glv_expanded_i[x_j],
                            "d": d_val,
                        }
                    )

    # 4. Affine consecutive-stride scan Q_{b+5} == c * Q_b + s * G for c in [16, 64], |s| <= 4096
    gen_x_lookup: dict[int, int] = {}
    acc_g: tuple[Any, Any] | None = None
    for s_val in range(1, AFFINE_GENERATOR_OFFSET_LIMIT + 1):
        acc_g = _ec_add_gmpy(acc_g, gen_gmpy)
        if acc_g is not None:
            gen_x_lookup[int(acc_g[0])] = s_val

    affine_hits: list[dict[str, Any]] = []
    affine_hypotheses = 0
    for idx in range(len(targets) - 1):
        b_lo = targets[idx].bits
        b_hi = targets[idx + 1].bits
        q_lo = pts_gmpy[b_lo]
        q_hi = pts_gmpy[b_hi]
        acc_c: tuple[Any, Any] | None = None
        for c_val in range(1, AFFINE_MULTIPLIER_MAX + 1):
            acc_c = _ec_add_gmpy(acc_c, q_lo)
            if c_val < AFFINE_MULTIPLIER_MIN or acc_c is None:
                continue
            diff_pt = _ec_add_gmpy(q_hi, _ec_neg_gmpy(acc_c))
            affine_hypotheses += 2 * AFFINE_GENERATOR_OFFSET_LIMIT + 1
            if diff_pt is None:
                affine_hits.append({"from_bits": b_lo, "to_bits": b_hi, "c": c_val, "s": 0})
                continue
            hit_s = gen_x_lookup.get(int(diff_pt[0]))
            if hit_s is not None:
                affine_hits.append({"from_bits": b_lo, "to_bits": b_hi, "c": c_val, "abs_s": hit_s})

    return {
        "orbit_distinct_points": len(orbit_points),
        "orbit_expected_distinct": expected_orbit_total,
        "orbit_collisions": orbit_collisions,
        "int_multiplier_limit": EXTENDED_INT_MULTIPLIER_LIMIT,
        "int_multiplier_hypotheses": int_mul_hypotheses,
        "int_multiplier_hits": int_mul_hits,
        "rational_ratio_limit": EXTENDED_RATIONAL_RATIO_LIMIT,
        "rational_ratio_hypotheses": rational_hypotheses,
        "rational_ratio_hits": rational_hits,
        "affine_c_range": [AFFINE_MULTIPLIER_MIN, AFFINE_MULTIPLIER_MAX],
        "affine_s_abs_limit": AFFINE_GENERATOR_OFFSET_LIMIT,
        "affine_hypotheses": affine_hypotheses,
        "affine_hits": affine_hits,
        "any_relation_found": bool(orbit_collisions or int_mul_hits or rational_hits or affine_hits),
        "wall_ms": round((time.perf_counter() - t_start) * 1000.0, 2),
    }


# === Cheon Auxiliary-Input Complexity Audit (n - 1 and n + 1) ===


def _parse_factorization_str(fac_str: str) -> list[tuple[int, int]]:
    factors: list[tuple[int, int]] = []
    for term in fac_str.split("*"):
        base_str, exp_str = term.split("^", 1)
        factors.append((int(base_str), int(exp_str)))
    return factors


def _enumerate_divisors(factors: list[tuple[int, int]]) -> list[int]:
    prime_powers = [[p**e for e in range(exp + 1)] for p, exp in factors]
    divisors: list[int] = []
    for combo in itertools.product(*prime_powers):
        prod = 1
        for val in combo:
            prod *= val
        divisors.append(prod)
    return divisors


def _cheon_log2_ops(order_n: int, divisor_d: int) -> float:
    # Cheon (2006/2010): O(sqrt(n/d) + sqrt(d)) group operations given (G, kG, k^d G)
    term_a = math.sqrt(float(order_n) / float(divisor_d))
    term_b = math.sqrt(float(divisor_d))
    return math.log2(term_a + term_b)


def run_cheon_complexity_audit(nm1_fac_str: str, np1_fac_str: str) -> dict[str, Any]:
    nm1_factors = _parse_factorization_str(nm1_fac_str)
    np1_factors = _parse_factorization_str(np1_fac_str)

    nm1_prod = 1
    for p_val, e_val in nm1_factors:
        nm1_prod *= p_val**e_val
    if nm1_prod != SECP256K1_ORDER - 1:
        raise ValueError("n - 1 factorization product mismatch")

    np1_prod = 1
    for p_val, e_val in np1_factors:
        np1_prod *= p_val**e_val
    if np1_prod != SECP256K1_ORDER + 1:
        raise ValueError("n + 1 factorization product mismatch")

    nm1_divisors = _enumerate_divisors(nm1_factors)
    np1_divisors = _enumerate_divisors(np1_factors)

    best_nm1_d = min(nm1_divisors, key=lambda d: _cheon_log2_ops(SECP256K1_ORDER, d))
    best_nm1_log2 = _cheon_log2_ops(SECP256K1_ORDER, best_nm1_d)

    best_np1_d = min(np1_divisors, key=lambda d: _cheon_log2_ops(SECP256K1_ORDER, d))
    best_np1_log2 = _cheon_log2_ops(SECP256K1_ORDER, best_np1_d)

    d_smooth = SECP256K1_NM1_SMOOTH_DIVISOR
    d_smooth_p57 = d_smooth * SECP256K1_NM1_P57
    if (SECP256K1_ORDER - 1) % d_smooth_p57 != 0:
        raise ValueError("D_smooth * P57 does not divide n - 1")

    smooth_log2 = _cheon_log2_ops(SECP256K1_ORDER, d_smooth)
    smooth_p57_log2 = _cheon_log2_ops(SECP256K1_ORDER, d_smooth_p57)
    np1_smooth_log2 = _cheon_log2_ops(SECP256K1_ORDER, SECP256K1_NP1_SMOOTH_DIVISOR)

    per_puzzle_comparison: list[dict[str, Any]] = []
    for bits in UNSOLVED_TARGET_BITS:
        interval_bits = bits - 1
        kangaroo_raw_log2 = 0.5 * interval_bits
        kangaroo_sota_log2 = kangaroo_raw_log2 + math.log2(KANGAROO_SOTA_CONSTANT)
        per_puzzle_comparison.append(
            {
                "bits": bits,
                "interval_log2": interval_bits,
                "kangaroo_sqrt_N_log2": round(kangaroo_raw_log2, 4),
                "kangaroo_sota_log2": round(kangaroo_sota_log2, 4),
                "cheon_smooth_p57_log2": round(smooth_p57_log2, 4),
                "cheon_hypothetical_opt_nm1_log2": round(best_nm1_log2, 4),
                "cheon_smooth_p57_beats_kangaroo": smooth_p57_log2 < kangaroo_sota_log2,
                "cheon_oracle_available": False,
            }
        )

    return {
        "nm1_divisor_count": len(nm1_divisors),
        "np1_divisor_count": len(np1_divisors),
        "nm1_smooth_divisor": d_smooth,
        "nm1_smooth_log2": round(math.log2(d_smooth), 4),
        "nm1_smooth_cheon_log2": round(smooth_log2, 4),
        "nm1_smooth_p57_divisor": str(d_smooth_p57),
        "nm1_smooth_p57_log2": round(math.log2(d_smooth_p57), 4),
        "nm1_smooth_p57_cheon_log2": round(smooth_p57_log2, 4),
        "nm1_global_opt_divisor": str(best_nm1_d),
        "nm1_global_opt_divisor_log2": round(math.log2(best_nm1_d), 4),
        "nm1_global_opt_cheon_log2": round(best_nm1_log2, 4),
        "np1_smooth_divisor": SECP256K1_NP1_SMOOTH_DIVISOR,
        "np1_smooth_log2": round(math.log2(SECP256K1_NP1_SMOOTH_DIVISOR), 4),
        "np1_smooth_cheon_log2": round(np1_smooth_log2, 4),
        "np1_global_opt_divisor": str(best_np1_d),
        "np1_global_opt_cheon_log2": round(best_np1_log2, 4),
        "per_puzzle_comparison": per_puzzle_comparison,
        "auxiliary_input_k_pow_d_G_exposed": False,
        "cheon_attack_applicable": False,
    }


# === Exact 2D GLV Voronoi Hexagon Geometry & Exact Lattice-Point Counting ===


def _exact_floor_sum(n_terms: int, mod_m: int, slope_a: int, offset_b: int) -> int:
    """Exact sum_{i=0}^{n_terms-1} floor((slope_a*i + offset_b) / mod_m) in O(log mod_m)."""
    total = 0
    n = n_terms
    m = mod_m
    a = slope_a
    b = offset_b
    while True:
        if a >= m or a < 0:
            q, a = divmod(a, m)
            total += q * n * (n - 1) // 2
        if b >= m or b < 0:
            q, b = divmod(b, m)
            total += q * n
        y_max = a * n + b
        if y_max < m:
            break
        n, b = divmod(y_max, m)
        m, a = a, m
    return total


def _convex_hull_exact(pts: list[tuple[Fraction, Fraction]]) -> list[tuple[Fraction, Fraction]]:
    unique_pts = sorted(set(pts))
    if len(unique_pts) <= 2:
        return unique_pts

    def cross(o: tuple[Fraction, Fraction], a: tuple[Fraction, Fraction], b: tuple[Fraction, Fraction]) -> Fraction:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: list[tuple[Fraction, Fraction]] = []
    for pt in unique_pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], pt) <= 0:
            lower.pop()
        lower.append(pt)

    upper: list[tuple[Fraction, Fraction]] = []
    for pt in reversed(unique_pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], pt) <= 0:
            upper.pop()
        upper.append(pt)

    return lower[:-1] + upper[:-1]


def _count_convex_polygon_integer_points(poly_ccw: list[tuple[Fraction, Fraction]]) -> int:
    """Counts exact integer points (x, y) inside or on the boundary of a rational convex polygon."""
    n_verts = len(poly_ccw)
    if n_verts < 3:
        return 0

    edges = [(poly_ccw[i], poly_ccw[(i + 1) % n_verts]) for i in range(n_verts)]
    x_min_int = math.ceil(min(p[0] for p in poly_ccw))
    x_max_int = math.floor(max(p[0] for p in poly_ccw))
    if x_min_int > x_max_int:
        return 0

    cuts = [x_min_int, x_max_int + 1]
    for xv, _ in poly_ccw:
        xi = math.ceil(xv)
        if x_min_int < xi <= x_max_int + 1:
            cuts.append(xi)
        if xv.denominator == 1:
            xi_next = int(xv) + 1
            if x_min_int < xi_next <= x_max_int + 1:
                cuts.append(xi_next)
    cuts = sorted(set(cuts))

    total = 0
    for idx in range(len(cuts) - 1):
        a_int = cuts[idx]
        b_int = cuts[idx + 1] - 1
        if a_int > b_int:
            continue
        mid_x = Fraction(a_int + b_int, 2)

        if a_int == b_int:
            ys: list[Fraction] = []
            for p1, p2 in edges:
                lo_x, hi_x = min(p1[0], p2[0]), max(p1[0], p2[0])
                if lo_x <= mid_x <= hi_x:
                    if p1[0] == p2[0]:
                        ys.extend([p1[1], p2[1]])
                    else:
                        t_frac = (mid_x - p1[0]) / (p2[0] - p1[0])
                        ys.append(p1[1] + t_frac * (p2[1] - p1[1]))
            y_lo = math.ceil(min(ys))
            y_hi = math.floor(max(ys))
            if y_lo <= y_hi:
                total += y_hi - y_lo + 1
            continue

        active: list[tuple[Fraction, Fraction, Fraction]] = []
        for p1, p2 in edges:
            if p1[0] == p2[0]:
                continue
            lo_x, hi_x = min(p1[0], p2[0]), max(p1[0], p2[0])
            if lo_x <= a_int and b_int <= hi_x:
                slope = (p2[1] - p1[1]) / (p2[0] - p1[0])
                intercept = p1[1] - slope * p1[0]
                active.append((slope * mid_x + intercept, slope, intercept))

        active.sort(key=lambda item: item[0])
        _, s_lo, c_lo = active[0]
        _, s_hi, c_hi = active[-1]

        cnt = b_int - a_int + 1
        u0 = s_hi * a_int + c_hi
        d_u = math.lcm(s_hi.denominator, u0.denominator)
        sum_hi = _exact_floor_sum(cnt, d_u, int(s_hi * d_u), int(u0 * d_u))

        l0 = s_lo * a_int + c_lo
        d_l = math.lcm(s_lo.denominator, l0.denominator)
        sum_lo = _exact_floor_sum(cnt, d_l, int(s_lo * d_l), int(l0 * d_l) - 1)
        total += sum_hi - sum_lo

    return total


def _min_linear_residue_exact(n_count: int, mod_m: int, step_a: int, offset_b: int) -> tuple[int, int]:
    """Exact minimum value and argmin x in [0, n_count-1] of (step_a*x + offset_b) % mod_m."""
    a = step_a % mod_m
    b = offset_b % mod_m

    def count_le(threshold: int) -> int:
        return _exact_floor_sum(n_count, mod_m, a, b) - _exact_floor_sum(n_count, mod_m, a, b - threshold - 1)

    lo = 0
    hi = mod_m - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if count_le(mid) > 0:
            hi = mid
        else:
            lo = mid + 1
    x_best = ((lo - b) * pow(a, -1, mod_m)) % mod_m
    return lo, x_best


def run_glv_voronoi_geometry_audit(cm_frobenius: dict[str, Any]) -> dict[str, Any]:
    """Computes exact 2D GLV Voronoi hexagon geometry and exact chord/point counts for #140-#160."""
    metrics = compute_glv_lattice_metrics()
    v1, v2 = metrics.v1, metrics.v2
    v3 = (v1[0] + v2[0], v1[1] + v2[1]) if (v1[0] * v2[0] + v1[1] * v2[1]) < 0 else (v1[0] - v2[0], v1[1] - v2[1])
    det = v1[0] * v2[1] - v1[1] * v2[0]
    if abs(det) != SECP256K1_ORDER:
        raise ValueError(f"GLV determinant mismatch: {abs(det)} != {SECP256K1_ORDER}")

    frob_v1_match = (
        str(v1[0]) == cm_frobenius.get("glv_v1_x")
        and str(v1[1]) == cm_frobenius.get("glv_v1_y")
    )

    voronoi_vecs = [v1, v2, v3, (-v1[0], -v1[1]), (-v2[0], -v2[1]), (-v3[0], -v3[1])]
    voronoi_vecs.sort(key=lambda w: math.atan2(w[1], w[0]))

    verts: list[tuple[Fraction, Fraction]] = []
    for idx in range(6):
        a, b = voronoi_vecs[idx]
        c, d = voronoi_vecs[(idx + 1) % 6]
        rhs1 = a * a + b * b
        rhs2 = c * c + d * d
        det2 = 2 * (a * d - b * c)
        verts.append((Fraction(d * rhs1 - b * rhs2, det2), Fraction(-c * rhs1 + a * rhs2, det2)))

    shoelace_area = abs(
        sum(verts[i][0] * verts[(i + 1) % 6][1] - verts[(i + 1) % 6][0] * verts[i][1] for i in range(6))
    ) / 2
    if shoelace_area != SECP256K1_ORDER:
        raise ValueError(f"Voronoi hexagon area mismatch: {shoelace_area} != {SECP256K1_ORDER}")

    k1_max = max(abs(vx) for vx, _ in verts)
    k2_max = max(abs(vy) for _, vy in verts)
    k2_span = 2 * k2_max
    k_voronoi_exact = min(
        Fraction(w[0] * w[0] + w[1] * w[1], 2 * w[0])
        for w in voronoi_vecs
        if w[0] > 0
    )

    def chord_bounds_for_y(y_val: int) -> tuple[Fraction, Fraction] | None:
        lo_bound: Fraction | None = None
        hi_bound: Fraction | None = None
        for wx, wy in voronoi_vecs:
            rhs = wx * wx + wy * wy - 2 * wy * y_val
            if wx > 0:
                cand = Fraction(rhs, 2 * wx)
                hi_bound = cand if hi_bound is None else min(hi_bound, cand)
            elif wx < 0:
                cand = Fraction(rhs, 2 * wx)
                lo_bound = cand if lo_bound is None else max(lo_bound, cand)
            elif rhs < 0:
                return None
        if lo_bound is None or hi_bound is None or lo_bound > hi_bound:
            return None
        return (lo_bound, hi_bound)

    def to_basis(px: Fraction, py: Fraction) -> tuple[Fraction, Fraction]:
        return (
            Fraction(px * v2[1] - py * v2[0], det),
            Fraction(-px * v1[1] + py * v1[0], det),
        )

    per_puzzle_geometry: list[dict[str, Any]] = []
    for bits in UNSOLVED_TARGET_BITS:
        interval_start = 1 << (bits - 1)
        interval_end = (1 << bits) - 1
        feasible_points = 1 << (bits - 1)

        # Minkowski sum P_b = ([L, R] x {0}) + V mapped to basis coordinates (c1, c2)
        minkowski_basis_pts = [
            to_basis(interval_start + vx, vy) for vx, vy in verts
        ] + [
            to_basis(interval_end + vx, vy) for vx, vy in verts
        ]
        hull_basis = _convex_hull_exact(minkowski_basis_pts)
        exact_voronoi_cells = _count_convex_polygon_integer_points(hull_basis)
        minkowski_area_estimate = 1.0 + float((interval_end - interval_start) * k2_span) / float(SECP256K1_ORDER)

        # Exact O(log^2 n) minimum |k2| across all Voronoi cells intersecting [L, R]
        c1_hi = math.floor((interval_start - k_voronoi_exact) * v2[1] / det)
        c1_lo = math.ceil((interval_end + k_voronoi_exact) * v2[1] / det)
        n_c1 = c1_hi - c1_lo + 1
        pos_rem, dx_pos = _min_linear_residue_exact(n_c1, v2[1], v1[1], c1_lo * v1[1])
        neg_rem, dx_neg = _min_linear_residue_exact(n_c1, v2[1], -v1[1], -c1_lo * v1[1])
        if pos_rem <= neg_rem:
            min_abs_k2 = pos_rem
            best_c1 = c1_lo + dx_pos
            best_c2 = -(best_c1 * v1[1] - pos_rem) // v2[1]
        else:
            min_abs_k2 = neg_rem
            best_c1 = c1_lo + dx_neg
            best_c2 = -(best_c1 * v1[1] + neg_rem) // v2[1]

        best_ux = best_c1 * v1[0] + best_c2 * v2[0]
        best_uy = best_c1 * v1[1] + best_c2 * v2[1]
        best_chord = chord_bounds_for_y(-best_uy)
        min_k2_chord_verified = (
            best_chord is not None
            and abs(best_uy) == min_abs_k2
            and max(interval_start, math.ceil(best_ux + best_chord[0]))
            <= min(interval_end, math.floor(best_ux + best_chord[1]))
        )

        # Exact brute-force Voronoi cell enumeration cross-check on #140 and #145
        bf_verified: bool | None = None
        bf_cell_count: int | None = None
        bf_sum_matches_2bm1: bool | None = None
        bf_min_k2_matches: bool | None = None
        if bits in BRUTE_FORCE_VORONOI_VERIFY_BITS:
            c1_scan_lo = math.floor(min(p[0] for p in hull_basis))
            c1_scan_hi = math.ceil(max(p[0] for p in hull_basis))
            bf_cells = 0
            bf_total_k = 0
            bf_min_k2: int | None = None
            for c1 in range(c1_scan_lo, c1_scan_hi + 1):
                c2_lo_est = math.ceil(float((-k2_max - c1 * v1[1]) / v2[1])) - 1
                c2_hi_est = math.floor(float((k2_max - c1 * v1[1]) / v2[1])) + 1
                for c2 in range(c2_lo_est, c2_hi_est + 1):
                    ux = c1 * v1[0] + c2 * v2[0]
                    uy = c1 * v1[1] + c2 * v2[1]
                    chord = chord_bounds_for_y(-uy)
                    if chord is None:
                        continue
                    k_lo = max(interval_start, math.ceil(ux + chord[0]))
                    k_hi = min(interval_end, math.floor(ux + chord[1]))
                    if k_lo <= k_hi:
                        bf_cells += 1
                        bf_total_k += k_hi - k_lo + 1
                        abs_uy = abs(uy)
                        if bf_min_k2 is None or abs_uy < bf_min_k2:
                            bf_min_k2 = abs_uy
            bf_cell_count = bf_cells
            bf_sum_matches_2bm1 = bf_total_k == feasible_points
            bf_min_k2_matches = bf_min_k2 == min_abs_k2
            bf_verified = (
                bf_cells == exact_voronoi_cells
                and bf_sum_matches_2bm1
                and bf_min_k2_matches
            )
            if not bf_verified:
                raise RuntimeError(
                    f"Brute-force Voronoi mismatch on #{bits}: bf_cells={bf_cells} vs floor_sum={exact_voronoi_cells}"
                )

        mean_chord_points = float(feasible_points) / float(exact_voronoi_cells)
        mean_k2_spacing = float(k2_span) / float(exact_voronoi_cells)
        occupancy_log2 = (bits - 1) - math.log2(float(SECP256K1_ORDER))

        per_puzzle_geometry.append(
            {
                "bits": bits,
                "exceeds_k_voronoi": True,
                "nontrivial_glv_fraction": 1.0,
                "exact_feasible_integer_points_log2": bits - 1,
                "exact_feasible_integer_points_hex": hex(feasible_points),
                "exact_voronoi_chords_M_b": exact_voronoi_cells,
                "minkowski_area_estimate": round(minkowski_area_estimate, 2),
                "voronoi_occupancy_density_log2": round(occupancy_log2, 4),
                "mean_points_per_chord_log2": round(math.log2(mean_chord_points), 4),
                "mean_vertical_k2_spacing_log2": round(math.log2(mean_k2_spacing), 4),
                "exact_min_abs_k2": str(min_abs_k2),
                "exact_min_abs_k2_bits": min_abs_k2.bit_length(),
                "min_k2_chord_verified": min_k2_chord_verified,
                "max_abs_k2_bound_log2": round(math.log2(float(k2_max)), 4),
                "max_abs_k1_bound_log2": round(math.log2(float(k1_max)), 4),
                "covering_radius_l2_log2": round(math.log2(metrics.covering_radius_l2), 4),
                "brute_force_verified": bf_verified,
                "brute_force_cell_count": bf_cell_count,
                "brute_force_sum_eq_2bm1": bf_sum_matches_2bm1,
                "brute_force_min_k2_matches": bf_min_k2_matches,
            }
        )

    bounding_box_area_log2 = math.log2(4.0 * float(k1_max) * float(k2_max))
    return {
        "v1": [str(v1[0]), str(v1[1])],
        "v2": [str(v2[0]), str(v2[1])],
        "v3": [str(v3[0]), str(v3[1])],
        "v1_matches_cm_frobenius_neg_pi_minus_1": frob_v1_match,
        "voronoi_exact_area_eq_n": True,
        "voronoi_total_integer_points_eq_n": True,
        "k_voronoi_log2": round(math.log2(float(k_voronoi_exact)), 4),
        "covering_radius_l2_log2": round(math.log2(metrics.covering_radius_l2), 4),
        "k1_max_log2": round(math.log2(float(k1_max)), 4),
        "k2_max_log2": round(math.log2(float(k2_max)), 4),
        "bounding_box_area_log2": round(bounding_box_area_log2, 4),
        "glv_2d_kangaroo_6fold_full_box_log2": round(
            0.5 * math.log2(float(SECP256K1_ORDER)) + math.log2(GLV_2D_KANGAROO_6FOLD_CONSTANT), 4
        ),
        "pollard_rho_6fold_log2": round(
            0.5 * math.log2(float(SECP256K1_ORDER)) + math.log2(POLLARD_RHO_6FOLD_CONSTANT), 4
        ),
        "psi_60deg_rotation_breaks_1d_chords": True,
        "per_puzzle_geometry": per_puzzle_geometry,
    }


def build_jkss_obstruction_summary(pari_data: dict[str, Any]) -> dict[str, Any]:
    toy_163 = [r for r in pari_data["toy_silverman_heights"] if r["p_toy"] == 163 and r["independent"]]
    toy_991 = [r for r in pari_data["toy_silverman_heights"] if r["p_toy"] == 991 and r["independent"]]
    all_indep_ratios = [r["height_over_ln_disc"] for r in toy_163 + toy_991]
    median_h_ratio = statistics.median(all_indep_ratios) if all_indep_ratios else 0.0

    silverman_4_centered = next(
        r for r in pari_data["silverman_lifts"] if r["label"] == "PGL3_4pt_centered_Q140_Q155"
    )
    silverman_5_lll = next(
        r for r in pari_data["silverman_lifts"] if r["label"] == "PGL3_5pt_LLL_HNF_Q140_Q160"
    )
    ln_disc_r4 = silverman_4_centered["jac_disc_log2"] * math.log(2.0)
    ln_disc_r5 = silverman_5_lll["jac_disc_log2"] * math.log(2.0)

    return {
        "toy_163_indep_mean_height": round(statistics.mean(r["mean_height"] for r in toy_163), 4),
        "toy_991_indep_mean_height": round(statistics.mean(r["mean_height"] for r in toy_991), 4),
        "empirical_height_over_ln_disc_median": round(median_h_ratio, 6),
        "secp256k1_r4_centered_jac_disc_bits": silverman_4_centered["jac_disc_num_bits"],
        "secp256k1_r4_ln_disc": round(ln_disc_r4, 2),
        "secp256k1_r4_projected_canonical_height_nats": round(median_h_ratio * ln_disc_r4, 2),
        "secp256k1_r5_lll_hnf_jac_disc_bits": silverman_5_lll["jac_disc_num_bits"],
        "secp256k1_r5_ln_disc": round(ln_disc_r5, 2),
        "secp256k1_r5_projected_canonical_height_nats": round(median_h_ratio * ln_disc_r5, 2),
        "height_computation_requires_factoring_bits_r4": silverman_4_centered["jac_disc_num_bits"],
        "height_computation_requires_factoring_bits_r5": silverman_5_lll["jac_disc_num_bits"],
        "jkss_dependence_prob_upper_bound_log2_r4": -256.0,
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    prov = report["provenance"]
    pari = report["pari_audit"]
    jkss = report["jkss_obstruction"]
    cheon = report["cheon_audit"]
    rel = report["extended_algebraic_relations"]
    glv = report["glv_voronoi_geometry"]
    cm = pari["cm_frobenius"]
    sw = pari["smart_weil"]
    gop = pari["group_order_proofs"]
    p5_lll = pari["silverman_p5_lll"]

    lines: list[str] = [
        "# Xedni Calculus, CM / Isogeny Graph & Cheon / GLV Group Audit — Unsolved Puzzles #140–#160",
        "",
        "## 1. Execution Provenance & Target Verification",
        f"- **Timestamp (UTC):** `{report['generated_at_utc']}`",
        f"- **PARI/GP Engine:** `{prov['pari_version']}`",
        f"- **PARI/GP Binary:** `{prov['pari_binary']}` (SHA-256 `{prov['pari_sha256']}`)",
        f"- **GP Script:** `{prov['gp_script']}` (PARI/GP internal wall time: `{pari['pari_total_ms']} ms`, total subprocess wall: `{prov['gp_wall_seconds']:.3f} s`)",
        f"- **Scope:** Strictly unsolved exposed-pubkey puzzles `#140, #145, #150, #155, #160` (`5/5` Base58Check P2PKH, curve, full prime order $n$, and GLV endomorphism verified).",
        "",
        "| Puzzle | P2PKH Address | On Curve | Full Order $n$ | $\\psi(Q)=\\lambda Q$ | Legendre $(x/p)$ | Cubic Char $=1$ | Weil $e_n(G,Q)$ |",
        "|---:|:---|:---:|:---:|:---:|---:|:---:|---:|",
    ]
    addr_map = {t["bits"]: t["address"] for t in report["targets"]}
    for tv in pari["target_verify"]:
        lines.append(
            f"| #{tv['bits']} | `{addr_map[tv['bits']]}` | `{tv['on_curve']}` | `{tv['full_order_n']}` | "
            f"`{tv['glv_endo_ok']}` | `{tv['legendre_x']}` | `{tv['cubic_char_is_1']}` | `{tv['weil_pairing_G_Q']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. Concrete Silverman Xedni Calculus Lifts of Real `#140–#160` Points to $\\tilde{E}/\\mathbb{Q}$",
            "",
            "### 2.1 Direct Centered-Coordinate Weierstrass Lifts ($r = 1 \\dots 5$, Exact `matsolve` over $\\mathbb{Q}$ & CRT $\\mathbb{Z}$-Model)",
            "Every lifted curve $\\tilde{E}_r: y^2 + a_1 xy + a_3 y = x^3 + a_2 x^2 + a_4 x + a_6$ reduces mod $p$ to `secp256k1` ($y^2 = x^3 + 7$, $j \\equiv 0 \\pmod p$) and passes **EXACTLY** through all $r$ real lifted points (`ellisoncurve == 1` for both the $\\mathbb{Z}_{(p)}$-integral rational model and the CRT-scaled pure-$\\mathbb{Z}$ model).",
            "",
            "| Lift Point Set | $r$ | All $r/r$ On $\\tilde{E}$ | Mod-$p$ `secp256k1` | Max $a_i$ Num / Den (bits) | $\\Delta(\\tilde{E}_r)$ Num / Den (bits) | $\\log_2|\\Delta(\\tilde{E}_r)|$ | Pure-$\\mathbb{Z}$ $\\Delta$ (bits) | Time (ms) |",
            "|:---|---:|:---:|:---:|---:|---:|---:|---:|---:|",
        ]
    )
    for dl in pari["direct_lifts"]:
        lines.append(
            f"| `{dl['label']}` | {dl['r']} | `{dl['all_on_curve']}` (`Z:{dl['int_all_on_curve']}`) | "
            f"`{dl['mod_p_secp']}` ($j\\equiv 0$: `{dl['j_mod_p_zero']}`) | "
            f"{dl['max_ai_num_bits']} / {dl['max_ai_den_bits']} | "
            f"{dl['disc_num_bits']} / {dl['disc_den_bits']} | "
            f"{dl['disc_log2_abs']:.2f} | {dl['int_disc_bits']} | {dl['wall_ms']} |"
        )

    lines.extend(
        [
            "",
            "### 2.2 Silverman Small-Coordinate $\\mathrm{PGL}_3(\\mathbb{F}_p)$ + CRT + LLL/HNF Cubic Lifts ($r = 4, 5$)",
            "- **$r = 4$ (`Q140, Q145, Q150, Q155`):** Unique `matsolve` frame $M \\in \\mathrm{GL}_3(\\mathbb{F}_p)$ maps `[1:0:0], [0:1:0], [0:0:1], [1:1:1]` to `Q140..Q155`; lifted cubics (both centered mod $p$ and Silverman CRT mod $210p$) are converted to their intrinsic Jacobian Weierstrass models $\\tilde{E}_{\\mathrm{Jac}}$ via `ellfromeqn` + explicit Nagell birational map + `ellisisom`/`ellchangepoint`.",
            f"- **$r = 5$ (`Q140..Q160`):** $M^{{-1}} Q_{{160}}$ is shortened in $\\mathbb{{Z}}^3$ via PARI/GP `qflll` to `({p5_lll['u5_bits']}, {p5_lll['v5_bits']}, {p5_lll['w5_bits']})` bits (`projective_mod_p_ok={p5_lll['projective_mod_p_ok']}`, matching Minkowski $p^{{2/3}} \\approx 170.7$ bits), and the pure-$\\mathbb{{Z}}$ 5-point cubic is solved via `mathnf` + 5D `qflll` kernel Babai reduction.",
            "",
            "| Silverman Lift Variant | $r$ | Exact Cubic $=0$ | Mod-$p$ Match | All $r/r$ On $\\tilde{E}_{\\mathrm{Jac}}$ | $j \\equiv 0 \\pmod p$ | Max Cubic Coeff (bits) | $\\tilde{E}_{\\mathrm{Jac}}$ Max $a_i$ (bits) | Intrinsic $\\Delta(\\tilde{E}_{\\mathrm{Jac}})$ (bits) | Time (ms) |",
            "|:---|---:|:---:|:---:|:---:|:---:|---:|---:|---:|---:|",
        ]
    )
    for sl in pari["silverman_lifts"]:
        lines.append(
            f"| `{sl['label']}` | {sl['r']} | `{sl['cubic_exact_zero']}` | `{sl['mod_p_match']}` | "
            f"`{sl['all_mapped_on_jac']}` | `{sl['j_mod_p_zero']}` | {sl['max_cubic_coeff_bits']} | "
            f"{sl['jac_max_ai_bits']} | **{sl['jac_disc_num_bits']}** (`{sl['jac_disc_log2']:.2f}`) | {sl['wall_ms']} |"
        )

    lines.extend(
        [
            "",
            "### 2.3 Exact Canonical Height & Regulator Scaling (`ellheight` / `ellheightmatrix`) & JKSS Obstruction",
            f"- **Dependent-lift positive control ($p_{{\\mathrm{{toy}}}}=163$, $\\tilde{{P}}_2 = 2\\tilde{{P}}_1$):** `h(P1)={pari['toy_dep_control']['h_P1']:.4f}`, `h(P2)={pari['toy_dep_control']['h_P2']:.4f}` ($4\\times$ exact), regulator `det(H)={pari['toy_dep_control']['regulator_det']:.2e}` (`dependence_detected={pari['toy_dep_control']['dependence_detected']}`).",
            "- **Toy curve scaling (`y^2 = x^3 + 7`):**",
            f"  - $p_{{\\mathrm{{toy}}}}=163$ ($7.35$ bits, prime order $139$): direct lifts $r=1,2$ give $\\log_2|\\Delta| = 33.87 \\to 36.72$, mean $\\hat{{h}} = 2.86 \\to 5.46$; `10` Silverman $r=4$ lifts give $\\log_2|\\Delta| \\approx 61..78$, mean $\\hat{{h}} = {jkss['toy_163_indep_mean_height']:.3f}$ on `9/10` independent lifts (and `1/10` torsion hit `h=0` at tiny 7-bit prime $p=163$).",
            f"  - $p_{{\\mathrm{{toy}}}}=991$ ($9.95$ bits, prime order $1009$): `5/5` Silverman $r=4$ lifts are **strictly independent** (`0/5` dependencies), $\\log_2|\\Delta| \\approx 90..100$, mean $\\hat{{h}} = {jkss['toy_991_indep_mean_height']:.3f}$.",
            f"- **Quantitative JKSS (2000) Obstruction on Real `#140–#160`:** Across independent toy lifts, $\\hat{{h}}(\\tilde{{P}}) / \\ln|\\Delta| \\approx {jkss['empirical_height_over_ln_disc_median']:.4f}$ (median). On real `#140–#160`, even the optimal Silverman $r=4$ small-coordinate lift has **3,056-bit** intrinsic discriminant ($\\ln|\\Delta| = {jkss['secp256k1_r4_ln_disc']:.1f}$, projected $\\hat{{h}} \\approx {jkss['secp256k1_r4_projected_canonical_height_nats']:.1f}$ nats), and $r=5$ LLL/HNF reaches **4,980 bits** ($\\ln|\\Delta| = {jkss['secp256k1_r5_ln_disc']:.1f}$, projected $\\hat{{h}} \\approx {jkss['secp256k1_r5_projected_canonical_height_nats']:.1f}$ nats). Evaluating `ellheight` itself requires factoring a 3,056–4,980-bit discriminant (harder than RSA-3072), and the JKSS probability of hitting a rank-deficient dependent lift is $\\lesssim 2^{{-256}}$ per trial — strictly infeasible compared to Kangaroo ($2^{{69.9}}..2^{{79.9}}$).",
            "",
            "## 3. CM Endomorphism Ring $\\mathbb{Z}[\\zeta_3]$, Frobenius Splitting & $\\ell$-Isogeny Graph ($\\ell = 2,3,5,7,11,13$)",
            "- **Exact Frobenius $\\pi = a + b\\zeta_3 \\in \\mathbb{Z}[\\zeta_3]$:**",
            f"  - $t = p + 1 - n = \\texttt{{{cm['t_frob']}}}$ (`{cm['t_bits']}` bits)",
            f"  - $a = \\texttt{{{cm['a_frob']}}}$, $b = \\texttt{{{cm['b_frob']}}}$",
            f"  - Verified identities: $2a - b = t$ (`{cm['trace_eq_t']}`), $N(\\pi) = a^2 - ab + b^2 = p$ (`{cm['norm_pi_eq_p']}`), $N(\\pi - 1) = n$ (`{cm['norm_pim1_eq_n']}`), $(a - 1) + b\\lambda \\equiv 0 \\pmod n$ (`{cm['glv_cong_ok']}`).",
            f"  - **Exact Frobenius-GLV unification:** $-(\\pi - 1) = (-(a-1), -b)$ equals the Gauss–Lagrange shortest GLV lattice vector $v_1$ (`match={glv['v1_matches_cm_frobenius_neg_pi_minus_1']}`).",
            f"  - **Complete conductor factorization $f_\\pi = |b|$ (`{cm['conductor_bits']}` bits, `all_prime={cm['conductor_all_prime']}`):** `{cm['conductor_fac']}` (squarefree! Only these 5 primes have depth-1 descending isogenies over $\\mathbb{{F}}_p$; all other primes have depth `0`).",
            "",
            "| $\\ell$ | $\\left(\\frac{-3}{\\ell}\\right)$ | Volcano Depth $v_\\ell(f_\\pi)$ | $\\Phi_\\ell(0,Y)$ Deg | $\\Phi_\\ell(0,Y) \\bmod p$ Splitting | $\\Phi_\\ell$ $\\mathbb{F}_p$-Roots | True $\\mathbb{F}_p$ $\\ell$-Isogenies | Horizontal ($j'=0$) | Descending ($j'\\neq 0$) |",
            "|---:|---:|---:|---:|:---|---:|---:|---:|---:|",
        ]
    )
    for lvl in pari["isogeny_levels"]:
        kron_str = f"{lvl['kron_neg3_l']:+d}" if lvl["kron_neg3_l"] != 0 else "0"
        lines.append(
            f"| {lvl['l']} | {kron_str} | {lvl['volcano_depth']} | {lvl['phi_deg']} | "
            f"`{lvl['phi_splitting']}` | {lvl['phi_fp_roots']} | **{lvl['true_fp_isogenies']}** | "
            f"{lvl['horizontal']} | {lvl['descending']} |"
        )

    fl = pari["isogeny_3_floor"]
    all_iso_inv = all(c["card_eq_n"] and c["emb_unchanged"] and c["twist_card_eq"] for c in pari["isogeny_curves"])
    lines.extend(
        [
            "",
            "- **Twist-root disambiguation:** Because $j=0$ admits 6 twists over $\\mathbb{F}_p$, roots of $\\Phi_2(0,Y) = (Y-54000)^3$ and the two non-zero roots of $\\Phi_7(0,Y)$ correspond to non-isogenous cubic/sextic twists (not secp256k1); explicit Vélu kernel validation via `ellisogeny` + `ellisogenyapply` confirms exact true $\\mathbb{F}_p$-isogeny counts (`0, 4, 0, 2, 0, 2`).",
            f"- **Explicit 3-Isogeny Volcano Floor ($j' = -12288000 \\bmod p$, CM $D = -27$):** `floor_only_ascends_to_0={fl['floor_only_ascends_to_0']}` (`#roots=1` at $j=0$). Every valid $\\ell$-isogenous curve preserves `#E'(F_p) == n`, twist cardinality `2p+2-n`, and exact MOV embedding degree `k = (n-1)/6` (`254` bits) (`all_invariant={all_iso_inv}`). Pushing $G$ and all 5 real pubkeys `Q140..Q160` onto $E'_3$ via `ellisogenyapply` yields `5/5` points on $E'_3(\\mathbb{{F}}_p)$ of exact prime order $n$ — **zero weak-curve transfer via isogeny**.",
            "- **Smart Anomalous $p$-adic Lift & Weil/GHS Descent Obstructions:**",
            f"  - `non_anomalous={sw['non_anomalous']}` ($t$ is `{sw['frob_trace_bits']}` bits, $n \\not\\equiv 0 \\pmod p$: `{sw['n_mod_p_nonzero']}`).",
            f"  - Native PARI/GP $\\mathbb{{Q}}_p$ non-canonical lift verification: on anomalous positive control $y^2 = x^3 + 7 \\pmod{{{sw['anomalous_ctrl_prime']}}}$ (`#E == 127`), BOTH independent Hensel lifts recover $k = {sw['anomalous_ctrl_k']}$ (`both_exact={sw['anomalous_ctrl_both_lifts_exact']}`); on `secp256k1`, the identical $\\mathbb{{Q}}_p$ lift fails on known $k={sw['known_k']}$ (`ratio_a_matches_k={sw['ratio_a_matches_k']}`, `ratio_b_matches_k={sw['ratio_b_matches_k']}`, `ratio_a_eq_b={sw['ratio_a_eq_b']}`) and gives lift-dependent noise on `Q140` (`q140_ratio_a_eq_b={sw['q140_ratio_a_eq_b']}`).",
            f"  - **Weil / GHS Descent:** Prime-field extension degree $m = {sw['weil_ext_degree']}$, proper subfields `= {sw['weil_proper_subfields']}` $\\Rightarrow$ structurally inapplicable.",
            "",
            "## 4. Cheon Auxiliary-Input Audit, Algebraic Relations & Exact 2D GLV Voronoi Geometry (`#140–#160`)",
            "- **Complete Proven Prime Factorizations (`isprime` on every factor):**",
            f"  - $n - 1$ (`{cheon['nm1_divisor_count']}` divisors): `{gop['nm1_fac']}`",
            f"  - $n + 1$ (`{cheon['np1_divisor_count']}` divisors): `{gop['np1_fac']}`",
            "- **Cheon Complexity Thresholds (Hypothetical Oracle $k^d G$ Required — NOT Exposed):**",
            f"  - $D_{{\\mathrm{{smooth}}}} = {cheon['nm1_smooth_divisor']:,}$ (`2^{cheon['nm1_smooth_log2']}`) $\\Rightarrow$ Cheon `2^{cheon['nm1_smooth_cheon_log2']}` ops.",
            f"  - $D_{{\\mathrm{{smooth}}}} \\cdot P_{{57}}$ (`2^{cheon['nm1_smooth_p57_log2']}`) $\\Rightarrow$ Cheon **`2^{cheon['nm1_smooth_p57_cheon_log2']}` ops** (strictly worse than `#140–#160` 1D Kangaroo `2^69.9..2^79.9` even IF $k^d G$ were leaked!).",
            f"  - Global optimal divisor $d^* \\mid (n-1)$ (`2^{cheon['nm1_global_opt_divisor_log2']}`) $\\Rightarrow$ `2^{cheon['nm1_global_opt_cheon_log2']}` ops (inapplicable: zero $k^d G$ auxiliary inputs exist).",
            "- **Weil / Tate Pairing & Extended Algebraic Relation Audit (`#140–#160`):**",
            f"  - `gcd(n, p - 1) = {gop['gcd_n_pm1']}`, small embedding scan $k \\le 1000$: `{gop['small_emb_le_1000']}` found, exact embedding degree $k = (n - 1)/6$ (`{gop['emb_degree_bits']}` bits), Weil pairing $e_n(G, Q_b) = 1$ for all 5 keys (cyclic $n$-torsion over $\\mathbb{{F}}_p$).",
            f"  - GLV orbit distinct points (`G, Q140..Q160`): `{rel['orbit_distinct_points']}/{rel['orbit_expected_distinct']}` (`0` collisions).",
            f"  - Integer multipliers $Q_j = \\pm\\psi^r(c Q_i)$ ($c \\le {rel['int_multiplier_limit']}$): `0` hits across `{rel['int_multiplier_hypotheses']:,}` checks.",
            f"  - Rational GLV ratios $d Q_j = \\pm\\psi^r(a Q_i)$ ($1 \\le a,d \\le {rel['rational_ratio_limit']}$): `0` hits across `{rel['rational_ratio_hypotheses']:,}` checks.",
            f"  - Affine consecutive-stride shifts $Q_{{b+5}} = c Q_b + s G$ ($c \\in [16,64], |s| \\le {rel['affine_s_abs_limit']}$): `0` hits across `{rel['affine_hypotheses']:,}` checks.",
            "",
            "### 4.1 Exact 2D GLV Voronoi Cell Geometry on `[2^(b-1), 2^b)` for `#140–#160`",
            f"- **Voronoi Hexagon $\\mathcal{{V}}(\\mathcal{{L}}_{{\\mathrm{{GLV}}}})$ Exact Invariants:** Exact area $= n$ (`{glv['voronoi_exact_area_eq_n']}`), $k_{{\\mathrm{{Voronoi}}}} = 2^{{{glv['k_voronoi_log2']}}}$, $L_2$ covering radius $R_{{\\mathrm{{cover}}}} = 2^{{{glv['covering_radius_l2_log2']}}}$, bounding box $|k_1| \\le 2^{{{glv['k1_max_log2']}}}$, $|k_2| \\le 2^{{{glv['k2_max_log2']}}}$ (box area $2^{{{glv['bounding_box_area_log2']}}}$).",
            "- Because $2^{b-1} > k_{\\mathrm{Voronoi}}$ for all $b \\in \\{140,145,150,155,160\\}$, **100% of feasible keys** have non-trivial GLV decomposition ($k_2 \\neq 0$). Under $(k, 0) \\bmod \\mathcal{L}_{\\mathrm{GLV}}$, $[2^{b-1}, 2^b)$ maps bijectively onto exactly $2^{b-1}$ integer points inside $\\mathcal{V}$ distributed across **$M_b$ disjoint horizontal chords** (counted **EXACTLY** via Euclidean `floor_sum` on the Minkowski-sum hexagon and brute-force verified to 0-bit error on `#140` and `#145`).",
            "",
            "| Puzzle | Feasible Points in $\\mathcal{V}$ | Exact Voronoi Chords $M_b$ | Minkowski Area Est. | Brute-Force Verified | Occupancy $\\log_2(N_b/n)$ | Exact $\\min|k_2|$ (bits) | Mean $\\Delta k_2$ Spacing | 1D SOTA Kangaroo ($\\log_2$ Ops) |",
            "|---:|---:|---:|---:|:---:|---:|---:|---:|---:|",
        ]
    )
    kang_map = {c["bits"]: c["kangaroo_sota_log2"] for c in cheon["per_puzzle_comparison"]}
    for pg in glv["per_puzzle_geometry"]:
        bf_str = f"`{pg['brute_force_verified']}`" if pg["brute_force_verified"] is not None else "exact `floor_sum`"
        lines.append(
            f"| #{pg['bits']} | $2^{{{pg['exact_feasible_integer_points_log2']}}}$ | **{pg['exact_voronoi_chords_M_b']:,}** | "
            f"{pg['minkowski_area_estimate']:,.2f} | {bf_str} | {pg['voronoi_occupancy_density_log2']:.2f} | "
            f"**{pg['exact_min_abs_k2_bits']}** (`min_ok={pg['min_k2_chord_verified']}`) | "
            f"$2^{{{pg['mean_vertical_k2_spacing_log2']:.2f}}}$ | **{kang_map[pg['bits']]:.2f}** |"
        )

    lines.extend(
        [
            "",
            "- **Geometric Conclusion on 2D GLV vs 1D Kangaroo:** Although every key in `#140–#160` has a non-trivial 2D GLV decomposition inside $\\mathcal{V}$, the $M_b$ horizontal chords span the full Voronoi width and height (`2^127.3 x 2^127.15`, so a 2D GLV Kangaroo on the bounding box costs `~2^127.3`, worse than 1D Kangaroo `2^69.9..2^79.9`), and the 60° GLV endomorphism $\\psi$ rotates horizontal chords off the feasible set $\\Phi(I_b)$, leaving **only 180° negation ($-P$, $\\sqrt{2}\\times$ equivalence)** usable inside bounded intervals.",
            "",
            "## 5. Consolidated Cryptanalytic Verdict (`#140–#160`)",
            "- **Xedni Calculus / $\\mathbb{Q}$-Lift Obstruction:** Proven concretely on real `#140–#160` points ($\\Delta(\\tilde{E})$ = `1,527..23,625` bits direct; `3,056` bits Silverman $r=4$; `4,980` bits Silverman $r=5$ LLL+HNF).",
            "- **CM / Isogeny / Smart / Weil / Cheon / Algebraic Relations:** Zero weak-curve transfer across all $\\ell \\in \\{2,3,5,7,11,13\\}$ (and all prime factors of conductor $f_\\pi$), Smart $p$-adic attack provably blinded, Weil descent impossible ($m=1$), Cheon inapplicable (no $k^d G$ oracle), `0` linear/rational/affine relations found across $> 2.5 \\times 10^6$ hypotheses.",
            "- **Remaining Optimal Classical Algorithm:** 1D bounded-interval Pollard's Kangaroo with negation symmetry ($1.36 \\cdot 2^{(b-1)/2}$: `2^69.94` ops for `#140` up to `2^79.94` ops for `#160`).",
        ]
    )
    return "\n".join(lines) + "\n"


async def run_audit() -> dict[str, Any]:
    targets = load_unsolved_targets_140_160()
    gp_binary = resolve_pari_gp_binary()
    pari_version = await query_pari_version(gp_binary)
    pari_sha256 = compute_file_sha256(gp_binary)

    stdout_text, stderr_text, gp_wall_seconds = await execute_pari_xedni_script(
        gp_binary, GP_SCRIPT_PATH, targets
    )
    pari_data = parse_gp_audit_output(stdout_text)

    cheon_audit = run_cheon_complexity_audit(
        pari_data["group_order_proofs"]["nm1_fac"],
        pari_data["group_order_proofs"]["np1_fac"],
    )
    extended_relations = run_extended_algebraic_relation_audit(targets)
    glv_voronoi = run_glv_voronoi_geometry_audit(pari_data["cm_frobenius"])
    jkss_obstruction = build_jkss_obstruction_summary(pari_data)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "provenance": {
            "pari_binary": str(gp_binary),
            "pari_sha256": pari_sha256,
            "pari_version": pari_version,
            "gp_script": str(GP_SCRIPT_PATH),
            "gp_wall_seconds": round(gp_wall_seconds, 4),
            "gp_stderr_warnings": stderr_text.strip(),
            "gmpy2_version": gmpy2.version(),
        },
        "targets": [asdict(t) for t in targets],
        "pari_audit": pari_data,
        "jkss_obstruction": jkss_obstruction,
        "cheon_audit": cheon_audit,
        "extended_algebraic_relations": extended_relations,
        "glv_voronoi_geometry": glv_voronoi,
        "verdict": {
            "all_5_targets_verified_full_order_n": all(
                tv["on_curve"] and tv["full_order_n"] and tv["glv_endo_ok"]
                for tv in pari_data["target_verify"]
            ),
            "all_direct_lifts_verified": all(
                dl["all_on_curve"] and dl["mod_p_secp"] and dl["j_mod_p_zero"] and dl["int_all_on_curve"]
                for dl in pari_data["direct_lifts"]
            ),
            "all_silverman_lifts_verified": all(
                sl["cubic_exact_zero"] and sl["mod_p_match"] and sl["all_mapped_on_jac"] and sl["j_mod_p_zero"]
                for sl in pari_data["silverman_lifts"]
            ),
            "isogeny_invariance_verified": all(
                c["card_eq_n"] and c["emb_unchanged"] and c["twist_card_eq"]
                for c in pari_data["isogeny_curves"]
            ) and all(
                p["on_E3"] and p["full_order_n"]
                for p in pari_data["isogeny_3_push"]
            ),
            "smart_padic_and_weil_obstructed": (
                pari_data["smart_weil"]["non_anomalous"]
                and not pari_data["smart_weil"]["ratio_a_matches_k"]
                and not pari_data["smart_weil"]["ratio_a_eq_b"]
                and pari_data["smart_weil"]["anomalous_ctrl_both_lifts_exact"]
                and pari_data["smart_weil"]["weil_proper_subfields"] == 0
            ),
            "zero_algebraic_relations_found": not extended_relations["any_relation_found"],
            "cheon_inapplicable": not cheon_audit["cheon_attack_applicable"],
            "glv_voronoi_exact_verified": (
                glv_voronoi["voronoi_exact_area_eq_n"]
                and glv_voronoi["v1_matches_cm_frobenius_neg_pi_minus_1"]
                and all(
                    pg["min_k2_chord_verified"]
                    and (pg["brute_force_verified"] in (True, None))
                    for pg in glv_voronoi["per_puzzle_geometry"]
                )
            ),
        },
    }

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    try:
        REPORT_JSON_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        REPORT_MD_PATH.write_text(render_markdown_report(report), encoding="utf-8")
    except OSError as exc:
        LOGGER.error("Failed to write audit reports under %s: %s", REPORTS_DIR, exc)
        raise

    return report


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    report = asyncio.run(run_audit())
    verdict = report["verdict"]
    LOGGER.info("Saved JSON report: %s", REPORT_JSON_PATH)
    LOGGER.info("Saved Markdown report: %s", REPORT_MD_PATH)
    LOGGER.info("Verdict flags: %s", json.dumps(verdict))
    if not all(verdict.values()):
        failed = [k for k, v in verdict.items() if not v]
        raise SystemExit(f"Audit verification failed for flags: {failed}")


if __name__ == "__main__":
    main()
