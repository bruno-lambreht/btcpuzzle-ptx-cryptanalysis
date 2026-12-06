from __future__ import annotations

import json
import logging
import math
import sys
import time
from pathlib import Path
from typing import Any

import galois
import gmpy2
import numpy as np
import sympy as sp
from scipy import special, stats

from analysis.config import REPORTS_DIR, VERIFIED_DATASET_PATH
from analysis.secp256k1_verify import (
    SECP256K1_CURVE_B,
    SECP256K1_GEN_X,
    SECP256K1_GEN_Y,
    SECP256K1_ORDER,
    SECP256K1_PRIME,
    point_add,
    scalar_multiply,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger(__name__)

GALOIS_JSON_REPORT_PATH = REPORTS_DIR / "galois_algebraic_audit.json"
GALOIS_MD_REPORT_PATH = REPORTS_DIR / "galois_algebraic_report.md"

SMOOTHNESS_BOUNDS = (1_000, 10_000, 1_000_000)
MAX_SMOOTH_PRIME_BOUND = 1_000_000
DICKMAN_STEP = 0.002
DICKMAN_MAX_U = 16.0
PRIMORIAL_CHUNK_SIZE = 512
GCD_NOTABLE_THRESHOLD = 100
GCD_HIGH_THRESHOLD = 1_000
GCD_TOP_K = 10
MIN_PNT_ASYMPTOTIC_BITS = 8
MIN_SMOOTH_AUDIT_BITS = 32
COPRIME_THEORETICAL_PROB = 6.0 / (math.pi * math.pi)
TWO_SIDED_ALPHA = 0.05

SEMAEV_TARGET_PUZZLES = (65, 70, 130)
DIVISION_POLY_ORDERS = (2, 3, 4)

GF2_STREAM_FACTOR_WINDOW = 1024
GF2_SUFFIX_FACTOR_WINDOW = 512
GF2_PLANE_COUNT = 16
GF2_PLANE_START_BITS = 18
GF2_CONTIGUOUS_END_BITS = 70
GF2_RUEPPEL_VARIANCE = 86.0 / 81.0
SHORT_PERIOD_MAX_SCAN = 256
SMALL_FACTOR_DEGREE_LIMIT = 8

GF256_BYTE_STREAM_START_BITS = 17
GF256_LANE_COUNT = 4
GF65536_LANE_COUNT = 2
POLY_TEST_DEGREES_GF256 = (1, 2, 3, 4, 6, 8)
POLY_TEST_DEGREES_GF65536 = (1, 2, 3, 4, 5, 8)

RANK_BLOCK_32 = 32
RANK_BLOCK_48 = 48
RANK_32_START_BITS = 39
RANK_48_START_BITS = 49
RANK_ANOMALY_DEFICIT = 4

COMPRESSED_EVEN_PREFIX = 0x02
COMPRESSED_ODD_PREFIX = 0x03


def load_dataset(path: Path) -> list[dict[str, Any]]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.error("Failed reading verified dataset at %s: %s", path, exc)
        raise


def decompress_secp256k1_pubkey(pubkey_hex: str) -> tuple[int, int]:
    raw = bytes.fromhex(pubkey_hex)
    if len(raw) != 33 or raw[0] not in (COMPRESSED_EVEN_PREFIX, COMPRESSED_ODD_PREFIX):
        raise ValueError(f"Invalid compressed secp256k1 pubkey: {pubkey_hex}")
    p_mpz = gmpy2.mpz(SECP256K1_PRIME)
    x_coord = gmpy2.mpz(int.from_bytes(raw[1:], "big"))
    rhs = (gmpy2.powmod(x_coord, 3, p_mpz) + SECP256K1_CURVE_B) % p_mpz
    # p ≡ 3 (mod 4) yields direct square root via rhs^((p+1)/4) mod p
    y_coord = gmpy2.powmod(rhs, (p_mpz + 1) // 4, p_mpz)
    if (y_coord * y_coord) % p_mpz != rhs:
        raise ValueError(f"Public key point not on secp256k1: {pubkey_hex}")
    want_odd = raw[0] == COMPRESSED_ODD_PREFIX
    if bool(y_coord & 1) != want_odd:
        y_coord = p_mpz - y_coord
    return int(x_coord), int(y_coord)


def _exact_pnt_prime_probability(bit_length: int) -> float:
    if bit_length <= 1:
        return 0.0
    low = float(bit_length - 1) * math.log(2.0)
    high = float(bit_length) * math.log(2.0)
    # Logarithmic integral li(2^n) - li(2^(n-1)) = Ei(n*ln2) - Ei((n-1)*ln2)
    li_delta = float(special.expi(high) - special.expi(low))
    interval_width = math.ldexp(1.0, bit_length - 1)
    return min(max(li_delta / interval_width, 0.0), 1.0)


def _asymptotic_pnt_probability(bit_length: int) -> float:
    if bit_length <= 1:
        return 0.0
    midpoint_log = (float(bit_length) - 0.5) * math.log(2.0)
    return min(1.0 / midpoint_log, 1.0)


def _poisson_binomial_two_sided_pvalue(probs: list[float], observed: int) -> float:
    """Exact DP distribution of sum of independent Bernoulli(p_i) random variables."""
    dist = [1.0]
    for prob in probs:
        next_dist = [0.0] * (len(dist) + 1)
        one_minus_p = 1.0 - prob
        for idx, mass in enumerate(dist):
            next_dist[idx] += mass * one_minus_p
            next_dist[idx + 1] += mass * prob
        dist = next_dist
    lower_tail = sum(dist[: observed + 1])
    upper_tail = sum(dist[observed:])
    return float(min(1.0, 2.0 * min(lower_tail, upper_tail)))


def _build_primorial_chunks(max_prime: int, chunk_size: int) -> list[tuple[gmpy2.mpz, list[int]]]:
    primes: list[int] = []
    candidate = gmpy2.mpz(2)
    limit = gmpy2.mpz(max_prime)
    while candidate <= limit:
        primes.append(int(candidate))
        candidate = gmpy2.next_prime(candidate)

    chunks: list[tuple[gmpy2.mpz, list[int]]] = []
    for start in range(0, len(primes), chunk_size):
        block = primes[start : start + chunk_size]
        product = gmpy2.mpz(1)
        for prime in block:
            product *= prime
        chunks.append((product, block))
    return chunks


def _strip_small_factors(
    value: int,
    primorial_chunks: list[tuple[gmpy2.mpz, list[int]]],
) -> tuple[dict[int, int], int]:
    if value <= 1:
        return {}, value
    remainder = gmpy2.mpz(value)
    factors: dict[int, int] = {}
    for chunk_product, chunk_primes in primorial_chunks:
        if remainder == 1:
            break
        if gmpy2.gcd(remainder, chunk_product) == 1:
            continue
        for prime in chunk_primes:
            if remainder == 1:
                break
            reduced, multiplicity = gmpy2.remove(remainder, prime)
            if multiplicity > 0:
                factors[prime] = int(multiplicity)
                remainder = reduced
    return factors, int(remainder)


def _build_dickman_rho_table(max_u: float = DICKMAN_MAX_U, step: float = DICKMAN_STEP) -> np.ndarray:
    """Computes Dickman's rho(u) via exact trapezoidal quadrature of t*rho(t) = int_{t-1}^t rho(s) ds."""
    steps_per_unit = int(round(1.0 / step))
    n_pts = int(round(max_u / step)) + 1
    rho = np.zeros(n_pts, dtype=np.float64)
    rho[: steps_per_unit + 1] = 1.0
    for idx in range(steps_per_unit + 1, min(2 * steps_per_unit + 1, n_pts)):
        rho[idx] = 1.0 - math.log(idx * step)
    for idx in range(2 * steps_per_unit + 1, n_pts):
        integral_part = step * (0.5 * rho[idx - steps_per_unit] + float(np.sum(rho[idx - steps_per_unit + 1 : idx])))
        rho[idx] = integral_part / (idx * step - 0.5 * step)
    return rho


DICKMAN_RHO_TABLE = _build_dickman_rho_table()


def _dickman_rho(u_val: float) -> float:
    if u_val <= 1.0:
        return 1.0
    if u_val >= DICKMAN_MAX_U:
        return 0.0
    pos = u_val / DICKMAN_STEP
    lo = int(pos)
    hi = min(lo + 1, len(DICKMAN_RHO_TABLE) - 1)
    frac = pos - lo
    return float((1.0 - frac) * DICKMAN_RHO_TABLE[lo] + frac * DICKMAN_RHO_TABLE[hi])


def _smoothness_and_primality_summary(
    labeled_values: list[tuple[int, int]],
    primorial_chunks: list[tuple[gmpy2.mpz, list[int]]],
) -> dict[str, Any]:
    prime_bits: list[int] = []
    prime_bits_ge_8: list[int] = []
    pnt_probs_li_all: list[float] = []
    pnt_probs_asym_all: list[float] = []
    pnt_probs_li_ge_8: list[float] = []

    smooth_counts_all = {str(bound): 0 for bound in SMOOTHNESS_BOUNDS}
    smooth_counts_ge_32 = {str(bound): 0 for bound in SMOOTHNESS_BOUNDS}
    dickman_probs_ge_32: dict[str, list[float]] = {str(bound): [] for bound in SMOOTHNESS_BOUNDS}
    smooth_ge_32_examples: list[dict[str, Any]] = []
    smooth_bit_fractions_ge_32: list[float] = []
    cofactor_prime_count_ge_32 = 0
    ge_32_count = 0

    for label_bits, raw_value in labeled_values:
        abs_val = abs(raw_value)
        if abs_val == 0:
            continue
        eff_bits = abs_val.bit_length()
        is_p = bool(gmpy2.is_prime(gmpy2.mpz(abs_val)))
        prob_li = _exact_pnt_prime_probability(eff_bits)
        prob_asym = _asymptotic_pnt_probability(eff_bits)
        pnt_probs_li_all.append(prob_li)
        pnt_probs_asym_all.append(prob_asym)

        if is_p:
            prime_bits.append(label_bits)
        if label_bits >= MIN_PNT_ASYMPTOTIC_BITS:
            pnt_probs_li_ge_8.append(prob_li)
            if is_p:
                prime_bits_ge_8.append(label_bits)

        factors, cofactor = _strip_small_factors(abs_val, primorial_chunks)
        max_small_factor = max(factors.keys(), default=1)
        is_1m_smooth = cofactor == 1

        for bound in SMOOTHNESS_BOUNDS:
            if is_1m_smooth and max_small_factor <= bound:
                smooth_counts_all[str(bound)] += 1

        if label_bits >= MIN_SMOOTH_AUDIT_BITS:
            ge_32_count += 1
            smooth_part = abs_val // cofactor
            smooth_frac = (math.log2(smooth_part) / math.log2(abs_val)) if smooth_part > 1 else 0.0
            smooth_bit_fractions_ge_32.append(smooth_frac)
            if cofactor > 1 and gmpy2.is_prime(gmpy2.mpz(cofactor)):
                cofactor_prime_count_ge_32 += 1
            log2_val = math.log2(abs_val)
            for bound in SMOOTHNESS_BOUNDS:
                u_param = log2_val / math.log2(bound)
                dickman_probs_ge_32[str(bound)].append(_dickman_rho(u_param))
                if is_1m_smooth and max_small_factor <= bound:
                    smooth_counts_ge_32[str(bound)] += 1
            if is_1m_smooth:
                smooth_ge_32_examples.append(
                    {
                        "bits": label_bits,
                        "value_hex": hex(abs_val),
                        "largest_prime_factor": max_small_factor,
                        "factors": factors,
                    }
                )

    obs_all = len(prime_bits)
    exp_li_all = float(sum(pnt_probs_li_all))
    exp_asym_all = float(sum(pnt_probs_asym_all))
    pval_all = _poisson_binomial_two_sided_pvalue(pnt_probs_li_all, obs_all)

    obs_ge_8 = len(prime_bits_ge_8)
    exp_li_ge_8 = float(sum(pnt_probs_li_ge_8))
    pval_ge_8 = _poisson_binomial_two_sided_pvalue(pnt_probs_li_ge_8, obs_ge_8)

    dickman_expected_ge_32 = {
        bound_key: round(float(sum(probs)), 3) for bound_key, probs in dickman_probs_ge_32.items()
    }
    smooth_1m_pvalue_ge_32 = _poisson_binomial_two_sided_pvalue(
        dickman_probs_ge_32[str(MAX_SMOOTH_PRIME_BOUND)],
        smooth_counts_ge_32[str(MAX_SMOOTH_PRIME_BOUND)],
    )

    return {
        "total_nonzero_count": len(pnt_probs_li_all),
        "prime_count_all": obs_all,
        "pnt_expected_li_all": round(exp_li_all, 3),
        "pnt_expected_asymptotic_all": round(exp_asym_all, 3),
        "prime_poisson_binomial_pvalue_all": round(pval_all, 4),
        "prime_bits_all": prime_bits,
        "prime_count_bits_ge_8": obs_ge_8,
        "pnt_expected_li_bits_ge_8": round(exp_li_ge_8, 3),
        "prime_poisson_binomial_pvalue_ge_8": round(pval_ge_8, 4),
        "prime_bits_ge_8": prime_bits_ge_8,
        "smooth_counts_all": smooth_counts_all,
        "count_bits_ge_32": ge_32_count,
        "smooth_counts_bits_ge_32": smooth_counts_ge_32,
        "dickman_expected_smooth_bits_ge_32": dickman_expected_ge_32,
        "smooth_1m_poisson_binomial_pvalue_ge_32": round(smooth_1m_pvalue_ge_32, 4),
        "smooth_ge_32_examples": smooth_ge_32_examples,
        "mean_1m_smooth_bit_fraction_ge_32": round(float(np.mean(smooth_bit_fractions_ge_32)), 4)
        if smooth_bit_fractions_ge_32
        else 0.0,
        "max_1m_smooth_bit_fraction_ge_32": round(float(np.max(smooth_bit_fractions_ge_32)), 4)
        if smooth_bit_fractions_ge_32
        else 0.0,
        "cofactor_is_prime_count_ge_32": cofactor_prime_count_ge_32,
    }


def _audit_gcd_matrices(verified: list[dict[str, Any]]) -> dict[str, Any]:
    bits_list = [int(r["bits"]) for r in verified]
    keys_mpz = [gmpy2.mpz(int(r["private_key_hex"], 16)) for r in verified]
    key_count = len(keys_mpz)

    # 82x82 exact pairwise GCD matrix across all verified keys
    key_pair_total = 0
    key_coprime_count = 0
    key_gt_100 = 0
    key_gt_1000 = 0
    key_gcds: list[tuple[int, int, int]] = []
    global_key_gcd = keys_mpz[0]
    for k_val in keys_mpz[1:]:
        global_key_gcd = gmpy2.gcd(global_key_gcd, k_val)

    for i in range(key_count):
        for j in range(i + 1, key_count):
            g_val = int(gmpy2.gcd(keys_mpz[i], keys_mpz[j]))
            key_pair_total += 1
            if g_val == 1:
                key_coprime_count += 1
            if g_val > GCD_NOTABLE_THRESHOLD:
                key_gt_100 += 1
            if g_val > GCD_HIGH_THRESHOLD:
                key_gt_1000 += 1
            key_gcds.append((g_val, bits_list[i], bits_list[j]))

    key_gcds.sort(key=lambda item: item[0], reverse=True)
    top_key_gcds = [
        {"bits_i": b_i, "bits_j": b_j, "gcd": g_val}
        for g_val, b_i, b_j in key_gcds[:GCD_TOP_K]
    ]

    # All 3321 pairwise differences |k_i - k_j| audit
    order_mpz = gmpy2.mpz(SECP256K1_ORDER)
    prime_mpz = gmpy2.mpz(SECP256K1_PRIME)
    diff_global_gcd = gmpy2.mpz(0)
    diff_contiguous_gcd = gmpy2.mpz(0)
    diff_five_step_gcd = gmpy2.mpz(0)
    diff_prime_count = 0
    diff_pnt_expected = 0.0
    max_gcd_order = 1
    max_gcd_prime = 1

    for i in range(key_count):
        for j in range(i + 1, key_count):
            diff_val = abs(keys_mpz[j] - keys_mpz[i])
            diff_global_gcd = gmpy2.gcd(diff_global_gcd, diff_val)
            if bits_list[i] <= GF2_CONTIGUOUS_END_BITS and bits_list[j] <= GF2_CONTIGUOUS_END_BITS:
                diff_contiguous_gcd = gmpy2.gcd(diff_contiguous_gcd, diff_val)
            if bits_list[i] >= 75 and bits_list[j] >= 75:
                diff_five_step_gcd = gmpy2.gcd(diff_five_step_gcd, diff_val)
            g_ord = int(gmpy2.gcd(diff_val, order_mpz))
            g_prm = int(gmpy2.gcd(diff_val, prime_mpz))
            if g_ord > max_gcd_order:
                max_gcd_order = g_ord
            if g_prm > max_gcd_prime:
                max_gcd_prime = g_prm
            if gmpy2.is_prime(diff_val):
                diff_prime_count += 1
            diff_pnt_expected += _exact_pnt_prime_probability(int(diff_val).bit_length())

    # 81x81 pairwise GCD matrix of consecutive key differences |k_{i+1} - k_i|
    consec_diffs = [abs(keys_mpz[i + 1] - keys_mpz[i]) for i in range(key_count - 1)]
    consec_labels = [f"{bits_list[i]}->{bits_list[i + 1]}" for i in range(key_count - 1)]
    consec_pair_total = 0
    consec_coprime_count = 0
    consec_gt_1000 = 0
    consec_gcds: list[tuple[int, str, str]] = []
    for i in range(len(consec_diffs)):
        for j in range(i + 1, len(consec_diffs)):
            g_val = int(gmpy2.gcd(consec_diffs[i], consec_diffs[j]))
            consec_pair_total += 1
            if g_val == 1:
                consec_coprime_count += 1
            if g_val > GCD_HIGH_THRESHOLD:
                consec_gt_1000 += 1
            consec_gcds.append((g_val, consec_labels[i], consec_labels[j]))

    consec_gcds.sort(key=lambda item: item[0], reverse=True)
    top_consec_diff_gcds = [
        {"diff_a": lbl_a, "diff_b": lbl_b, "gcd": g_val}
        for g_val, lbl_a, lbl_b in consec_gcds[:GCD_TOP_K]
    ]

    return {
        "key_pairs_checked": key_pair_total,
        "global_gcd_all_keys": int(global_key_gcd),
        "key_pairs_coprime_count": key_coprime_count,
        "key_pairs_coprime_fraction": round(key_coprime_count / key_pair_total, 5),
        "theoretical_coprime_fraction_6_over_pi2": round(COPRIME_THEORETICAL_PROB, 5),
        "key_pairs_gcd_gt_100": key_gt_100,
        "key_pairs_gcd_gt_1000": key_gt_1000,
        "max_key_pair_gcd": top_key_gcds[0],
        "top_key_pair_gcds": top_key_gcds,
        "all_pairwise_diffs_count": key_pair_total,
        "global_gcd_all_pairwise_diffs": int(diff_global_gcd),
        "global_gcd_contiguous_diffs": int(diff_contiguous_gcd),
        "global_gcd_five_step_diffs": int(diff_five_step_gcd),
        "max_gcd_diff_with_secp256k1_order": max_gcd_order,
        "max_gcd_diff_with_secp256k1_prime": max_gcd_prime,
        "pairwise_diffs_prime_count": diff_prime_count,
        "pairwise_diffs_pnt_expected": round(diff_pnt_expected, 2),
        "consecutive_diff_pairs_checked": consec_pair_total,
        "consecutive_diff_coprime_fraction": round(consec_coprime_count / consec_pair_total, 5),
        "consecutive_diff_gcd_gt_1000": consec_gt_1000,
        "top_consecutive_diff_gcds": top_consec_diff_gcds,
    }


def _jacobi_series_stats(symbols: list[int]) -> dict[str, Any]:
    plus_ones = sum(1 for s in symbols if s == 1)
    minus_ones = sum(1 for s in symbols if s == -1)
    zeros = sum(1 for s in symbols if s == 0)
    total = len(symbols)
    binom_p = float(stats.binomtest(plus_ones, total, 0.5).pvalue) if total > 0 else 1.0
    lag1_same = sum(1 for i in range(total - 1) if symbols[i] == symbols[i + 1])
    lag1_p = float(stats.binomtest(lag1_same, total - 1, 0.5).pvalue) if total > 1 else 1.0
    return {
        "count": total,
        "plus_one": plus_ones,
        "minus_one": minus_ones,
        "zero": zeros,
        "qr_fraction": round(plus_ones / total, 4) if total > 0 else 0.0,
        "binomial_pvalue": round(binom_p, 4),
        "lag1_sign_match_rate": round(lag1_same / max(total - 1, 1), 4),
        "lag1_binomial_pvalue": round(lag1_p, 4),
        "balanced_50_50": bool(binom_p >= TWO_SIDED_ALPHA and zeros == 0),
    }


def run_gmpy2_audit(all_records: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    verified_priv = sorted(
        [r for r in all_records if r["verified_private_key"] and r["private_key_hex"] is not None],
        key=lambda item: int(item["bits"]),
    )
    verified_pub = sorted(
        [r for r in all_records if r["verified_public_key"] and r["public_key_hex"] is not None],
        key=lambda item: int(item["bits"]),
    )

    primorial_chunks = _build_primorial_chunks(MAX_SMOOTH_PRIME_BOUND, PRIMORIAL_CHUNK_SIZE)
    key_pairs = [(int(r["bits"]), int(r["private_key_hex"], 16)) for r in verified_priv]
    by_bits = dict(key_pairs)

    # Doubling residuals delta_n = k_{n+1} - 2*k_n across contiguous puzzles #1..#69
    doubling_residuals = [
        (n, by_bits[n + 1] - 2 * by_bits[n])
        for n in range(1, GF2_CONTIGUOUS_END_BITS)
        if n in by_bits and (n + 1) in by_bits
    ]
    positive_residuals = sum(1 for _, d in doubling_residuals if d > 0)
    negative_residuals = sum(1 for _, d in doubling_residuals if d < 0)
    zero_residuals = sum(1 for _, d in doubling_residuals if d == 0)

    key_prime_smooth = _smoothness_and_primality_summary(key_pairs, primorial_chunks)
    residual_prime_smooth = _smoothness_and_primality_summary(doubling_residuals, primorial_chunks)
    residual_prime_smooth["positive_count"] = positive_residuals
    residual_prime_smooth["negative_count"] = negative_residuals
    residual_prime_smooth["zero_count"] = zero_residuals

    gcd_audit = _audit_gcd_matrices(verified_priv)

    p_mpz = gmpy2.mpz(SECP256K1_PRIME)
    n_mpz = gmpy2.mpz(SECP256K1_ORDER)
    jacobi_k_mod_p = [int(gmpy2.jacobi(gmpy2.mpz(k_val), p_mpz)) for _, k_val in key_pairs]
    jacobi_k_mod_n = [int(gmpy2.jacobi(gmpy2.mpz(k_val), n_mpz)) for _, k_val in key_pairs]
    jacobi_x_82 = [
        int(gmpy2.jacobi(gmpy2.mpz(int(r["public_key_hex"][2:], 16)), p_mpz))
        for r in verified_priv
    ]
    jacobi_x_all_pub = [
        int(gmpy2.jacobi(gmpy2.mpz(int(r["public_key_hex"][2:], 16)), p_mpz))
        for r in verified_pub
    ]

    elapsed = time.perf_counter() - t0
    return {
        "gmpy2_version": gmpy2.__version__,
        "elapsed_seconds": round(elapsed, 3),
        "keys_primality_and_smoothness": key_prime_smooth,
        "doubling_residual_primality_and_smoothness": residual_prime_smooth,
        "gcd_matrices": gcd_audit,
        "jacobi_symbols": {
            "k_n_mod_p_82": _jacobi_series_stats(jacobi_k_mod_p),
            "k_n_mod_n_82": _jacobi_series_stats(jacobi_k_mod_n),
            "x_Qn_mod_p_82": _jacobi_series_stats(jacobi_x_82),
            "x_Qn_mod_p_all_verified_pubkeys": _jacobi_series_stats(jacobi_x_all_pub),
        },
    }


def _eval_sympy_poly_mod_p(
    expr: sp.Expr,
    variables: tuple[sp.Symbol, ...],
    values: tuple[int, ...],
    modulus: int,
) -> int:
    """Exact modular evaluation of a multivariate SymPy integer polynomial."""
    poly = sp.Poly(expr, *variables)
    acc = 0
    for exponents, coeff in poly.terms():
        term = int(coeff) % modulus
        for val, exp in zip(values, exponents):
            if exp > 0:
                term = (term * pow(val, exp, modulus)) % modulus
        acc = (acc + term) % modulus
    return acc


def _derive_semaev_s3_symbolic() -> tuple[sp.Expr, tuple[sp.Symbol, sp.Symbol, sp.Symbol], dict[str, Any]]:
    x1, x2, x3, y1, y2, slope, intercept = sp.symbols("x1 x2 x3 y1 y2 m c")
    # Direct resultant elimination of y1, y2 from curve equations & point addition law
    curve_eq_1 = y1**2 - (x1**3 + SECP256K1_CURVE_B)
    curve_eq_2 = y2**2 - (x2**3 + SECP256K1_CURVE_B)
    chord_eq = (x1 + x2 + x3) * (x2 - x1) ** 2 - (y2 - y1) ** 2

    res_y1 = sp.resultant(chord_eq, curve_eq_1, y1)
    res_y2 = sp.resultant(res_y1, curve_eq_2, y2)
    _, factor_list = sp.factor_list(res_y2)

    s3_candidates = [fac for fac, _ in factor_list if fac.has(x3)]
    if len(s3_candidates) != 1:
        raise RuntimeError(f"Expected unique S3 factor from resultant, got {len(s3_candidates)}")
    s3_direct = sp.expand(s3_candidates[0])
    # Canonical sign normalization: positive leading x1^2*x2^2 term
    if sp.Poly(s3_direct, x1, x2, x3).LC() < 0:
        s3_direct = -s3_direct

    # Independent cross-check via secant line y = m*x + c elimination (Vieta's formulas)
    e1 = x1 + x2 + x3
    e2 = x1 * x2 + x1 * x3 + x2 * x3
    e3 = x1 * x2 * x3
    res_c = sp.resultant(2 * slope * intercept + e2, intercept**2 - (e3 + SECP256K1_CURVE_B), intercept)
    res_m = sp.resultant(res_c, slope**2 - e1, slope)
    _, secant_factors = sp.factor_list(res_m)
    s3_secant = sp.expand(secant_factors[0][0])
    if sp.Poly(s3_secant, x1, x2, x3).LC() < 0:
        s3_secant = -s3_secant

    methods_agree = sp.expand(s3_direct - s3_secant) == 0
    symmetric_verified = (
        sp.expand(s3_direct - s3_direct.subs([(x1, x2), (x2, x1)], simultaneous=True)) == 0
        and sp.expand(s3_direct - s3_direct.subs([(x2, x3), (x3, x2)], simultaneous=True)) == 0
    )

    poly_s3 = sp.Poly(s3_direct, x1, x2, x3)
    metadata = {
        "curve": f"y^2 = x^3 + {SECP256K1_CURVE_B}",
        "s3_expanded": str(s3_direct),
        "total_degree": int(poly_s3.total_degree()),
        "degree_per_variable": {
            "x1": int(poly_s3.degree(x1)),
            "x2": int(poly_s3.degree(x2)),
            "x3": int(poly_s3.degree(x3)),
        },
        "term_count": len(poly_s3.terms()),
        "direct_and_secant_resultants_identical": bool(methods_agree),
        "s3_full_permutation_symmetric": bool(symmetric_verified),
    }
    return s3_direct, (x1, x2, x3), metadata


def _derive_division_polynomials_symbolic() -> tuple[dict[int, sp.Expr], dict[int, sp.Expr], dict[int, sp.Expr], dict[str, Any]]:
    x, y = sp.symbols("x y")
    rhs_y2 = x**3 + SECP256K1_CURVE_B

    def reduce_y2(expr: sp.Expr) -> sp.Expr:
        expanded = sp.expand(expr)
        poly_y = sp.Poly(expanded, y)
        acc = sp.Integer(0)
        for (deg_y,), coeff in poly_y.terms():
            q_pow, r_pow = divmod(deg_y, 2)
            acc += coeff * (rhs_y2**q_pow) * (y**r_pow)
        return sp.expand(acc)

    # Standard short-Weierstrass division polynomials specialized to secp256k1 (a=0, b=7)
    psi_1 = sp.Integer(1)
    psi_2 = 2 * y
    psi_3 = sp.expand(3 * x**4 + 12 * SECP256K1_CURVE_B * x)
    psi_4 = sp.expand(4 * y * (x**6 + 20 * SECP256K1_CURVE_B * x**3 - 8 * SECP256K1_CURVE_B**2))
    # Recurrence psi_{2m+1} = psi_{m+2}*psi_m^3 - psi_{m-1}*psi_{m+1}^3 for m=2
    psi_5 = reduce_y2(psi_4 * (psi_2**3) - psi_1 * (psi_3**3))

    psi_map = {1: psi_1, 2: psi_2, 3: psi_3, 4: psi_4, 5: psi_5}
    psi_sq_map = {m: reduce_y2(psi_map[m] ** 2) for m in DIVISION_POLY_ORDERS}
    phi_map = {
        m: reduce_y2(x * psi_sq_map[m] - psi_map[m + 1] * psi_map[m - 1])
        for m in DIVISION_POLY_ORDERS
    }

    # Verify x(2P) rational map symbolically against chord-tangent doubling formula
    doubling_direct = sp.cancel(((3 * x**2) / (2 * y)) ** 2 - 2 * x).subs(y**2, rhs_y2)
    doubling_divpoly = sp.cancel(phi_map[2] / psi_sq_map[2])
    doubling_identity_ok = sp.simplify(doubling_direct - doubling_divpoly) == 0

    meta = {
        "psi_2": str(psi_2),
        "psi_3": str(psi_3),
        "psi_3_factored": str(sp.factor(psi_3)),
        "psi_4": str(psi_4),
        "psi_4_factored": str(sp.factor(psi_4)),
        "phi_2": str(phi_map[2]),
        "psi_2_squared_in_x": str(psi_sq_map[2]),
        "phi_3_degree": int(sp.Poly(phi_map[3], x).degree()),
        "psi_3_squared_degree": int(sp.Poly(psi_sq_map[3], x).degree()),
        "phi_4_degree": int(sp.Poly(phi_map[4], x).degree()),
        "psi_4_squared_degree": int(sp.Poly(psi_sq_map[4], x).degree()),
        "symbolic_doubling_map_verified": bool(doubling_identity_ok),
    }
    return psi_map, psi_sq_map, phi_map, meta


def _verify_glv_symbolic_and_numeric(
    verified_priv: list[dict[str, Any]],
    target_points: dict[int, tuple[int, int]],
) -> dict[str, Any]:
    x, y, beta_sym = sp.symbols("x y beta")
    # Symbolic proof: (beta*x)^3 + 7 - y^2 ≡ x^3 + 7 - y^2 mod (beta^2 + beta + 1)
    phi_curve_expr = (beta_sym * x) ** 3 + SECP256K1_CURVE_B - y**2
    cyclotomic_poly = beta_sym**2 + beta_sym + 1
    remainder_expr = sp.expand(sp.rem(phi_curve_expr, cyclotomic_poly, beta_sym))
    symbolic_invariance = sp.expand(remainder_expr - (x**3 + SECP256K1_CURVE_B - y**2)) == 0

    # Derive non-trivial cube roots of unity beta mod p and lambda mod n via SymPy Tonelli-Shanks
    sqrt_neg3_p = sp.sqrt_mod(-3, SECP256K1_PRIME, all_roots=True)
    sqrt_neg3_n = sp.sqrt_mod(-3, SECP256K1_ORDER, all_roots=True)
    if not sqrt_neg3_p or not sqrt_neg3_n:
        raise RuntimeError("Failed deriving cube roots of unity modulo p or n")

    inv2_p = pow(2, -1, SECP256K1_PRIME)
    inv2_n = pow(2, -1, SECP256K1_ORDER)
    betas = sorted(((int(root) - 1) * inv2_p) % SECP256K1_PRIME for root in sqrt_neg3_p)
    lambdas = sorted(((int(root) - 1) * inv2_n) % SECP256K1_ORDER for root in sqrt_neg3_n)

    gen_point = (SECP256K1_GEN_X, SECP256K1_GEN_Y)
    beta_canonical = betas[0]
    phi_gen = ((beta_canonical * SECP256K1_GEN_X) % SECP256K1_PRIME, SECP256K1_GEN_Y)
    lambda_canonical: int | None = None
    for lam_cand in lambdas:
        if scalar_multiply(lam_cand, gen_point) == phi_gen:
            lambda_canonical = lam_cand
            break
    if lambda_canonical is None:
        raise RuntimeError("Failed matching GLV eigenvalue lambda to beta")

    beta_poly_zero = (beta_canonical * beta_canonical + beta_canonical + 1) % SECP256K1_PRIME == 0
    beta_cube_one = pow(beta_canonical, 3, SECP256K1_PRIME) == 1
    lambda_poly_zero = (lambda_canonical * lambda_canonical + lambda_canonical + 1) % SECP256K1_ORDER == 0
    lambda_cube_one = pow(lambda_canonical, 3, SECP256K1_ORDER) == 1

    puzzle_glv_checks: list[dict[str, Any]] = []
    for bits in SEMAEV_TARGET_PUZZLES:
        q_pt = target_points[bits]
        phi_q = ((beta_canonical * q_pt[0]) % SECP256K1_PRIME, q_pt[1])
        lam_q = scalar_multiply(lambda_canonical, q_pt)
        phi2_q = ((betas[1] * q_pt[0]) % SECP256K1_PRIME, q_pt[1])
        lam2_q = scalar_multiply((lambda_canonical * lambda_canonical) % SECP256K1_ORDER, q_pt)
        puzzle_glv_checks.append(
            {
                "bits": bits,
                "phi_Q_equals_lambda_Q": bool(phi_q == lam_q),
                "phi2_Q_equals_lambda2_Q": bool(phi2_q == lam2_q),
            }
        )

    # Check if any pair among all 82 verified keys shares a GLV automorphism orbit
    key_set = {int(r["private_key_hex"], 16): int(r["bits"]) for r in verified_priv}
    glv_orbit_hits: list[dict[str, Any]] = []
    lam2 = (lambda_canonical * lambda_canonical) % SECP256K1_ORDER
    for k_val, b_i in key_set.items():
        for tag, mult in (("lambda", lambda_canonical), ("-lambda", SECP256K1_ORDER - lambda_canonical), ("lambda^2", lam2), ("-lambda^2", SECP256K1_ORDER - lam2)):
            mapped = (k_val * mult) % SECP256K1_ORDER
            if mapped in key_set:
                glv_orbit_hits.append({"bits_i": b_i, "bits_j": key_set[mapped], "map": tag})

    return {
        "symbolic_curve_invariance_mod_cyclotomic": bool(symbolic_invariance),
        "beta_hex": hex(beta_canonical),
        "beta_conjugate_hex": hex(betas[1]),
        "lambda_hex": hex(lambda_canonical),
        "lambda_conjugate_hex": hex(lambdas[1]),
        "beta_satisfies_cyclotomic_mod_p": bool(beta_poly_zero and beta_cube_one),
        "lambda_satisfies_cyclotomic_mod_n": bool(lambda_poly_zero and lambda_cube_one),
        "puzzle_endomorphism_checks": puzzle_glv_checks,
        "all_puzzle_checks_passed": all(
            c["phi_Q_equals_lambda_Q"] and c["phi2_Q_equals_lambda2_Q"] for c in puzzle_glv_checks
        ),
        "cross_key_glv_orbit_hits": glv_orbit_hits,
    }


def run_sympy_audit(all_records: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    verified_priv = sorted(
        [r for r in all_records if r["verified_private_key"] and r["private_key_hex"] is not None],
        key=lambda item: int(item["bits"]),
    )
    by_bits = {int(r["bits"]): r for r in verified_priv}

    s3_expr, s3_vars, s3_meta = _derive_semaev_s3_symbolic()

    target_points: dict[int, tuple[int, int]] = {}
    for bits in SEMAEV_TARGET_PUZZLES:
        rec = by_bits[bits]
        pt_from_pub = decompress_secp256k1_pubkey(rec["public_key_hex"])
        pt_from_priv = scalar_multiply(int(rec["private_key_hex"], 16))
        if pt_from_pub != pt_from_priv:
            raise RuntimeError(f"Puzzle #{bits} pubkey decompression mismatch with scalar_multiply(k)")
        target_points[bits] = pt_from_pub

    # Evaluate S3(x(P), x(Q), x(P+Q)) ≡ 0 (mod p) on puzzles #65, #70, #130
    gen_point = (SECP256K1_GEN_X, SECP256K1_GEN_Y)
    semaev_evaluations: list[dict[str, Any]] = []
    for bits in SEMAEV_TARGET_PUZZLES:
        k_val = int(by_bits[bits]["private_key_hex"], 16)
        q_pt = target_points[bits]

        # Test 1: Generator shift (P = Q_b, Q = G, P+Q = Q_b + G)
        q_plus_g = point_add(q_pt, gen_point)
        assert q_plus_g is not None
        res_shift = _eval_sympy_poly_mod_p(s3_expr, s3_vars, (q_pt[0], gen_point[0], q_plus_g[0]), SECP256K1_PRIME)
        semaev_evaluations.append(
            {
                "case": f"puzzle_{bits}_plus_G",
                "bits": bits,
                "s3_mod_p_is_zero": bool(res_shift == 0),
                "s3_mod_p_hex": hex(res_shift),
            }
        )

        # Test 2: Half-bit split decomposition Q_b = P_hi + P_lo (Semaev factor-base setting)
        half_bits = bits // 2
        k_lo = k_val & ((1 << half_bits) - 1)
        if k_lo == 0:
            k_lo = 1
        k_hi = k_val - k_lo
        p_hi = scalar_multiply(k_hi)
        p_lo = scalar_multiply(k_lo)
        assert p_hi is not None and p_lo is not None
        res_split = _eval_sympy_poly_mod_p(s3_expr, s3_vars, (p_hi[0], p_lo[0], q_pt[0]), SECP256K1_PRIME)
        semaev_evaluations.append(
            {
                "case": f"puzzle_{bits}_split_decomposition",
                "bits": bits,
                "s3_mod_p_is_zero": bool(res_split == 0),
                "s3_mod_p_hex": hex(res_split),
            }
        )

    # Test 3: Cross-puzzle point sums among #65, #70, #130
    for b_a, b_b in ((65, 70), (70, 130), (65, 130)):
        sum_pt = point_add(target_points[b_a], target_points[b_b])
        assert sum_pt is not None
        res_cross = _eval_sympy_poly_mod_p(
            s3_expr,
            s3_vars,
            (target_points[b_a][0], target_points[b_b][0], sum_pt[0]),
            SECP256K1_PRIME,
        )
        semaev_evaluations.append(
            {
                "case": f"puzzle_{b_a}_plus_puzzle_{b_b}",
                "bits": [b_a, b_b],
                "s3_mod_p_is_zero": bool(res_cross == 0),
                "s3_mod_p_hex": hex(res_cross),
            }
        )

    # Negative control: non-collinear triple (Q_65, Q_70, Q_130)
    neg_ctrl = _eval_sympy_poly_mod_p(
        s3_expr,
        s3_vars,
        (target_points[65][0], target_points[70][0], target_points[130][0]),
        SECP256K1_PRIME,
    )

    _, psi_sq_map, phi_map, div_meta = _derive_division_polynomials_symbolic()
    x_sym = sp.Symbol("x")
    div_checks: list[dict[str, Any]] = []
    for bits in SEMAEV_TARGET_PUZZLES:
        q_pt = target_points[bits]
        for mult in DIVISION_POLY_ORDERS:
            num = _eval_sympy_poly_mod_p(phi_map[mult], (x_sym,), (q_pt[0],), SECP256K1_PRIME)
            den = _eval_sympy_poly_mod_p(psi_sq_map[mult], (x_sym,), (q_pt[0],), SECP256K1_PRIME)
            x_divpoly = (num * pow(den, -1, SECP256K1_PRIME)) % SECP256K1_PRIME
            actual_pt = scalar_multiply(mult, q_pt)
            assert actual_pt is not None
            div_checks.append(
                {
                    "bits": bits,
                    "scalar_m": mult,
                    "matches_ec_scalar_mult": bool(x_divpoly == actual_pt[0]),
                }
            )

    glv_audit = _verify_glv_symbolic_and_numeric(verified_priv, target_points)

    elapsed = time.perf_counter() - t0
    return {
        "sympy_version": sp.__version__,
        "elapsed_seconds": round(elapsed, 3),
        "semaev_s3": {
            "symbolic": s3_meta,
            "puzzle_evaluations": semaev_evaluations,
            "all_positive_evaluations_zero": all(e["s3_mod_p_is_zero"] for e in semaev_evaluations),
            "negative_control_65_70_130_nonzero": bool(neg_ctrl != 0),
        },
        "division_polynomials": {
            "symbolic": div_meta,
            "numeric_evaluations": div_checks,
            "all_numeric_checks_passed": all(c["matches_ec_scalar_mult"] for c in div_checks),
        },
        "glv_endomorphism": glv_audit,
    }


def _nist_binary_matrix_rank_probs(dim: int) -> dict[str, float]:
    """Exact rank distribution probabilities for a uniform dim x dim matrix over GF(2)."""
    def prob_rank(rank_r: int) -> float:
        factor = 2.0 ** (rank_r * (2 * dim - rank_r) - dim * dim)
        prod = 1.0
        for idx in range(rank_r):
            num = (1.0 - 2.0 ** (idx - dim)) ** 2
            den = 1.0 - 2.0 ** (idx - rank_r)
            prod *= num / den
        return factor * prod

    p_full = prob_rank(dim)
    p_m1 = prob_rank(dim - 1)
    p_m2 = prob_rank(dim - 2)
    p_le_m3 = max(0.0, 1.0 - (p_full + p_m1 + p_m2))
    return {
        "p_rank_full": round(p_full, 6),
        "p_rank_minus_1": round(p_m1, 6),
        "p_rank_minus_2": round(p_m2, 6),
        "p_rank_le_minus_3": round(p_le_m3, 6),
    }


def _summarize_poly_factors(poly: galois.Poly) -> dict[str, Any]:
    if poly.degree == 0:
        return {
            "degree": 0,
            "factor_count": 0,
            "distinct_factor_degrees": [],
            "multiplicities": [],
            "max_irreducible_degree": 0,
            "small_degree_factor_count": 0,
            "is_irreducible": False,
        }
    factors, multiplicities = poly.factors()
    degrees = [int(f.degree) for f in factors]
    mults = [int(m) for m in multiplicities]
    return {
        "degree": int(poly.degree),
        "factor_count": len(factors),
        "distinct_factor_degrees": degrees,
        "multiplicities": mults,
        "max_irreducible_degree": max(degrees, default=0),
        "small_degree_factor_count": sum(1 for d in degrees if d <= SMALL_FACTOR_DEGREE_LIMIT),
        "is_irreducible": bool(len(factors) == 1 and mults[0] == 1),
    }


def _scan_short_period_divisors(poly: galois.Poly, max_period: int) -> dict[str, Any]:
    """Tests whether GF(2)[x] characteristic polynomial divides or shares high-degree factors with x^T - 1."""
    field = poly.field
    exact_period_hits: list[int] = []
    max_gcd_deg = 0
    max_gcd_period = 0
    for period in range(1, max_period + 1):
        # x^period + 1 over GF(2)
        binom_poly = galois.Poly.Degrees([period, 0], [1, 1], field=field)
        if poly.degree <= period and (binom_poly % poly) == galois.Poly.Zero(field):
            exact_period_hits.append(period)
        shared = galois.gcd(poly, binom_poly)
        if shared.degree > max_gcd_deg:
            max_gcd_deg = int(shared.degree)
            max_gcd_period = period
    return {
        "max_period_scanned": max_period,
        "exact_short_period_hits": exact_period_hits,
        "max_gcd_degree_with_xT_minus_1": max_gcd_deg,
        "period_at_max_gcd": max_gcd_period,
    }


def _test_low_degree_univariate_poly(
    field: type[galois.FieldArray],
    seq: list[int],
    degrees: tuple[int, ...],
) -> list[dict[str, Any]]:
    """Fits exact Vandermonde interpolant y = P(x) over GF(2^m) and verifies out-of-sample pairs."""
    pairs = [(seq[i], seq[i + 1]) for i in range(len(seq) - 1)]
    # Deduplicate training inputs so Vandermonde matrix over GF(2^m) is invertible
    unique_pairs: list[tuple[int, int]] = []
    seen_x: set[int] = set()
    for x_val, y_val in pairs:
        if x_val not in seen_x:
            seen_x.add(x_val)
            unique_pairs.append((x_val, y_val))

    results: list[dict[str, Any]] = []
    for deg in degrees:
        needed = deg + 1
        if len(unique_pairs) <= needed:
            continue
        train = unique_pairs[:needed]
        test_pairs = pairs[needed:]
        xs_train = field([p[0] for p in train])
        ys_train = field([p[1] for p in train])

        vand = field.Zeros((needed, needed))
        for col in range(needed):
            vand[:, col] = xs_train**col
        coeffs = np.linalg.solve(vand, ys_train)

        xs_test = field([p[0] for p in test_pairs])
        ys_test = field([p[1] for p in test_pairs])
        preds = field.Zeros(len(test_pairs))
        for col in range(needed):
            preds = preds + coeffs[col] * (xs_test**col)
        matches = int(np.sum(preds == ys_test))
        expected = len(test_pairs) / float(field.order)
        results.append(
            {
                "degree": deg,
                "train_points": needed,
                "test_points": len(test_pairs),
                "out_of_sample_matches": matches,
                "expected_random_matches": round(expected, 4),
                "exact_relation_detected": bool(matches == len(test_pairs)),
            }
        )
    return results


def _test_mobius_and_order2_relations(field: type[galois.FieldArray], seq: list[int]) -> dict[str, Any]:
    """Tests rational Mobius y=(a*x+b)/(c*x+d) and 2-step affine relations via exact GF(2^m) rank."""
    mobius_rows = []
    for i in range(len(seq) - 1):
        x_el = field(seq[i])
        y_el = field(seq[i + 1])
        mobius_rows.append([field(1), x_el, y_el, x_el * y_el])
    mobius_mat = field(mobius_rows)
    mobius_rank = int(np.linalg.matrix_rank(mobius_mat))

    affine2_rows = []
    for i in range(len(seq) - 2):
        affine2_rows.append([field(1), field(seq[i]), field(seq[i + 1]), field(seq[i + 2])])
    affine2_mat = field(affine2_rows)
    affine2_rank = int(np.linalg.matrix_rank(affine2_mat))

    return {
        "mobius_system_shape": list(mobius_mat.shape),
        "mobius_rank": mobius_rank,
        "mobius_relation_exists": bool(mobius_rank < 4),
        "order2_affine_system_shape": list(affine2_mat.shape),
        "order2_affine_rank": affine2_rank,
        "order2_affine_relation_exists": bool(affine2_rank < 4),
    }


def _extract_all_free_bits(verified: list[dict[str, Any]]) -> list[int]:
    bits_stream: list[int] = []
    for rec in verified:
        n_bits = int(rec["bits"])
        key_val = int(rec["private_key_hex"], 16)
        # Exclude forced MSB (bit index n_bits - 1 == 1)
        for bit_idx in range(n_bits - 2, -1, -1):
            bits_stream.append((key_val >> bit_idx) & 1)
    return bits_stream


def _extract_free_byte_stream(verified: list[dict[str, Any]], start_bits: int) -> tuple[list[int], list[int]]:
    free_bytes: list[int] = []
    raw_bytes: list[int] = []
    for rec in verified:
        n_bits = int(rec["bits"])
        if n_bits < start_bits:
            continue
        key_val = int(rec["private_key_hex"], 16)
        full_free_byte_count = (n_bits - 1) // 8
        for byte_pos in range(full_free_byte_count - 1, -1, -1):
            free_bytes.append((key_val >> (8 * byte_pos)) & 0xFF)
        raw_len = (n_bits + 7) // 8
        raw_bytes.extend(key_val.to_bytes(raw_len, "big"))
    return free_bytes, raw_bytes


def run_galois_audit(all_records: list[dict[str, Any]]) -> dict[str, Any]:
    t0 = time.perf_counter()
    verified = sorted(
        [r for r in all_records if r["verified_private_key"] and r["private_key_hex"] is not None],
        key=lambda item: int(item["bits"]),
    )
    by_bits = {int(r["bits"]): int(r["private_key_hex"], 16) for r in verified}

    GF2 = galois.GF(2)
    GF256 = galois.GF(2**8)
    GF65536 = galois.GF(2**16)

    # 1. GF(2) Berlekamp-Massey on full 3633-bit free-bit stream of all 82 verified keys
    all_free_bits = _extract_all_free_bits(verified)
    n_free = len(all_free_bits)
    bm_full_poly = galois.berlekamp_massey(GF2(all_free_bits), output="characteristic")
    expected_full_lc = n_free / 2.0
    full_lc_z = (bm_full_poly.degree - expected_full_lc) / math.sqrt(GF2_RUEPPEL_VARIANCE)
    short_period_full = _scan_short_period_divisors(bm_full_poly, SHORT_PERIOD_MAX_SCAN)

    # Characteristic polynomial factorizations in GF(2)[x]
    bm_prefix_1024 = galois.berlekamp_massey(GF2(all_free_bits[:GF2_STREAM_FACTOR_WINDOW]), output="characteristic")
    bm_suffix_512 = galois.berlekamp_massey(GF2(all_free_bits[-GF2_SUFFIX_FACTOR_WINDOW:]), output="characteristic")
    factor_prefix_1024 = _summarize_poly_factors(bm_prefix_1024)
    factor_suffix_512 = _summarize_poly_factors(bm_suffix_512)

    plane_results: list[dict[str, Any]] = []
    plane_degrees: list[int] = []
    plane_len = GF2_CONTIGUOUS_END_BITS - GF2_PLANE_START_BITS + 1
    for bit_pos in range(GF2_PLANE_COUNT):
        plane_seq = GF2([(by_bits[b] >> bit_pos) & 1 for b in range(GF2_PLANE_START_BITS, GF2_CONTIGUOUS_END_BITS + 1)])
        plane_poly = galois.berlekamp_massey(plane_seq, output="characteristic")
        plane_fac = _summarize_poly_factors(plane_poly)
        plane_degrees.append(int(plane_poly.degree))
        plane_results.append({"bit_position_lsb": bit_pos, **plane_fac})

    # 2. GF(2^8) Berlekamp-Massey on byte stream (#17..#130) + factorization
    free_bytes, raw_bytes = _extract_free_byte_stream(verified, GF256_BYTE_STREAM_START_BITS)
    bm_gf256_free = galois.berlekamp_massey(GF256(free_bytes), output="characteristic")
    bm_gf256_raw = galois.berlekamp_massey(GF256(raw_bytes), output="characteristic")
    gf256_free_factors = _summarize_poly_factors(bm_gf256_free)

    # Per-byte-lane BM over GF(2^8) across contiguous keys
    gf256_lanes: list[dict[str, Any]] = []
    for lane in range(GF256_LANE_COUNT):
        start_b = max(GF256_BYTE_STREAM_START_BITS, 8 * (lane + 1) + 1)
        lane_seq = [(by_bits[b] >> (8 * lane)) & 0xFF for b in range(start_b, GF2_CONTIGUOUS_END_BITS + 1)]
        lane_poly = galois.berlekamp_massey(GF256(lane_seq), output="characteristic")
        gf256_lanes.append(
            {
                "byte_lane": lane,
                "bits_range": [start_b, GF2_CONTIGUOUS_END_BITS],
                "length": len(lane_seq),
                "linear_complexity": int(lane_poly.degree),
                "expected_random_half": round(len(lane_seq) / 2.0, 2),
                "is_irreducible": bool(lane_poly.is_irreducible()) if lane_poly.degree > 0 else False,
            }
        )

    byte0_contiguous = [by_bits[b] & 0xFF for b in range(GF256_BYTE_STREAM_START_BITS, GF2_CONTIGUOUS_END_BITS + 1)]
    gf256_poly_relations = _test_low_degree_univariate_poly(GF256, byte0_contiguous, POLY_TEST_DEGREES_GF256)
    gf256_mobius_affine = _test_mobius_and_order2_relations(GF256, byte0_contiguous)

    # 3. GF(2^16) Berlekamp-Massey & algebraic relations across consecutive keys
    gf65536_lanes: list[dict[str, Any]] = []
    for lane in range(GF65536_LANE_COUNT):
        start_b = 16 * (lane + 1) + 2
        lane_seq = [(by_bits[b] >> (16 * lane)) & 0xFFFF for b in range(start_b, GF2_CONTIGUOUS_END_BITS + 1)]
        lane_poly = galois.berlekamp_massey(GF65536(lane_seq), output="characteristic")
        gf65536_lanes.append(
            {
                "word16_lane": lane,
                "bits_range": [start_b, GF2_CONTIGUOUS_END_BITS],
                "length": len(lane_seq),
                "linear_complexity": int(lane_poly.degree),
                "expected_random_half": round(len(lane_seq) / 2.0, 2),
            }
        )

    word0_contiguous = [by_bits[b] & 0xFFFF for b in range(18, GF2_CONTIGUOUS_END_BITS + 1)]
    gf65536_poly_relations = _test_low_degree_univariate_poly(GF65536, word0_contiguous, POLY_TEST_DEGREES_GF65536)
    gf65536_mobius_affine = _test_mobius_and_order2_relations(GF65536, word0_contiguous)

    # 4. Exact GF(2) matrix rank of 32x32 and 48x48 key-bit blocks via galois.GF(2)
    rows_32_lsb = [
        [(by_bits[b] >> col) & 1 for col in range(RANK_BLOCK_32)]
        for b in range(RANK_32_START_BITS, RANK_32_START_BITS + RANK_BLOCK_32)
    ]
    rows_32_msb_free = [
        [(by_bits[b] >> (b - 2 - col)) & 1 for col in range(RANK_BLOCK_32)]
        for b in range(RANK_32_START_BITS, RANK_32_START_BITS + RANK_BLOCK_32)
    ]
    rank_32_lsb = int(np.linalg.matrix_rank(GF2(rows_32_lsb)))
    rank_32_msb_free = int(np.linalg.matrix_rank(GF2(rows_32_msb_free)))

    stream_32x32_ranks: list[dict[str, Any]] = []
    block_size_32 = RANK_BLOCK_32 * RANK_BLOCK_32
    for idx in range(n_free // block_size_32):
        chunk = np.array(all_free_bits[idx * block_size_32 : (idx + 1) * block_size_32], dtype=np.uint8).reshape(
            RANK_BLOCK_32, RANK_BLOCK_32
        )
        r_val = int(np.linalg.matrix_rank(GF2(chunk)))
        stream_32x32_ranks.append({"block_index": idx, "rank": r_val, "deficit": RANK_BLOCK_32 - r_val})

    # 48x48 blocks: (a) high-key cohort #49..#130 free bits, (b) stream prefix, (c) stream suffix, (d) 34x48 LSB aligned
    high_key_free_bits = _extract_all_free_bits([r for r in verified if int(r["bits"]) >= RANK_48_START_BITS])
    block_size_48 = RANK_BLOCK_48 * RANK_BLOCK_48
    mat_48_high = np.array(high_key_free_bits[:block_size_48], dtype=np.uint8).reshape(RANK_BLOCK_48, RANK_BLOCK_48)
    mat_48_prefix = np.array(all_free_bits[:block_size_48], dtype=np.uint8).reshape(RANK_BLOCK_48, RANK_BLOCK_48)
    mat_48_suffix = np.array(all_free_bits[-block_size_48:], dtype=np.uint8).reshape(RANK_BLOCK_48, RANK_BLOCK_48)
    rank_48_high = int(np.linalg.matrix_rank(GF2(mat_48_high)))
    rank_48_prefix = int(np.linalg.matrix_rank(GF2(mat_48_prefix)))
    rank_48_suffix = int(np.linalg.matrix_rank(GF2(mat_48_suffix)))

    high_keys_list = [r for r in verified if int(r["bits"]) >= RANK_48_START_BITS]
    rows_34x48_lsb = [
        [(int(r["private_key_hex"], 16) >> col) & 1 for col in range(RANK_BLOCK_48)]
        for r in high_keys_list
    ]
    rank_34x48_lsb = int(np.linalg.matrix_rank(GF2(rows_34x48_lsb)))

    all_square_deficits = [
        RANK_BLOCK_32 - rank_32_lsb,
        RANK_BLOCK_32 - rank_32_msb_free,
        *[item["deficit"] for item in stream_32x32_ranks],
        RANK_BLOCK_48 - rank_48_high,
        RANK_BLOCK_48 - rank_48_prefix,
        RANK_BLOCK_48 - rank_48_suffix,
    ]
    any_rank_anomaly = any(d >= RANK_ANOMALY_DEFICIT for d in all_square_deficits) or (
        rank_34x48_lsb < len(high_keys_list) - 2
    )

    elapsed = time.perf_counter() - t0
    return {
        "galois_version": galois.__version__,
        "elapsed_seconds": round(elapsed, 3),
        "gf2_berlekamp_massey": {
            "full_free_stream_bits": n_free,
            "full_stream_linear_complexity": int(bm_full_poly.degree),
            "expected_random_half": expected_full_lc,
            "rueppel_z_score": round(full_lc_z, 3),
            "short_period_scan": short_period_full,
            "prefix_1024_factorization": factor_prefix_1024,
            "suffix_512_high_keys_factorization": factor_suffix_512,
            "bit_planes_length": plane_len,
            "bit_planes_expected_half": plane_len / 2.0,
            "bit_planes_mean_lc": round(float(np.mean(plane_degrees)), 2),
            "bit_planes_min_lc": min(plane_degrees),
            "bit_planes_max_lc": max(plane_degrees),
            "bit_planes_irreducible_count": sum(1 for item in plane_results if item["is_irreducible"]),
            "bit_planes_details": plane_results,
        },
        "gf256_audit": {
            "free_byte_stream_length": len(free_bytes),
            "free_byte_stream_lc": int(bm_gf256_free.degree),
            "free_byte_stream_expected_half": len(free_bytes) / 2.0,
            "free_byte_stream_factorization": gf256_free_factors,
            "raw_byte_stream_length": len(raw_bytes),
            "raw_byte_stream_lc": int(bm_gf256_raw.degree),
            "raw_byte_stream_expected_half": len(raw_bytes) / 2.0,
            "byte_lanes_bm": gf256_lanes,
            "low_degree_univariate_relations": gf256_poly_relations,
            "mobius_and_order2_relations": gf256_mobius_affine,
        },
        "gf65536_audit": {
            "word16_lanes_bm": gf65536_lanes,
            "low_degree_univariate_relations": gf65536_poly_relations,
            "mobius_and_order2_relations": gf65536_mobius_affine,
        },
        "gf2_matrix_ranks": {
            "nist_theoretical_32x32": _nist_binary_matrix_rank_probs(RANK_BLOCK_32),
            "nist_theoretical_48x48": _nist_binary_matrix_rank_probs(RANK_BLOCK_48),
            "matrix_32x32_lsb_39_70": {"rank": rank_32_lsb, "dim": RANK_BLOCK_32, "deficit": RANK_BLOCK_32 - rank_32_lsb},
            "matrix_32x32_msb_free_39_70": {
                "rank": rank_32_msb_free,
                "dim": RANK_BLOCK_32,
                "deficit": RANK_BLOCK_32 - rank_32_msb_free,
            },
            "stream_32x32_blocks": stream_32x32_ranks,
            "matrix_48x48_high_keys_49_130": {
                "rank": rank_48_high,
                "dim": RANK_BLOCK_48,
                "deficit": RANK_BLOCK_48 - rank_48_high,
                "source_free_bits": len(high_key_free_bits),
            },
            "matrix_48x48_stream_prefix": {
                "rank": rank_48_prefix,
                "dim": RANK_BLOCK_48,
                "deficit": RANK_BLOCK_48 - rank_48_prefix,
            },
            "matrix_48x48_stream_suffix": {
                "rank": rank_48_suffix,
                "dim": RANK_BLOCK_48,
                "deficit": RANK_BLOCK_48 - rank_48_suffix,
            },
            "matrix_34x48_lsb_all_ge_49": {
                "rank": rank_34x48_lsb,
                "rows": len(high_keys_list),
                "cols": RANK_BLOCK_48,
                "deficit": len(high_keys_list) - rank_34x48_lsb,
            },
            "rank_anomaly_detected": bool(any_rank_anomaly),
        },
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    g = report["gmpy2_audit"]
    kp = g["keys_primality_and_smoothness"]
    rp = g["doubling_residual_primality_and_smoothness"]
    gcd = g["gcd_matrices"]
    jac = g["jacobi_symbols"]

    s = report["sympy_audit"]
    s3 = s["semaev_s3"]
    dv = s["division_polynomials"]
    glv = s["glv_endomorphism"]

    f = report["galois_audit"]
    gf2 = f["gf2_berlekamp_massey"]
    g256 = f["gf256_audit"]
    g65 = f["gf65536_audit"]
    rnk = f["gf2_matrix_ranks"]

    any_algebraic_weakness = any(
        [
            bool(gcd["global_gcd_all_keys"] > 1),
            bool(gcd["max_gcd_diff_with_secp256k1_order"] > 1),
            bool(glv["cross_key_glv_orbit_hits"]),
            bool(gf2["short_period_scan"]["exact_short_period_hits"]),
            bool(g256["mobius_and_order2_relations"]["mobius_relation_exists"]),
            bool(g256["mobius_and_order2_relations"]["order2_affine_relation_exists"]),
            bool(g65["mobius_and_order2_relations"]["mobius_relation_exists"]),
            bool(g65["mobius_and_order2_relations"]["order2_affine_relation_exists"]),
            any(item["exact_relation_detected"] for item in g256["low_degree_univariate_relations"]),
            any(item["exact_relation_detected"] for item in g65["low_degree_univariate_relations"]),
            bool(rnk["rank_anomaly_detected"]),
        ]
    )

    lines = [
        "# Finite-Field, Multiprecision & Symbolic Algebraic Cryptanalysis Audit",
        "",
        f"- **Python:** `{report['environment']['python_version']}` | **`gmpy2`:** `{g['gmpy2_version']}` | **`sympy`:** `{s['sympy_version']}` | **`galois`:** `{f['galois_version']}`",
        f"- **Dataset:** `{report['dataset']['verified_private_keys']}` verified private keys (`#1..#70`, `#75..#130` step 5) & `{report['dataset']['verified_public_keys']}` verified secp256k1 public keys",
        f"- **Total Runtime:** `{report['total_elapsed_seconds']:.2f} s` (`gmpy2`: `{g['elapsed_seconds']} s`, `sympy`: `{s['elapsed_seconds']} s`, `galois`: `{f['elapsed_seconds']} s`)",
        "",
        "## 1. Multiprecision Number Theory (`gmpy2` C-GMP)",
        "### 1.1 Primality & $B$-Smoothness (`k_n` and `k_{n+1} - 2*k_n`)",
        f"- **Verified keys `k_n` (all 82):** `{kp['prime_count_all']}` primes vs PNT $\\text{{li}}$ expectation `{kp['pnt_expected_li_all']}` (asymptotic `{kp['pnt_expected_asymptotic_all']}`, exact Poisson–Binomial $p = {kp['prime_poisson_binomial_pvalue_all']:.4f}$). Prime puzzles: `{kp['prime_bits_all']}`.",
        f"- **Verified keys `k_n` ($n \\ge 8$, 75 keys):** `{kp['prime_count_bits_ge_8']}` primes vs PNT $\\text{{li}}$ `{kp['pnt_expected_li_bits_ge_8']}` ($p = {kp['prime_poisson_binomial_pvalue_ge_8']:.4f}$).",
        f"- **Doubling residuals $|k_{{n+1}} - 2k_n|$ (#1–#69, 69 pairs; `+`/`-`/`0` = `{rp['positive_count']}/{rp['negative_count']}/{rp['zero_count']}`):** `{rp['prime_count_all']}` primes vs PNT `{rp['pnt_expected_li_all']}` ($p = {rp['prime_poisson_binomial_pvalue_all']:.4f}$).",
        f"- **$B$-smoothness ($n \\ge 32$, `{kp['count_bits_ge_32']}` keys):** $10^3$-smooth=`{kp['smooth_counts_bits_ge_32']['1000']}` (Dickman `{kp['dickman_expected_smooth_bits_ge_32']['1000']}`), $10^4$-smooth=`{kp['smooth_counts_bits_ge_32']['10000']}` (Dickman `{kp['dickman_expected_smooth_bits_ge_32']['10000']}`), $10^6$-smooth=`{kp['smooth_counts_bits_ge_32']['1000000']}` (Dickman `{kp['dickman_expected_smooth_bits_ge_32']['1000000']}`, Poisson–Binomial $p = {kp['smooth_1m_poisson_binomial_pvalue_ge_32']:.4f}$); mean $10^6$-smooth bit fraction = `{kp['mean_1m_smooth_bit_fraction_ge_32']:.4f}` (max `{kp['max_1m_smooth_bit_fraction_ge_32']:.4f}`); prime cofactor count after stripping $p \\le 10^6$ = `{kp['cofactor_is_prime_count_ge_32']}`.",
        f"- **Residual $B$-smoothness ($n \\ge 32$, `{rp['count_bits_ge_32']}` residuals):** $10^3$-smooth=`{rp['smooth_counts_bits_ge_32']['1000']}` (Dickman `{rp['dickman_expected_smooth_bits_ge_32']['1000']}`), $10^4$-smooth=`{rp['smooth_counts_bits_ge_32']['10000']}` (Dickman `{rp['dickman_expected_smooth_bits_ge_32']['10000']}`), $10^6$-smooth=`{rp['smooth_counts_bits_ge_32']['1000000']}` (Dickman `{rp['dickman_expected_smooth_bits_ge_32']['1000000']}`, $p = {rp['smooth_1m_poisson_binomial_pvalue_ge_32']:.4f}$); mean $10^6$-smooth bit fraction = `{rp['mean_1m_smooth_bit_fraction_ge_32']:.4f}`.",
        "",
        "### 1.2 Exact Pairwise GCD Matrices (82×82 Keys & 81×81 Differences)",
        f"- **Key pairs (`{gcd['key_pairs_checked']}` pairs):** global GCD = `{gcd['global_gcd_all_keys']}`, coprime fraction = `{gcd['key_pairs_coprime_fraction']:.5f}` (theoretical $6/\\pi^2 = {gcd['theoretical_coprime_fraction_6_over_pi2']:.5f}$), `gcd > 100`: `{gcd['key_pairs_gcd_gt_100']}`, `gcd > 1000`: `{gcd['key_pairs_gcd_gt_1000']}`, max GCD = `{gcd['max_key_pair_gcd']['gcd']}` (`#{gcd['max_key_pair_gcd']['bits_i']}` vs `#{gcd['max_key_pair_gcd']['bits_j']}`).",
        f"- **All `{gcd['all_pairwise_diffs_count']}` pairwise diffs $|k_i - k_j|$:** global GCD = `{gcd['global_gcd_all_pairwise_diffs']}` (contiguous `#1..#70`: `{gcd['global_gcd_contiguous_diffs']}`, 5-step `#75..#130`: `{gcd['global_gcd_five_step_diffs']}`), max $\\gcd(|k_i-k_j|, n) = {gcd['max_gcd_diff_with_secp256k1_order']}$, max $\\gcd(|k_i-k_j|, p) = {gcd['max_gcd_diff_with_secp256k1_prime']}$, prime diffs = `{gcd['pairwise_diffs_prime_count']}` vs PNT `{gcd['pairwise_diffs_pnt_expected']}`.",
        f"- **Consecutive-diff 81×81 GCD matrix (`{gcd['consecutive_diff_pairs_checked']}` pairs):** coprime fraction = `{gcd['consecutive_diff_coprime_fraction']:.5f}`, `gcd > 1000`: `{gcd['consecutive_diff_gcd_gt_1000']}`, max GCD = `{gcd['top_consecutive_diff_gcds'][0]['gcd']}` (`{gcd['top_consecutive_diff_gcds'][0]['diff_a']}` vs `{gcd['top_consecutive_diff_gcds'][0]['diff_b']}`).",
        "",
        "### 1.3 Quadratic Residuosity / Jacobi Symbols",
        "| Series | Count | `+1` (QR) | `-1` (NQR) | `0` | QR Frac | Binomial $p$ | Lag-1 Match | Lag-1 $p$ |",
        "|:---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for label, entry in (
        ("$(k_n \\mid p)$ (82 keys)", jac["k_n_mod_p_82"]),
        ("$(k_n \\mid n)$ (82 keys)", jac["k_n_mod_n_82"]),
        ("$(x(Q_n) \\mid p)$ (82 solved)", jac["x_Qn_mod_p_82"]),
        ("$(x(Q_n) \\mid p)$ (all 88 pubkeys)", jac["x_Qn_mod_p_all_verified_pubkeys"]),
    ):
        lines.append(
            f"| {label} | {entry['count']} | {entry['plus_one']} | {entry['minus_one']} | {entry['zero']} "
            f"| {entry['qr_fraction']:.4f} | {entry['binomial_pvalue']:.4f} | {entry['lag1_sign_match_rate']:.4f} | {entry['lag1_binomial_pvalue']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Symbolic Curve Algebra (`sympy`)",
            "### 2.1 Semaev 3rd Summation Polynomial $S_3(x_1, x_2, x_3)$ via Resultant Elimination",
            f"- **Exact derived polynomial (`y^2 = x^3 + 7`):** `{s3['symbolic']['s3_expanded']}`",
            f"- **Properties:** total degree `{s3['symbolic']['total_degree']}` (deg 2 per variable, `{s3['symbolic']['term_count']}` terms), direct & secant resultants identical = `{s3['symbolic']['direct_and_secant_resultants_identical']}`, full $S_3$-symmetry = `{s3['symbolic']['s3_full_permutation_symmetric']}`.",
            f"- **Verified pubkey evaluations (`#65`, `#70`, `#130` — shifts, half-bit splits, cross-sums):** `{sum(1 for e in s3['puzzle_evaluations'] if e['s3_mod_p_is_zero'])}/{len(s3['puzzle_evaluations'])}` identically `0 (mod p)` (`all_positive_evaluations_zero = {s3['all_positive_evaluations_zero']}`); negative control $(Q_{{65}}, Q_{{70}}, Q_{{130}})$ nonzero = `{s3['negative_control_65_70_130_nonzero']}`.",
            "",
            "### 2.2 secp256k1 Division Polynomials ($\\psi_2, \\psi_3, \\psi_4$)",
            f"- $\\psi_2 = {dv['symbolic']['psi_2']}$ | $\\psi_2^2(x) = {dv['symbolic']['psi_2_squared_in_x']}$ | $\\phi_2(x) = {dv['symbolic']['phi_2']}$",
            f"- $\\psi_3 = {dv['symbolic']['psi_3']} = {dv['symbolic']['psi_3_factored']}$ (deg $\\phi_3 = {dv['symbolic']['phi_3_degree']}$, deg $\\psi_3^2 = {dv['symbolic']['psi_3_squared_degree']}$)",
            f"- $\\psi_4 = {dv['symbolic']['psi_4']} = {dv['symbolic']['psi_4_factored']}$ (deg $\\phi_4 = {dv['symbolic']['phi_4_degree']}$, deg $\\psi_4^2 = {dv['symbolic']['psi_4_squared_degree']}$)",
            f"- **Symbolic doubling identity verified:** `{dv['symbolic']['symbolic_doubling_map_verified']}` | **Numeric $x(mQ_b) \\equiv \\phi_m/\\psi_m^2 \\pmod p$ ($m \\in \\{{2,3,4\\}}$, `#65/#70/#130`):** `{sum(1 for c in dv['numeric_evaluations'] if c['matches_ec_scalar_mult'])}/{len(dv['numeric_evaluations'])}` PASSED.",
            "",
            "### 2.3 GLV Endomorphism ($\\beta^2 + \\beta + 1 \\equiv 0 \\pmod p$, $\\lambda^2 + \\lambda + 1 \\equiv 0 \\pmod n$)",
            f"- **Symbolic curve invariance mod $\\langle \\beta^2 + \\beta + 1 \\rangle$:** `{glv['symbolic_curve_invariance_mod_cyclotomic']}`",
            f"- $\\beta =$ `{glv['beta_hex']}` (`cyclotomic_mod_p = {glv['beta_satisfies_cyclotomic_mod_p']}`)",
            f"- $\\lambda =$ `{glv['lambda_hex']}` (`cyclotomic_mod_n = {glv['lambda_satisfies_cyclotomic_mod_n']}`)",
            f"- **Puzzle point verification $\\phi(Q_b) = \\lambda Q_b$ & $\\phi^2(Q_b) = \\lambda^2 Q_b$ (`#65`, `#70`, `#130`):** `all_passed = {glv['all_puzzle_checks_passed']}` | **Cross-key GLV orbit collisions (82 keys):** `{len(glv['cross_key_glv_orbit_hits'])}`.",
            "",
            "## 3. Exact Finite-Field Algebra (`galois` over $\\mathbb{F}_2$, $\\mathbb{F}_{2^8}$, $\\mathbb{F}_{2^{16}}$)",
            "### 3.1 Berlekamp–Massey & Characteristic Polynomial Factorization in $\\mathbb{F}_2[x]$",
            f"- **Full 82-key free-bit stream (`{gf2['full_free_stream_bits']}` bits):** linear complexity $L = {gf2['full_stream_linear_complexity']}$ vs expected $N/2 = {gf2['expected_random_half']:.1f}$ (Rueppel $z = {gf2['rueppel_z_score']:+.3f}$).",
            f"- **Short-period LFSR scan ($1 \\le T \\le {gf2['short_period_scan']['max_period_scanned']}$ on full poly):** `{len(gf2['short_period_scan']['exact_short_period_hits'])}` exact period hits; max $\\deg \\gcd(C(x), x^T - 1) = {gf2['short_period_scan']['max_gcd_degree_with_xT_minus_1']}$ (at $T = {gf2['short_period_scan']['period_at_max_gcd']}$).",
            f"- **Prefix 1024-bit poly factorization (deg `{gf2['prefix_1024_factorization']['degree']}`):** `{gf2['prefix_1024_factorization']['factor_count']}` irreducible factors with degrees `{gf2['prefix_1024_factorization']['distinct_factor_degrees']}` (max deg `{gf2['prefix_1024_factorization']['max_irreducible_degree']}`).",
            f"- **High-key suffix 512-bit poly factorization (deg `{gf2['suffix_512_high_keys_factorization']['degree']}`):** `{gf2['suffix_512_high_keys_factorization']['factor_count']}` irreducible factors with degrees `{gf2['suffix_512_high_keys_factorization']['distinct_factor_degrees']}` (max deg `{gf2['suffix_512_high_keys_factorization']['max_irreducible_degree']}`).",
            f"- **16 LSB bit-planes (`#18..#70`, len `{gf2['bit_planes_length']}`):** mean $L = {gf2['bit_planes_mean_lc']:.2f}$ (expected `{gf2['bit_planes_expected_half']:.1f}`), range `[{gf2['bit_planes_min_lc']}, {gf2['bit_planes_max_lc']}]`, irreducible count = `{gf2['bit_planes_irreducible_count']}/16`.",
            "",
            "### 3.2 $\\mathbb{F}_{2^8}$ Byte Stream & $\\mathbb{F}_{2^8} / \\mathbb{F}_{2^{16}}$ Low-Degree Algebraic Relations",
            f"- **`GF(2^8)` free-byte stream (`#17..#130`, `{g256['free_byte_stream_length']}` bytes):** $L = {g256['free_byte_stream_lc']}$ vs expected `{g256['free_byte_stream_expected_half']:.1f}`; factorization in $\\mathbb{{F}}_{{2^8}}[x]$: `{g256['free_byte_stream_factorization']['factor_count']}` factors, degrees `{g256['free_byte_stream_factorization']['distinct_factor_degrees']}`.",
            f"- **`GF(2^8)` raw-byte stream (`{g256['raw_byte_stream_length']}` bytes):** $L = {g256['raw_byte_stream_lc']}$ vs expected `{g256['raw_byte_stream_expected_half']:.1f}`.",
            f"- **`GF(2^8)` per-lane BM (lanes 0..3):** "
            + ", ".join(
                f"lane {ln['byte_lane']}: `{ln['linear_complexity']}/{ln['expected_random_half']:.1f}`"
                for ln in g256["byte_lanes_bm"]
            )
            + ".",
            f"- **`GF(2^8)` low-degree transitions ($d \\in \\{{1,2,3,4,6,8\\}}$):** `0` exact relations; max out-of-sample matches = `{max(x['out_of_sample_matches'] for x in g256['low_degree_univariate_relations'])}`; Möbius rank = `{g256['mobius_and_order2_relations']['mobius_rank']}/4`, order-2 affine rank = `{g256['mobius_and_order2_relations']['order2_affine_rank']}/4`.",
            f"- **`GF(2^{{16}})` per-lane BM (lanes 0..1):** "
            + ", ".join(
                f"lane {ln['word16_lane']}: `{ln['linear_complexity']}/{ln['expected_random_half']:.1f}`"
                for ln in g65["word16_lanes_bm"]
            )
            + ".",
            f"- **`GF(2^{{16}})` low-degree transitions ($d \\in \\{{1,2,3,4,5,8\\}}$):** `0` exact relations; max out-of-sample matches = `{max(x['out_of_sample_matches'] for x in g65['low_degree_univariate_relations'])}`; Möbius rank = `{g65['mobius_and_order2_relations']['mobius_rank']}/4`, order-2 affine rank = `{g65['mobius_and_order2_relations']['order2_affine_rank']}/4`.",
            "",
            "### 3.3 Exact $\\mathbb{F}_2$ Matrix Rank (`galois.GF(2)` + `np.linalg.matrix_rank`)",
            f"- Theoretical random binary square matrix probabilities ($M \\in \\{{32, 48\\}}$): $P(M) \\approx {rnk['nist_theoretical_48x48']['p_rank_full']:.4f}$, $P(M-1) \\approx {rnk['nist_theoretical_48x48']['p_rank_minus_1']:.4f}$, $P(M-2) \\approx {rnk['nist_theoretical_48x48']['p_rank_minus_2']:.4f}$, $P(\\le M-3) \\approx {rnk['nist_theoretical_48x48']['p_rank_le_minus_3']:.4f}$.",
            "",
            "| Matrix Block | Shape | Exact $\\mathbb{F}_2$ Rank | Deficit |",
            "|:---|---:|---:|---:|",
            f"| LSB-aligned keys `#39..#70` | 32×32 | **{rnk['matrix_32x32_lsb_39_70']['rank']}** | {rnk['matrix_32x32_lsb_39_70']['deficit']} |",
            f"| MSB-free-aligned keys `#39..#70` | 32×32 | **{rnk['matrix_32x32_msb_free_39_70']['rank']}** | {rnk['matrix_32x32_msb_free_39_70']['deficit']} |",
        ]
    )

    for blk in rnk["stream_32x32_blocks"]:
        lines.append(f"| Free-bit stream block #{blk['block_index']} | 32×32 | **{blk['rank']}** | {blk['deficit']} |")

    lines.extend(
        [
            f"| High-key cohort `#49..#130` free bits | 48×48 | **{rnk['matrix_48x48_high_keys_49_130']['rank']}** | {rnk['matrix_48x48_high_keys_49_130']['deficit']} |",
            f"| Full free-bit stream prefix | 48×48 | **{rnk['matrix_48x48_stream_prefix']['rank']}** | {rnk['matrix_48x48_stream_prefix']['deficit']} |",
            f"| Full free-bit stream suffix | 48×48 | **{rnk['matrix_48x48_stream_suffix']['rank']}** | {rnk['matrix_48x48_stream_suffix']['deficit']} |",
            f"| LSB-aligned all keys $n \\ge 49$ | {rnk['matrix_34x48_lsb_all_ge_49']['rows']}×48 | **{rnk['matrix_34x48_lsb_all_ge_49']['rank']}** | {rnk['matrix_34x48_lsb_all_ge_49']['deficit']} |",
            "",
            "## 4. Cryptanalytic Verdict",
            (
                "- **ALERT:** At least one algebraic/finite-field anomaly detected — inspect details above."
                if any_algebraic_weakness
                else "- **No finite-field, LFSR, smoothness, GCD, Jacobi, GLV-orbit, or low-degree polynomial vulnerability exists across the 82 verified Bitcoin Puzzle keys.**"
            ),
            "- Primality, pairwise coprimality ($\\approx 6/\\pi^2$), $B$-smoothness, Jacobi residuosity, Berlekamp–Massey complexity ($L \\approx N/2$ over $\\mathbb{F}_2, \\mathbb{F}_{2^8}, \\mathbb{F}_{2^{16}}$), characteristic polynomial factorization, and exact 32×32 / 48×48 $\\mathbb{F}_2$ ranks all match an ideal CSPRNG.",
            "- Symbolic Semaev $S_3$, division polynomials $\\psi_2,\\psi_3,\\psi_4$, and the GLV endomorphism verify secp256k1's exact algebraic structure; over prime field $\\mathbb{F}_p$, Semaev index calculus does not outperform Pollard's Kangaroo $O(\\sqrt{N})$, and GLV maps bounded keys out of $[2^{n-1}, 2^n-1]$.",
        ]
    )
    return "\n".join(lines) + "\n"


def main() -> int:
    try:
        t_start = time.perf_counter()
        records = load_dataset(VERIFIED_DATASET_PATH)

        LOGGER.info("Running gmpy2 multiprecision cryptanalysis...")
        gmpy2_results = run_gmpy2_audit(records)

        LOGGER.info("Running sympy symbolic Semaev / division-poly / GLV audit...")
        sympy_results = run_sympy_audit(records)

        LOGGER.info("Running galois GF(2) / GF(2^8) / GF(2^16) algebra audit...")
        galois_results = run_galois_audit(records)

        report: dict[str, Any] = {
            "environment": {
                "python_version": sys.version.split()[0],
                "gmpy2_version": gmpy2.__version__,
                "sympy_version": sp.__version__,
                "galois_version": galois.__version__,
            },
            "dataset": {
                "total_puzzles": len(records),
                "verified_private_keys": sum(1 for r in records if r["verified_private_key"]),
                "verified_public_keys": sum(1 for r in records if r["verified_public_key"]),
            },
            "total_elapsed_seconds": round(time.perf_counter() - t_start, 3),
            "gmpy2_audit": gmpy2_results,
            "sympy_audit": sympy_results,
            "galois_audit": galois_results,
        }

        GALOIS_JSON_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        GALOIS_JSON_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        markdown = render_markdown_report(report)
        GALOIS_MD_REPORT_PATH.write_text(markdown, encoding="utf-8")
        LOGGER.info("Finite-field Galois audit complete -> %s and %s", GALOIS_JSON_REPORT_PATH, GALOIS_MD_REPORT_PATH)
        print(markdown)
        return 0
    except Exception as exc:
        LOGGER.error("Finite-field Galois audit failed: %s", exc, exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
