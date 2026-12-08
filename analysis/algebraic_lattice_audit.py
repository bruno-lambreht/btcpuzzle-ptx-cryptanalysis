from __future__ import annotations

import hashlib
import math
import random
from decimal import Decimal, localcontext
from typing import Any

from scipy import stats

LLL_DELTA = Decimal("0.99")
LLL_DECIMAL_PRECISION = 90
LLL_MONTE_CARLO_TRIALS = 20
LLL_RNG_SEED = 20150115
LLL_ANOMALY_RATIO_THRESHOLD = 0.25
SMALL_PRIMES = (2, 3, 5, 7, 11, 13, 17)
RTX_4070_KANGAROO_GOPS = 2.2
RTX_4070_P2PKH_GKEYS = 0.6
KANGAROO_SOTA_CONSTANT = 1.36
SECONDS_PER_YEAR = 365.25 * 24.0 * 3600.0
FIVE_STEP_START_BITS = 75
FIVE_STEP_STRIDE = 5


def _dot_decimal(vec_a: list[Decimal], vec_b: list[Decimal]) -> Decimal:
    return sum((a * b for a, b in zip(vec_a, vec_b)), Decimal(0))


def _gram_schmidt_decimal(basis: list[list[int]]) -> tuple[list[list[Decimal]], list[list[Decimal]], list[Decimal]]:
    """High-precision Decimal Gram-Schmidt avoids 53-bit float cancellation on 130-bit lattice keys."""
    dim = len(basis)
    ortho: list[list[Decimal]] = []
    mu: list[list[Decimal]] = [[Decimal(0)] * dim for _ in range(dim)]
    norm_sq: list[Decimal] = [Decimal(0)] * dim

    for i in range(dim):
        vec = [Decimal(x) for x in basis[i]]
        for j in range(i):
            mu[i][j] = _dot_decimal(vec, ortho[j]) / norm_sq[j] if norm_sq[j] > 0 else Decimal(0)
            vec = [v - mu[i][j] * o for v, o in zip(vec, ortho[j])]
        ortho.append(vec)
        norm_sq[i] = _dot_decimal(vec, vec)
    return ortho, mu, norm_sq


def lll_reduce(basis_input: list[list[int]], delta: Decimal = LLL_DELTA) -> list[list[int]]:
    """300-bit-precision LLL reduction preserving exact integer lattice vectors."""
    basis = [row[:] for row in basis_input]
    dim = len(basis)
    half = Decimal("0.5")
    with localcontext() as ctx:
        ctx.prec = LLL_DECIMAL_PRECISION
        ortho, mu, norm_sq = _gram_schmidt_decimal(basis)
        k = 1
        while k < dim:
            for j in range(k - 1, -1, -1):
                if abs(mu[k][j]) > half:
                    q = int(mu[k][j].to_integral_value())
                    if q != 0:
                        basis[k] = [bk - q * bj for bk, bj in zip(basis[k], basis[j])]
                        ortho, mu, norm_sq = _gram_schmidt_decimal(basis)
            lhs = norm_sq[k]
            rhs = (delta - mu[k][k - 1] * mu[k][k - 1]) * norm_sq[k - 1]
            if lhs >= rhs:
                k += 1
            else:
                basis[k], basis[k - 1] = basis[k - 1], basis[k]
                ortho, mu, norm_sq = _gram_schmidt_decimal(basis)
                k = max(k - 1, 1)
    return basis


def _vector_norm(vec: list[int]) -> float:
    return math.sqrt(sum(x * x for x in vec))


def _gaussian_heuristic_norm(dim: int, log_det: float) -> float:
    # Expected shortest vector length in a random lattice of dimension d and determinant det(L)
    return math.sqrt(dim / (2.0 * math.pi * math.e)) * math.exp(log_det / dim)


def _build_balanced_relation_lattice(values: list[int], weight_bits: int) -> list[list[int]]:
    """Builds a balanced integer-relation lattice for weighted values without unused modulus inflation."""
    dim = len(values)
    weight = 1 << weight_bits
    basis: list[list[int]] = []
    for idx, val in enumerate(values):
        row = [0] * (dim + 1)
        row[idx] = 1
        row[dim] = val * weight
        basis.append(row)
    return basis


def _shortest_lll_norm(basis: list[list[int]]) -> float:
    reduced = lll_reduce(basis)
    return min(_vector_norm(vec) for vec in reduced)


def audit_linear_relations_lll(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Tests for hidden small linear relations calibrated against random uniform keys in identical bit ranges."""
    rng = random.Random(LLL_RNG_SEED)

    by_bits = {
        r["bits"]: int(r["private_key_hex"], 16)
        for r in records
        if r["verified_private_key"] and r["private_key_hex"] is not None
    }

    # Test 1: Integer relation search on scaled normalized positions u_n for #59..#70 (dim 12)
    scale_bits = 64
    scale_factor = 1 << scale_bits
    window_bits = list(range(59, 71))
    scaled_u = [
        ((by_bits[b] - (1 << (b - 1))) * scale_factor + (1 << (b - 2))) // (1 << (b - 1))
        for b in window_bits
    ]
    dim_rel = len(scaled_u)
    reduced_rel = lll_reduce(_build_balanced_relation_lattice(scaled_u, weight_bits=0))
    shortest_rel_norm = min(_vector_norm(v) for v in reduced_rel)
    with localcontext() as ctx:
        ctx.prec = LLL_DECIMAL_PRECISION
        _, _, norm_sq_rel = _gram_schmidt_decimal(reduced_rel)
    log_det_rel = 0.5 * sum(math.log(float(ns)) for ns in norm_sq_rel if ns > 0)
    gh_rel = _gaussian_heuristic_norm(dim_rel, log_det_rel)
    rel_ratio = shortest_rel_norm / gh_rel

    # Test 2: Exact integer relation search on the 5-step cohort (#75..#130) aligned to 130-bit scale,
    # calibrated empirically against uniform random keys in the exact same bit ranges [2^(b-1), 2^b - 1].
    five_step_bits = [b for b in range(75, 131, 5) if b in by_bits]
    max_bit = max(five_step_bits)
    aligned_five_keys = [by_bits[b] << (max_bit - b) for b in five_step_bits]
    observed_five_norm = _shortest_lll_norm(_build_balanced_relation_lattice(aligned_five_keys, weight_bits=0))

    null_norms: list[float] = []
    for _ in range(LLL_MONTE_CARLO_TRIALS):
        synthetic_aligned = [
            ((1 << (b - 1)) + rng.randrange(0, 1 << (b - 1))) << (max_bit - b)
            for b in five_step_bits
        ]
        null_norms.append(_shortest_lll_norm(_build_balanced_relation_lattice(synthetic_aligned, weight_bits=0)))

    null_mean = sum(null_norms) / len(null_norms)
    null_min = min(null_norms)
    empirical_ratio = observed_five_norm / null_mean
    empirical_pvalue = (sum(1 for x in null_norms if x <= observed_five_norm) + 1) / (LLL_MONTE_CARLO_TRIALS + 1)

    return {
        "normalized_relation_59_70": {
            "dimension": dim_rel,
            "shortest_vector_norm": shortest_rel_norm,
            "gaussian_heuristic": gh_rel,
            "ratio_to_gaussian_heuristic": rel_ratio,
            "anomalous_short_relation": bool(rel_ratio < LLL_ANOMALY_RATIO_THRESHOLD),
        },
        "aligned_relation_five_step_75_130": {
            "dimension": len(five_step_bits),
            "shortest_vector_norm": observed_five_norm,
            "null_monte_carlo_mean": null_mean,
            "null_monte_carlo_min": null_min,
            "ratio_to_null_mean": empirical_ratio,
            "empirical_pvalue": empirical_pvalue,
            "anomalous_short_relation": bool(empirical_ratio < LLL_ANOMALY_RATIO_THRESHOLD),
        },
    }


def audit_algebraic_and_prime_properties(records: list[dict[str, Any]]) -> dict[str, Any]:
    verified = sorted(
        [r for r in records if r["verified_private_key"] and r["private_key_hex"] is not None],
        key=lambda item: item["bits"],
    )
    high_keys = [(r["bits"], int(r["private_key_hex"], 16)) for r in verified if r["bits"] >= 8]
    sample_count = len(high_keys)

    prime_divisibility: dict[str, Any] = {}
    for prime in SMALL_PRIMES:
        observed = sum(1 for _, key_int in high_keys if key_int % prime == 0)
        p_val = float(stats.binomtest(observed, sample_count, p=1.0 / prime).pvalue)
        prime_divisibility[str(prime)] = {
            "observed": observed,
            "expected": round(sample_count / prime, 2),
            "pvalue": round(p_val, 4),
        }

    # Check pairwise GCD between adjacent contiguous keys (#8..#70)
    by_bits = {b: k for b, k in high_keys}
    large_gcds: list[dict[str, Any]] = []
    for b in range(8, 70):
        if b in by_bits and (b + 1) in by_bits:
            g = math.gcd(by_bits[b], by_bits[b + 1])
            if g > 100:
                large_gcds.append({"pair": [b, b + 1], "gcd": g})

    # Trivial naive hash/derivation sanity check (verifies keys aren't naive SHA256(str(n)) masked)
    naive_matches = 0
    for b, key_int in high_keys:
        digest = int.from_bytes(hashlib.sha256(str(b).encode()).digest(), "big")
        masked = (digest & ((1 << (b - 1)) - 1)) | (1 << (b - 1))
        if masked == key_int:
            naive_matches += 1

    return {
        "sample_count": sample_count,
        "small_prime_divisibility": prime_divisibility,
        "adjacent_gcds_gt_100": large_gcds,
        "naive_sha256_index_matches": naive_matches,
    }


def audit_five_step_exposure_and_cost(records: list[dict[str, Any]]) -> dict[str, Any]:
    exposed_above_70 = [r["bits"] for r in records if r["bits"] > 70 and r["verified_public_key"]]
    expected_five_step = list(range(FIVE_STEP_START_BITS, 161, FIVE_STEP_STRIDE))
    exact_match = exposed_above_70 == expected_five_step

    milestones = [30, 40, 50, 65, 70, 71, 75, 80, 90, 100, 110, 120, 130, 135, 140, 145, 150, 160]
    by_bits = {r["bits"]: r for r in records}
    cost_table: list[dict[str, Any]] = []

    for bits in milestones:
        rec = by_bits[bits]
        keyspace = 1 << (bits - 1)
        has_pubkey = rec["verified_public_key"]
        bf_expected_ops = keyspace / 2.0
        bf_seconds_4070 = bf_expected_ops / (RTX_4070_P2PKH_GKEYS * 1e9)
        kangaroo_expected_ops = KANGAROO_SOTA_CONSTANT * math.sqrt(keyspace)
        kangaroo_seconds_4070 = kangaroo_expected_ops / (RTX_4070_KANGAROO_GOPS * 1e9)

        cost_table.append(
            {
                "bits": bits,
                "solved": rec["solved"],
                "pubkey_exposed": has_pubkey,
                "range_width_log2": bits - 1,
                "bruteforce_ops_log2": bits - 2,
                "kangaroo_ops_log2": round(math.log2(kangaroo_expected_ops), 2),
                "rtx4070_bruteforce_years": bf_seconds_4070 / SECONDS_PER_YEAR,
                "rtx4070_kangaroo_seconds": kangaroo_seconds_4070 if has_pubkey else None,
                "rtx4070_kangaroo_years": (kangaroo_seconds_4070 / SECONDS_PER_YEAR) if has_pubkey else None,
            }
        )

    return {
        "exposed_pubkeys_above_70": exposed_above_70,
        "matches_exact_five_step_rule": exact_match,
        "five_step_kangaroo_multiplier": math.sqrt(1 << FIVE_STEP_STRIDE),
        "rtx4070_assumptions": {
            "kangaroo_gops": RTX_4070_KANGAROO_GOPS,
            "p2pkh_gkeys": RTX_4070_P2PKH_GKEYS,
            "kangaroo_constant_c": KANGAROO_SOTA_CONSTANT,
        },
        "cost_table": cost_table,
    }
