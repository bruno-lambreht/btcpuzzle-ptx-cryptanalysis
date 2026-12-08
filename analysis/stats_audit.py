from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import stats

CONTINUOUS_MIN_BITS = 8
MAX_AUTOCORR_LAG = 10
DECILE_BIN_COUNT = 10
QUARTILE_BIN_COUNT = 4
SIGNIFICANCE_ALPHA = 0.05
BIT_OFFSET_WINDOW = 24
FIVE_STEP_START_BITS = 75
FIVE_STEP_STRIDE = 5


def _extract_verified_key_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [r for r in records if r["verified_private_key"] and r["private_key_hex"] is not None]


def audit_uniformity(records: list[dict[str, Any]], min_bits: int = CONTINUOUS_MIN_BITS) -> dict[str, Any]:
    subset = [r for r in _extract_verified_key_records(records) if r["bits"] >= min_bits]
    positions = np.array([r["normalized_position"] for r in subset], dtype=np.float64)
    sample_size = len(positions)

    ks_stat, ks_p = stats.kstest(positions, "uniform", args=(0.0, 1.0))
    cvm_result = stats.cramervonmises(positions, "uniform", args=(0.0, 1.0))

    decile_counts, _ = np.histogram(positions, bins=DECILE_BIN_COUNT, range=(0.0, 1.0))
    chi2_decile_stat, chi2_decile_p = stats.chisquare(decile_counts)

    quartile_counts, _ = np.histogram(positions, bins=QUARTILE_BIN_COUNT, range=(0.0, 1.0))
    chi2_quartile_stat, chi2_quartile_p = stats.chisquare(quartile_counts)

    return {
        "min_bits": min_bits,
        "sample_size": sample_size,
        "mean": float(np.mean(positions)),
        "expected_mean": 0.5,
        "variance": float(np.var(positions, ddof=1)),
        "expected_variance": 1.0 / 12.0,
        "skewness": float(stats.skew(positions)),
        "excess_kurtosis": float(stats.kurtosis(positions)),
        "expected_excess_kurtosis": -1.2,
        "ks_statistic": float(ks_stat),
        "ks_pvalue": float(ks_p),
        "cvm_statistic": float(cvm_result.statistic),
        "cvm_pvalue": float(cvm_result.pvalue),
        "chi2_deciles_counts": decile_counts.tolist(),
        "chi2_deciles_stat": float(chi2_decile_stat),
        "chi2_deciles_pvalue": float(chi2_decile_p),
        "chi2_quartiles_counts": quartile_counts.tolist(),
        "chi2_quartiles_stat": float(chi2_quartile_stat),
        "chi2_quartiles_pvalue": float(chi2_quartile_p),
        "verdict_uniform": bool(ks_p >= SIGNIFICANCE_ALPHA and cvm_result.pvalue >= SIGNIFICANCE_ALPHA),
    }


def audit_five_step_cohort_comparison(records: list[dict[str, Any]]) -> dict[str, Any]:
    verified = _extract_verified_key_records(records)
    contiguous = np.array(
        [r["normalized_position"] for r in verified if CONTINUOUS_MIN_BITS <= r["bits"] <= 70],
        dtype=np.float64,
    )
    five_step = np.array(
        [
            r["normalized_position"]
            for r in verified
            if r["bits"] >= FIVE_STEP_START_BITS and r["bits"] % FIVE_STEP_STRIDE == 0
        ],
        dtype=np.float64,
    )

    ks_stat, ks_p = stats.ks_2samp(contiguous, five_step)
    mw_stat, mw_p = stats.mannwhitneyu(contiguous, five_step, alternative="two-sided")

    return {
        "contiguous_count": int(len(contiguous)),
        "contiguous_mean": float(np.mean(contiguous)),
        "five_step_count": int(len(five_step)),
        "five_step_mean": float(np.mean(five_step)),
        "ks_2samp_stat": float(ks_stat),
        "ks_2samp_pvalue": float(ks_p),
        "mannwhitney_u": float(mw_stat),
        "mannwhitney_pvalue": float(mw_p),
        "distinguishable": bool(ks_p < SIGNIFICANCE_ALPHA or mw_p < SIGNIFICANCE_ALPHA),
    }


def audit_sequence_dependence(records: list[dict[str, Any]]) -> dict[str, Any]:
    contiguous = sorted(
        [r for r in _extract_verified_key_records(records) if CONTINUOUS_MIN_BITS <= r["bits"] <= 70],
        key=lambda item: item["bits"],
    )
    series = np.array([r["normalized_position"] for r in contiguous], dtype=np.float64)
    n = len(series)
    centered = series - np.mean(series)
    denom = float(np.dot(centered, centered))

    autocorrelations: dict[int, float] = {}
    ljung_box_q = 0.0
    for lag in range(1, MAX_AUTOCORR_LAG + 1):
        r_lag = float(np.dot(centered[:-lag], centered[lag:]) / denom) if denom > 0 else 0.0
        autocorrelations[lag] = r_lag
        ljung_box_q += (r_lag * r_lag) / (n - lag)
    ljung_box_q *= n * (n + 2)
    ljung_box_p = float(stats.chi2.sf(ljung_box_q, df=MAX_AUTOCORR_LAG))

    # Wald-Wolfowitz runs test around theoretical median 0.5
    signs = series >= 0.5
    n_pos = int(np.sum(signs))
    n_neg = n - n_pos
    runs = 1 + int(np.sum(signs[1:] != signs[:-1]))
    expected_runs = 1.0 + (2.0 * n_pos * n_neg) / n
    var_runs = (2.0 * n_pos * n_neg * (2.0 * n_pos * n_neg - n)) / (n * n * (n - 1))
    runs_z = (runs - expected_runs) / math.sqrt(var_runs) if var_runs > 0 else 0.0
    runs_p = float(2.0 * stats.norm.sf(abs(runs_z)))

    # Spectral Fisher g-test on periodogram of centered series (exclude DC and even-N Nyquist bin)
    nyquist_stop = (n - 1) // 2 + 1
    fft_power = np.abs(np.fft.rfft(centered)[1:nyquist_stop]) ** 2
    fisher_g = float(np.max(fft_power) / np.sum(fft_power)) if np.sum(fft_power) > 0 else 0.0
    freq_count = len(fft_power)
    # Approximate Fisher g upper-tail p-value (exact first term Bonferroni bound)
    fisher_p_approx = min(1.0, float(freq_count * ((1.0 - fisher_g) ** (freq_count - 1))))

    bartlett_bound = 1.96 / math.sqrt(n)
    max_abs_autocorr = max(abs(v) for v in autocorrelations.values())

    return {
        "series_length": n,
        "bartlett_95_bound": bartlett_bound,
        "max_abs_autocorr": max_abs_autocorr,
        "autocorrelations": autocorrelations,
        "ljung_box_q": ljung_box_q,
        "ljung_box_pvalue": ljung_box_p,
        "runs_observed": runs,
        "runs_expected": expected_runs,
        "runs_z": runs_z,
        "runs_pvalue": runs_p,
        "spectral_fisher_g": fisher_g,
        "spectral_fisher_p_upper": fisher_p_approx,
    }


def audit_bit_level_structure(records: list[dict[str, Any]]) -> dict[str, Any]:
    verified = sorted(_extract_verified_key_records(records), key=lambda item: item["bits"])

    total_free_bits = 0
    total_ones = 0
    transitions = 0
    transition_opportunities = 0

    msb_offset_ones = [0] * BIT_OFFSET_WINDOW
    msb_offset_counts = [0] * BIT_OFFSET_WINDOW
    lsb_offset_ones = [0] * BIT_OFFSET_WINDOW
    lsb_offset_counts = [0] * BIT_OFFSET_WINDOW

    extreme_hamming_keys: list[dict[str, Any]] = []
    hamming_z_squared_sum = 0.0
    hamming_eligible_count = 0

    for rec in verified:
        bits = rec["bits"]
        free_bit_count = bits - 1
        if free_bit_count <= 0:
            continue
        key_int = int(rec["private_key_hex"], 16)
        free_mask = (1 << free_bit_count) - 1
        free_val = key_int & free_mask
        ones = free_val.bit_count()

        total_free_bits += free_bit_count
        total_ones += ones

        if free_bit_count >= 2:
            # Count adjacent bit transitions strictly within free bits
            xor_adj = (free_val ^ (free_val >> 1)) & ((1 << (free_bit_count - 1)) - 1)
            transitions += xor_adj.bit_count()
            transition_opportunities += free_bit_count - 1

        if free_bit_count >= CONTINUOUS_MIN_BITS:
            expected = free_bit_count / 2.0
            std_dev = math.sqrt(free_bit_count) / 2.0
            z_score = (ones - expected) / std_dev
            hamming_z_squared_sum += z_score * z_score
            hamming_eligible_count += 1
            if abs(z_score) >= 2.5:
                extreme_hamming_keys.append(
                    {"bits": bits, "ones": ones, "free_bits": free_bit_count, "z_score": round(z_score, 3)}
                )

        for offset in range(1, min(BIT_OFFSET_WINDOW, free_bit_count) + 1):
            bit_from_msb = (key_int >> (bits - 1 - offset)) & 1
            msb_offset_ones[offset - 1] += bit_from_msb
            msb_offset_counts[offset - 1] += 1

        for bit_idx in range(min(BIT_OFFSET_WINDOW, free_bit_count)):
            bit_from_lsb = (key_int >> bit_idx) & 1
            lsb_offset_ones[bit_idx] += bit_from_lsb
            lsb_offset_counts[bit_idx] += 1

    monobit_p = float(stats.binomtest(total_ones, total_free_bits, p=0.5).pvalue)
    transition_p = float(stats.binomtest(transitions, transition_opportunities, p=0.5).pvalue)
    hamming_agg_p = float(stats.chi2.sf(hamming_z_squared_sum, df=hamming_eligible_count))

    msb_pvalues = [
        float(stats.binomtest(msb_offset_ones[i], msb_offset_counts[i], p=0.5).pvalue)
        for i in range(BIT_OFFSET_WINDOW)
        if msb_offset_counts[i] > 0
    ]
    lsb_pvalues = [
        float(stats.binomtest(lsb_offset_ones[i], lsb_offset_counts[i], p=0.5).pvalue)
        for i in range(BIT_OFFSET_WINDOW)
        if lsb_offset_counts[i] > 0
    ]

    # Cross-puzzle overlap test on contiguous #2..#70 (detects shared/masked seed or shift reuse)
    by_bits = {rec["bits"]: int(rec["private_key_hex"], 16) for rec in verified}
    lsb_match_bits = 0
    lsb_total_bits = 0
    shift_match_bits = 0
    shift_total_bits = 0

    for n in range(2, 70):
        if n not in by_bits or (n + 1) not in by_bits:
            continue
        free_len = n - 1
        mask = (1 << free_len) - 1
        k_curr = by_bits[n] & mask
        k_next_lsb = by_bits[n + 1] & mask
        k_next_shift = (by_bits[n + 1] >> 1) & mask

        lsb_match_bits += free_len - (k_curr ^ k_next_lsb).bit_count()
        lsb_total_bits += free_len
        shift_match_bits += free_len - (k_curr ^ k_next_shift).bit_count()
        shift_total_bits += free_len

    lsb_overlap_p = float(stats.binomtest(lsb_match_bits, lsb_total_bits, p=0.5).pvalue)
    shift_overlap_p = float(stats.binomtest(shift_match_bits, shift_total_bits, p=0.5).pvalue)

    msb_min_idx = int(np.argmin(msb_pvalues))
    lsb_min_idx = int(np.argmin(lsb_pvalues))
    bonferroni_threshold = SIGNIFICANCE_ALPHA / BIT_OFFSET_WINDOW
    return {
        "total_free_bits": total_free_bits,
        "total_ones": total_ones,
        "ones_fraction": total_ones / total_free_bits,
        "monobit_pvalue": monobit_p,
        "transitions_observed": transitions,
        "transitions_total": transition_opportunities,
        "transitions_fraction": transitions / transition_opportunities,
        "transitions_pvalue": transition_p,
        "hamming_chi2_stat": hamming_z_squared_sum,
        "hamming_chi2_df": hamming_eligible_count,
        "hamming_chi2_pvalue": hamming_agg_p,
        "extreme_hamming_keys_z_ge_2_5": extreme_hamming_keys,
        "msb_offset_min_pvalue": msb_pvalues[msb_min_idx],
        "msb_offset_min_detail": {
            "offset_below_msb": msb_min_idx + 1,
            "ones": msb_offset_ones[msb_min_idx],
            "total": msb_offset_counts[msb_min_idx],
        },
        "msb_offset_bonferroni_significant": msb_pvalues[msb_min_idx] < bonferroni_threshold,
        "lsb_offset_min_pvalue": lsb_pvalues[lsb_min_idx],
        "lsb_offset_min_detail": {
            "bit_from_lsb": lsb_min_idx,
            "ones": lsb_offset_ones[lsb_min_idx],
            "total": lsb_offset_counts[lsb_min_idx],
        },
        "lsb_offset_bonferroni_significant": lsb_pvalues[lsb_min_idx] < bonferroni_threshold,
        "bonferroni_threshold": bonferroni_threshold,
        "cross_puzzle_lsb_match_rate": lsb_match_bits / lsb_total_bits,
        "cross_puzzle_lsb_pvalue": lsb_overlap_p,
        "cross_puzzle_shift1_match_rate": shift_match_bits / shift_total_bits,
        "cross_puzzle_shift1_pvalue": shift_overlap_p,
    }
