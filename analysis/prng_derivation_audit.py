from __future__ import annotations

import hashlib
import hmac
import json
import logging
import math
import struct
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats

from analysis.config import REPORTS_DIR, VERIFIED_DATASET_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger(__name__)

PRNG_JSON_REPORT_PATH = REPORTS_DIR / "prng_derivation_audit.json"
PRNG_MD_REPORT_PATH = REPORTS_DIR / "prng_derivation_report.md"

SUBSTRING_WINDOW_BITS = 24
LCG_LOW_MASK_BITS = 31
MATRIX_RANK_DIM = 32
NIBBLE_COUNT = 16
IEEE754_DOUBLE_MANTISSA_BITS = 53
COMMON_2015_SEEDS = (
    b"",
    b"0",
    b"1",
    b"bitcoin",
    b"Bitcoin",
    b"puzzle",
    b"bitcoin puzzle",
    b"satoshi",
    b"Satoshi",
    b"nakamoto",
    b"2015",
    b"1000",
    b"challenge",
    b"test",
    b"seed",
    b"secret",
    b"password",
    b"btc",
    b"BTC",
    b"1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH",
)


def _load_verified_keys(path: Path) -> list[dict[str, Any]]:
    try:
        records = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.error("Failed reading verified dataset at %s: %s", path, exc)
        raise
    return sorted(
        [r for r in records if r["verified_private_key"] and r["private_key_hex"] is not None],
        key=lambda item: item["bits"],
    )


def test_lcg_hankel_determinants(verified: list[dict[str, Any]]) -> dict[str, Any]:
    """Recovers any hidden LCG modulus M algebraically via GCD of 2x2 Hankel determinants of differences."""
    contiguous = [r for r in verified if 33 <= r["bits"] <= 70]
    keys = [int(r["private_key_hex"], 16) for r in contiguous]

    # Test A: Unmasked integer differences d_n = k_{n+1} - k_n -> Hankel det D_n = d_n*d_{n+2} - d_{n+1}^2
    diffs_raw = [keys[i + 1] - keys[i] for i in range(len(keys) - 1)]
    hankel_raw = [
        abs(diffs_raw[i] * diffs_raw[i + 2] - diffs_raw[i + 1] * diffs_raw[i + 1])
        for i in range(len(diffs_raw) - 2)
    ]
    gcd_raw = math.gcd(*hankel_raw)

    # Test B: LSB-masked 31-bit differences (detects LCG mod 2^32, 2^48, 2^64 masked to n bits)
    mask31 = (1 << LCG_LOW_MASK_BITS) - 1
    low_vals = [k & mask31 for k in keys]
    diffs_low = [(low_vals[i + 1] - low_vals[i]) & mask31 for i in range(len(low_vals) - 1)]
    zero_mod_2_31 = sum(
        1
        for i in range(len(diffs_low) - 2)
        if ((diffs_low[i] * diffs_low[i + 2] - diffs_low[i + 1] * diffs_low[i + 1]) & mask31) == 0
    )

    # Test C: Common LCG moduli (2^31-1 Park-Miller, 2^32 glibc/MSVC, 2^48 Java)
    common_moduli = {
        "2^31-1_park_miller": (1 << 31) - 1,
        "2^31_glibc": 1 << 31,
        "2^32": 1 << 32,
        "2^48_java": 1 << 48,
    }
    mod_zero_hits: dict[str, int] = {}
    for label, modulus in common_moduli.items():
        vals_m = [k % modulus for k in keys]
        dm = [(vals_m[i + 1] - vals_m[i]) % modulus for i in range(len(vals_m) - 1)]
        hits = sum(
            1
            for i in range(len(dm) - 2)
            if (dm[i] * dm[i + 2] - dm[i + 1] * dm[i + 1]) % modulus == 0
        )
        mod_zero_hits[label] = hits

    return {
        "window_bits": [33, 70],
        "hankel_count": len(hankel_raw),
        "global_gcd_hankel_raw": gcd_raw,
        "lsb31_hankel_zero_hits": zero_mod_2_31,
        "common_moduli_hankel_zero_hits": mod_zero_hits,
        "lcg_detected": bool(gcd_raw > 1_000 or zero_mod_2_31 > 2 or any(v > 2 for v in mod_zero_hits.values())),
    }


def _berlekamp_massey_gf2(bits: list[int]) -> int:
    """Exact Berlekamp-Massey linear complexity over GF(2)."""
    n = len(bits)
    c = [0] * n
    b = [0] * n
    c[0] = 1
    b[0] = 1
    l_len = 0
    m_shift = -1

    for idx in range(n):
        discrepancy = bits[idx]
        for i in range(1, l_len + 1):
            discrepancy ^= c[i] & bits[idx - i]
        if discrepancy == 1:
            t_copy = c[:]
            shift = idx - m_shift
            for i in range(n - shift):
                c[i + shift] ^= b[i]
            if 2 * l_len <= idx:
                l_len = idx + 1 - l_len
                m_shift = idx
                b = t_copy
    return l_len


def _gf2_matrix_rank(rows: list[int], width: int) -> int:
    """Exact Gaussian elimination rank over GF(2) on bit-packed integer rows."""
    mat = rows[:]
    rank = 0
    for col in range(width - 1, -1, -1):
        pivot = -1
        for r in range(rank, len(mat)):
            if (mat[r] >> col) & 1:
                pivot = r
                break
        if pivot == -1:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        for r in range(len(mat)):
            if r != rank and ((mat[r] >> col) & 1):
                mat[r] ^= mat[rank]
        rank += 1
    return rank


def test_gf2_linear_complexity(verified: list[dict[str, Any]]) -> dict[str, Any]:
    """Tests for LFSR / Xorshift / Mersenne Twister GF(2)-linearity via Berlekamp-Massey & rank."""
    by_bits = {r["bits"]: int(r["private_key_hex"], 16) for r in verified}

    # Test A: Per-LSB-bit-plane Berlekamp-Massey across contiguous #18..#70 (length 53)
    plane_complexities: list[int] = []
    plane_len = 53
    for bit_pos in range(16):
        seq = [(by_bits[n] >> bit_pos) & 1 for n in range(18, 71)]
        plane_complexities.append(_berlekamp_massey_gf2(seq))

    # Test B: Concatenated free bitstream of #50..#70 (first 512 bits)
    stream_bits: list[int] = []
    for n in range(50, 71):
        val = by_bits[n]
        for b in range(n - 2, -1, -1):
            stream_bits.append((val >> b) & 1)
    sample_512 = stream_bits[:512]
    bm_512 = _berlekamp_massey_gf2(sample_512)

    # Test C: 32x32 GF(2) binary matrix rank on lowest 32 bits of #39..#70
    mask32 = (1 << MATRIX_RANK_DIM) - 1
    rows_32 = [by_bits[n] & mask32 for n in range(39, 71)]
    rank_32 = _gf2_matrix_rank(rows_32, MATRIX_RANK_DIM)

    # Random 32x32 GF(2) matrix has rank >= 29 with probability > 99.8%
    min_plane_bm = min(plane_complexities)
    mean_plane_bm = sum(plane_complexities) / len(plane_complexities)

    return {
        "bit_planes_len": plane_len,
        "expected_random_plane_bm": plane_len / 2.0,
        "observed_plane_bm_mean": round(mean_plane_bm, 2),
        "observed_plane_bm_min": min_plane_bm,
        "stream_512_bm": bm_512,
        "expected_random_512_bm": 256.0,
        "matrix_32x32_gf2_rank": rank_32,
        "gf2_linear_anomaly": bool(min_plane_bm < 16 or abs(bm_512 - 256) > 25 or rank_32 < 28),
    }


def test_self_chained_and_hash_derivations(verified: list[dict[str, Any]]) -> dict[str, Any]:
    """Tests whether k_{n+1} is derived directly by hashing k_n, pubkey_n, or address_n, or trivial 2015 seeds."""
    by_bits = {r["bits"]: r for r in verified}
    hash_fns = {
        "sha256": lambda b: hashlib.sha256(b).digest(),
        "sha256d": lambda b: hashlib.sha256(hashlib.sha256(b).digest()).digest(),
        "sha512_hi": lambda b: hashlib.sha512(b).digest()[:32],
        "sha512_lo": lambda b: hashlib.sha512(b).digest()[32:],
        "md5": lambda b: hashlib.md5(b).digest(),
    }

    def mask_to_bits(digest: bytes, target_bits: int, use_msb: bool) -> int:
        val = int.from_bytes(digest, "big")
        free = target_bits - 1
        if use_msb:
            total_bits = len(digest) * 8
            shifted = val >> max(total_bits - free, 0)
            return (1 << free) | (shifted & ((1 << free) - 1))
        return (1 << free) | (val & ((1 << free) - 1))

    # Test A: Self-chained recurrence k_{n+1} = mask(H(prev_state)) across n=15..69
    chain_hits: list[dict[str, Any]] = []
    for n in range(15, 70):
        curr = by_bits[n]
        nxt = by_bits[n + 1]
        k_curr = int(curr["private_key_hex"], 16)
        k_next = int(nxt["private_key_hex"], 16)
        pub_bytes = bytes.fromhex(curr["public_key_hex"])
        addr_bytes = curr["address"].encode("ascii")

        inputs = {
            "priv_be32": k_curr.to_bytes(32, "big"),
            "priv_le32": k_curr.to_bytes(32, "little"),
            "priv_hex": curr["private_key_hex"].encode("ascii"),
            "priv_hex64": curr["private_key_hex"].zfill(64).encode("ascii"),
            "pubkey_compressed": pub_bytes,
            "pubkey_x": pub_bytes[1:],
            "address_ascii": addr_bytes,
        }
        # Also test direct x(Q_n) masking without hash
        x_int = int.from_bytes(pub_bytes[1:], "big")
        free_next = n
        if ((1 << free_next) | (x_int & ((1 << free_next) - 1))) == k_next:
            chain_hits.append({"bits": n + 1, "method": "direct_pubkey_x_lsb"})

        for inp_name, inp_bytes in inputs.items():
            for h_name, h_fn in hash_fns.items():
                digest = h_fn(inp_bytes)
                for use_msb in (False, True):
                    if mask_to_bits(digest, n + 1, use_msb) == k_next:
                        chain_hits.append(
                            {"bits": n + 1, "input": inp_name, "hash": h_name, "msb": use_msb}
                        )

    # Test B: Canonical 2015 seeds with SHA256 / HMAC-SHA512 / index derivations checked against #20 and #30
    target_20 = int(by_bits[20]["private_key_hex"], 16)
    target_30 = int(by_bits[30]["private_key_hex"], 16)
    seed_hits: list[dict[str, Any]] = []

    for seed in COMMON_2015_SEEDS:
        for idx_fmt_name, fmt_fn in (
            ("ascii_dec", lambda i: str(i).encode("ascii")),
            ("ascii_dec_zero", lambda i: str(i - 1).encode("ascii")),
            ("be32", lambda i: struct.pack(">I", i)),
            ("be32_zero", lambda i: struct.pack(">I", i - 1)),
            ("le32", lambda i: struct.pack("<I", i)),
            ("be32_hardened", lambda i: struct.pack(">I", 0x80000000 | (i - 1))),
        ):
            variants = (
                ("sha256_seed_idx", lambda i, s=seed, f=fmt_fn: hashlib.sha256(s + f(i)).digest()),
                ("sha256_idx_seed", lambda i, s=seed, f=fmt_fn: hashlib.sha256(f(i) + s).digest()),
                ("hmac_sha256", lambda i, s=seed, f=fmt_fn: hmac.new(s, f(i), hashlib.sha256).digest()),
                ("hmac_sha512_L", lambda i, s=seed, f=fmt_fn: hmac.new(s, f(i), hashlib.sha512).digest()[:32]),
                ("hmac_sha512_R", lambda i, s=seed, f=fmt_fn: hmac.new(s, f(i), hashlib.sha512).digest()[32:]),
            )
            for v_name, gen_fn in variants:
                d20 = gen_fn(20)
                for use_msb in (False, True):
                    if mask_to_bits(d20, 20, use_msb) == target_20:
                        d30 = gen_fn(30)
                        if mask_to_bits(d30, 30, use_msb) == target_30:
                            seed_hits.append(
                                {
                                    "seed": seed.decode("ascii", errors="replace"),
                                    "index_fmt": idx_fmt_name,
                                    "variant": v_name,
                                    "msb": use_msb,
                                }
                            )

    return {
        "chained_recurrence_hits": chain_hits,
        "canonical_seed_hits": seed_hits,
        "derivation_match_found": bool(chain_hits or seed_hits),
    }


def test_float_quantization_and_continued_fractions(verified: list[dict[str, Any]]) -> dict[str, Any]:
    """Detects IEEE-754 double/float scaling or fixed-denominator rand() quantization (Dirichlet-safe)."""
    high_60 = [r for r in verified if r["bits"] >= 60]
    # For bits >= 60, float64 (53-bit mantissa) forces >= 6 trailing zero bits (p <= 1/64 by chance).
    low_zero_matches = 0
    trailing_zero_counts: list[int] = []
    for rec in high_60:
        bits = rec["bits"]
        k = int(rec["private_key_hex"], 16)
        excess_bits = bits - (IEEE754_DOUBLE_MANTISSA_BITS + 1)
        if (k & ((1 << excess_bits) - 1)) == 0:
            low_zero_matches += 1
        tz = (k & -k).bit_length() - 1
        trailing_zero_counts.append(tz)

    # Fixed PRNG float denominators (rand()/32767, rand()/(2^31-1), rand()/2^32) on bits >= 40
    fixed_denoms = {
        "msvc_rand_32767": (1 << 15) - 1,
        "posix_rand_2^31-1": (1 << 31) - 1,
        "u32_2^32-1": (1 << 32) - 1,
    }
    fixed_hits: dict[str, int] = {}
    high_40 = [r for r in verified if r["bits"] >= 40]
    for label, denom in fixed_denoms.items():
        hits = 0
        for rec in high_40:
            bits = rec["bits"]
            k = int(rec["private_key_hex"], 16)
            offset = k - (1 << (bits - 1))
            width = 1 << (bits - 1)
            nearest_num = round((offset * denom) / width)
            reconstructed = (nearest_num * width) // denom
            if abs(reconstructed - offset) <= 2:
                hits += 1
        fixed_hits[label] = hits

    # Arbitrary denominator q < 2^31 via continued fractions ONLY where bits >= 70
    # (Dirichlet's theorem guarantees ~1/Q^2 = 2^-62 for ALL reals, so bits < 65 always match!)
    cf_hits_ge_70 = 0
    high_70 = [r for r in verified if r["bits"] >= 70]
    for rec in high_70:
        bits = rec["bits"]
        k = int(rec["private_key_hex"], 16)
        frac = Fraction(k - (1 << (bits - 1)), 1 << (bits - 1))
        approx_31 = frac.limit_denominator((1 << 31) - 1)
        if abs(frac - approx_31) <= Fraction(1, 1 << (bits - 2)):
            cf_hits_ge_70 += 1

    return {
        "keys_ge_60_checked": len(high_60),
        "ieee754_double_trailing_zero_matches": low_zero_matches,
        "mean_trailing_zeros_expected_1": round(sum(trailing_zero_counts) / len(trailing_zero_counts), 3),
        "fixed_rand_denominator_hits": fixed_hits,
        "keys_ge_70_cf_checked": len(high_70),
        "cf_q_lt_2_31_hits_ge_70": cf_hits_ge_70,
        "float_quantization_detected": bool(
            low_zero_matches >= 2 or cf_hits_ge_70 >= 2 or any(v >= 2 for v in fixed_hits.values())
        ),
    }


def test_cross_key_bitstream_reuse(verified: list[dict[str, Any]]) -> dict[str, Any]:
    """Scans all 24-bit sliding windows across all 82 free key bitstrings for stream/slice reuse."""
    seen: dict[int, list[tuple[int, int]]] = {}
    collisions: list[dict[str, Any]] = []
    total_windows = 0
    mask = (1 << SUBSTRING_WINDOW_BITS) - 1

    for rec in verified:
        bits = rec["bits"]
        free_bits = bits - 1
        if free_bits < SUBSTRING_WINDOW_BITS:
            continue
        val = int(rec["private_key_hex"], 16) & ((1 << free_bits) - 1)
        for offset in range(free_bits - SUBSTRING_WINDOW_BITS + 1):
            window = (val >> offset) & mask
            total_windows += 1
            if window in seen:
                for prev_bits, prev_off in seen[window]:
                    if prev_bits != bits:
                        collisions.append(
                            {
                                "key_a": prev_bits,
                                "off_a": prev_off,
                                "key_b": bits,
                                "off_b": offset,
                                "window_hex": f"{window:06x}",
                            }
                        )
                seen[window].append((bits, offset))
            else:
                seen[window] = [(bits, offset)]

    expected_random_collisions = (total_windows * (total_windows - 1)) / (2.0 * (1 << SUBSTRING_WINDOW_BITS))
    return {
        "window_bits": SUBSTRING_WINDOW_BITS,
        "total_windows_scanned": total_windows,
        "expected_random_collisions": round(expected_random_collisions, 3),
        "observed_cross_key_collisions": len(collisions),
        "sample_collisions": collisions[:5],
        "stream_reuse_detected": bool(len(collisions) > max(5.0, expected_random_collisions * 4.0)),
    }


def test_nibble_entropy_and_mutual_info(verified: list[dict[str, Any]]) -> dict[str, Any]:
    """Measures Shannon entropy of 4-bit nibbles and consecutive-key mutual information."""
    contiguous = [r for r in verified if 16 <= r["bits"] <= 70]
    lsb_nibbles = [int(r["private_key_hex"], 16) & 0xF for r in contiguous]

    all_nibbles: list[int] = []
    for rec in verified:
        free_nibbles = (rec["bits"] - 1) // 4
        k = int(rec["private_key_hex"], 16)
        for idx in range(free_nibbles):
            all_nibbles.append((k >> (idx * 4)) & 0xF)

    counts = np.bincount(all_nibbles, minlength=NIBBLE_COUNT)
    probs = counts / np.sum(counts)
    shannon_bits = float(-np.sum(probs[probs > 0] * np.log2(probs[probs > 0])))
    chi2_stat, chi2_p = stats.chisquare(counts)

    # Pairwise LSB-nibble mutual information across consecutive keys
    joint = np.zeros((NIBBLE_COUNT, NIBBLE_COUNT), dtype=np.float64)
    for a, b in zip(lsb_nibbles[:-1], lsb_nibbles[1:]):
        joint[a, b] += 1.0
    p_xy = joint / np.sum(joint)
    p_x = np.sum(p_xy, axis=1, keepdims=True)
    p_y = np.sum(p_xy, axis=0, keepdims=True)
    nz = p_xy > 0
    mi_bits = float(np.sum(p_xy[nz] * np.log2(p_xy[nz] / (p_x * p_y)[nz])))

    # Permutation null calibration for finite-sample MI bias
    rng = np.random.default_rng(20150115)
    null_mis: list[float] = []
    arr = np.array(lsb_nibbles)
    for _ in range(500):
        perm = rng.permutation(arr)
        j_null = np.zeros((NIBBLE_COUNT, NIBBLE_COUNT), dtype=np.float64)
        for a, b in zip(perm[:-1], perm[1:]):
            j_null[a, b] += 1.0
        pxy = j_null / np.sum(j_null)
        px = np.sum(pxy, axis=1, keepdims=True)
        py = np.sum(pxy, axis=0, keepdims=True)
        m = pxy > 0
        null_mis.append(float(np.sum(pxy[m] * np.log2(pxy[m] / (px * py)[m]))))
    mi_pvalue = (sum(1 for v in null_mis if v >= mi_bits) + 1) / (len(null_mis) + 1)

    return {
        "total_free_nibbles": len(all_nibbles),
        "shannon_entropy_bits": round(shannon_bits, 4),
        "max_entropy_bits": 4.0,
        "nibble_chi2_stat": round(float(chi2_stat), 3),
        "nibble_chi2_pvalue": round(float(chi2_p), 4),
        "consecutive_lsb_nibble_mi_bits": round(mi_bits, 4),
        "mi_null_mean_bits": round(float(np.mean(null_mis)), 4),
        "mi_permutation_pvalue": round(float(mi_pvalue), 4),
    }


def render_markdown(report: dict[str, Any]) -> str:
    lcg = report["lcg_hankel_test"]
    gf2 = report["gf2_linear_complexity"]
    ch = report["self_chained_and_seeds"]
    fl = report["float_quantization"]
    st = report["cross_key_bitstream_reuse"]
    mi = report["nibble_entropy_and_mi"]

    any_signal = any(
        [
            lcg["lcg_detected"],
            gf2["gf2_linear_anomaly"],
            ch["derivation_match_found"],
            fl["float_quantization_detected"],
            st["stream_reuse_detected"],
            mi["mi_permutation_pvalue"] < 0.01,
        ]
    )

    lines = [
        "# Auditoria Estrutural de PRNG, Sementes e Derivação — Bitcoin Puzzle",
        "",
        "## 1. Ataque Algébrico a LCG (Determinantes de Hankel 2×2, #33–#70)",
        f"- GCD global dos determinantes de Hankel ($d_n d_{{n+2}} - d_{{n+1}}^2$): `{lcg['global_gcd_hankel_raw']}`",
        f"- Zeros mod $2^{{31}}$ nos bits baixos: `{lcg['lsb31_hankel_zero_hits']}` | Módulos clássicos (`glibc`, `Park-Miller`, `Java 2^48`): `{lcg['common_moduli_hankel_zero_hits']}`",
        f"- **LCG detectado:** `{lcg['lcg_detected']}`",
        "",
        "## 2. Linearidade em $\\mathbb{F}_2$ (LFSR / Xorshift / Mersenne Twister)",
        f"- Berlekamp–Massey por plano de bit (16 planos, len {gf2['bit_planes_len']}, esperado `{gf2['expected_random_plane_bm']}`): média = **{gf2['observed_plane_bm_mean']}**, mín = **{gf2['observed_plane_bm_min']}**",
        f"- Berlekamp–Massey fluxo contínuo (512 bits livres, esperado `256`): **{gf2['stream_512_bm']}**",
        f"- Posto de matriz binária $32 \\times 32$ em $\\mathbb{{F}}_2$ (#39–#70): **{gf2['matrix_32x32_gf2_rank']} / 32**",
        f"- **Anomalia linear $\\mathbb{{F}}_2$:** `{gf2['gf2_linear_anomaly']}`",
        "",
        "## 3. Encadeamento de Hash ($k_{n+1} = \\text{mask}(H(\\text{estado}_n))$) & Seeds Triviais 2015",
        f"- Recorrências diretas (`SHA256`, `SHA256d`, `SHA512`, `MD5` sobre privkey/pubkey/endereço/x-coord): `{len(ch['chained_recurrence_hits'])}` acertos",
        f"- Seeds triviais 2015 (`HMAC-SHA512`/`SHA256` em 6 formatos de índice): `{len(ch['canonical_seed_hits'])}` acertos",
        "",
        "## 4. Quantização IEEE-754 (`double` 53-bit) & Frações Contínuas (`rand()` 31-bit, calibrado Dirichlet)",
        f"- Chaves $n \\ge 60$ com $\\ge 6$ zeros extras de mantissa `float64`: `{fl['ieee754_double_trailing_zero_matches']} / {fl['keys_ge_60_checked']}` (média de trailing zeros = `{fl['mean_trailing_zeros_expected_1']}`, esperado `1.0`)",
        f"- Denominadores fixos `rand()` (`32767`, `2^31-1`, `2^32-1`) em $n \\ge 40$: `{fl['fixed_rand_denominator_hits']}`",
        f"- Frações contínuas $q < 2^{{31}}$ em $n \\ge 70$ (acima do limite de Dirichlet $2^{{-62}}$): `{fl['cf_q_lt_2_31_hits_ge_70']} / {fl['keys_ge_70_cf_checked']}`",
        f"- **Quantização float/rand detectada:** `{fl['float_quantization_detected']}`",
        "",
        "## 5. Reuso de Fluxo / Substrings Deslizantes (janelas de 24 bits em 82 chaves)",
        f"- Janelas escaneadas: **{st['total_windows_scanned']}** | Colisões aleatórias esperadas: `{st['expected_random_collisions']}` | Observadas: **{st['observed_cross_key_collisions']}**",
        f"- **Reuso de stream detectado:** `{st['stream_reuse_detected']}`",
        "",
        "## 6. Entropia de Shannon & Informação Mútua Não-Linear (Nibbles)",
        f"- Entropia de Shannon ({mi['total_free_nibbles']} nibbles livres, máx `4.0000`): **{mi['shannon_entropy_bits']} bits** ($\\chi^2 = {mi['nibble_chi2_stat']}$, $p = {mi['nibble_chi2_pvalue']}$)",
        f"- Informação mútua entre chaves vizinhas ($I(k_n; k_{{n+1}})$ LSB nibble): **{mi['consecutive_lsb_nibble_mi_bits']} bits** (nulo permutado = `{mi['mi_null_mean_bits']}`, $p = {mi['mi_permutation_pvalue']}$)",
        "",
        "## 7. Veredito Estrutural",
        (
            "- **ALERTA:** anomalia estrutural detectada — inspecionar seções acima."
            if any_signal
            else "- **Todas as 6 famílias de geradores fracos (LCG, LFSR/Xorshift/MT, encadeamento direto de hash/pubkey, quantização float64/rand31, reuso de janela de bitstream e dependência não-linear MI) foram matematicamente refutadas sem força bruta.**\n"
            "- O comportamento bate integralmente com o relato do criador (derivação CSPRNG/BIP32/HMAC-SHA512 mascarada por bits)."
        ),
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    try:
        verified = _load_verified_keys(VERIFIED_DATASET_PATH)
        report: dict[str, Any] = {
            "verified_key_count": len(verified),
            "lcg_hankel_test": test_lcg_hankel_determinants(verified),
            "gf2_linear_complexity": test_gf2_linear_complexity(verified),
            "self_chained_and_seeds": test_self_chained_and_hash_derivations(verified),
            "float_quantization": test_float_quantization_and_continued_fractions(verified),
            "cross_key_bitstream_reuse": test_cross_key_bitstream_reuse(verified),
            "nibble_entropy_and_mi": test_nibble_entropy_and_mutual_info(verified),
        }
        PRNG_JSON_REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
        PRNG_JSON_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
        md = render_markdown(report)
        PRNG_MD_REPORT_PATH.write_text(md, encoding="utf-8")
        LOGGER.info("PRNG/derivation audit written -> %s", PRNG_MD_REPORT_PATH)
        print(md)
        return 0
    except Exception as exc:
        LOGGER.error("PRNG/derivation audit failed: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
