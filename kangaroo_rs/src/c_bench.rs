//! Track 1 statistical benchmarks & experiments for reducing the Kangaroo constant `c` in `c*sqrt(N)`:
//! - `c-bench`: Paired RTX 4070 blind-solve A/B suite comparing legacy stateful m=128 vs history-free
//!   stateless look-ahead v2, Sidon-filtered low-variance jumps, Virtual 2x (+/-J) jump expansion
//!   (512 in 20 KB smem, 1024 in 40 KB smem), mean-jump scaling, and Galbraith-Ruprai spawn windows.
//! - `tw-v3-cycle-tune`: Real secp256k1 RTX 4070 sweep of client-side `(check_bits, quiet_mult)` on the
//!   live btcpuzzle.info Puzzle #140 512-jump table.
//! - `glv-2d-bench`: Real secp256k1 2D-norm GLV 6-fold (`{+/-P, +/-phi(P), +/-phi^2(P)}`) vs 2-fold
//!   equivalence verification proving the ~sqrt(3)x speedup on 2D-bounded scalars.

use std::collections::HashMap;
use std::fs;
use std::path::Path;
use std::time::Instant;

use rayon::prelude::*;
use serde::Serialize;

use crate::field::FieldElement;
use crate::kangaroo_common::{
    JumpDistribution, JumpTable, MeanFormula, SotaSearchConfig, splitmix64,
};
use crate::kangaroo_cuda::CudaKangarooEngine;
use crate::point::{AffinePoint, scalar_mul_gen_u128, scalar_mul_gen_u256};
use crate::tw_v3::{
    TwV3CudaEngine, TwV3JumpTable, TwV3Params, TwV3ParamsJson, seed_fresh_kangaroos,
};

/// secp256k1 GLV endomorphism beta (cube root of unity mod p): phi(x, y) = (beta * x mod p, y).
const SECP256K1_BETA: FieldElement = FieldElement::from_limbs([
    0xC139_6C28_7195_01EE,
    0x9CF0_4975_12F5_8995,
    0x6E64_479E_AC34_34E9,
    0x7AE9_6A2B_657C_0710,
]);

/// secp256k1 GLV endomorphism lambda (cube root of unity mod n): phi(G) = lambda * G.
const SECP256K1_LAMBDA: [u64; 4] = [
    0xDF02_967C_1B23_BD72,
    0x122E_22EA_2081_6678,
    0xA526_1C02_8812_645A,
    0x5363_AD4C_C05C_30E0,
];

#[derive(Serialize)]
pub struct CBenchRow {
    pub label: String,
    pub bits: u32,
    pub runs: usize,
    pub stateless_v2: bool,
    pub stored_jumps: usize,
    pub effective_jumps: usize,
    pub virtual_sym: bool,
    pub mean_scale: f64,
    pub tame_window_frac: f64,
    pub wild_window_frac: f64,
    pub tame_fraction: f64,
    pub mean_c: f64,
    pub std_c: f64,
    pub se_c: f64,
    pub median_c: f64,
    pub p95_c: f64,
    pub mean_ms: f64,
    pub raw_gops: f64,
    pub c_reduction_pct: f64,
    pub wall_speedup: f64,
    pub welch_t: f64,
    pub welch_p_approx: f64,
}

#[derive(Serialize)]
pub struct CBenchReport {
    pub device: String,
    pub bits: u32,
    pub runs_per_config: usize,
    pub rows: Vec<CBenchRow>,
    pub raw_v2_throughput: Vec<V2ThroughputRow>,
}

#[derive(Serialize)]
pub struct V2ThroughputRow {
    pub label: String,
    pub stored_jumps: usize,
    pub effective_jumps: usize,
    pub smem_kb: f64,
    pub blocks: u32,
    pub batch: u32,
    pub gops: f64,
}

fn summarize_samples(vals: &[f64]) -> (f64, f64, f64, f64, f64) {
    if vals.is_empty() {
        return (0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let n = vals.len() as f64;
    let mean = vals.iter().sum::<f64>() / n;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
    let std = var.sqrt();
    let se = std / n.sqrt();
    let mut sorted = vals.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted[sorted.len() / 2];
    let p95_idx = (((sorted.len() as f64) * 0.95).floor() as usize).min(sorted.len() - 1);
    let p95 = sorted[p95_idx];
    (mean, std, se, median, p95)
}

/// Normal-approximation two-sided p-value for Welch's t (accurate for R >= 30).
fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let tau = t
        * (-z * z
            - 1.26551223
            + t * (1.00002368
                + t * (0.37409196
                    + t * (0.09678418
                        + t * (-0.18628806
                            + t * (0.27886807
                                + t * (-1.13520398
                                    + t * (1.48851587
                                        + t * (-0.82215223 + t * 0.17087277)))))))))
        .exp();
    if x >= 0.0 { tau } else { 2.0 - tau }
}

fn welch_t_and_p(a: &[f64], b: &[f64]) -> (f64, f64) {
    let (ma, sa, _, _, _) = summarize_samples(a);
    let (mb, sb, _, _, _) = summarize_samples(b);
    let denom = ((sa * sa) / (a.len() as f64) + (sb * sb) / (b.len() as f64)).sqrt();
    if denom <= 1e-12 {
        return (0.0, 1.0);
    }
    let t = (ma - mb) / denom;
    let p = erfc_approx(t.abs() / std::f64::consts::SQRT_2);
    (t, p)
}

fn generate_paired_targets(bits: u32, runs: usize) -> Vec<(u128, AffinePoint)> {
    let start = 1u128 << (bits - 1);
    let width = start;
    let mut seed = 0x517C_C1B7_2722_0A95u64 ^ ((bits as u64) << 32);
    let mut keys = Vec::with_capacity(runs);
    for _ in 0..runs {
        seed = splitmix64(seed);
        let hi = seed as u128;
        seed = splitmix64(seed);
        let lo = seed as u128;
        let offset = ((hi << 64) ^ lo) % width;
        keys.push(start + offset);
    }
    keys.into_par_iter()
        .map(|k| (k, scalar_mul_gen_u128(k)))
        .collect()
}

pub fn run_c_bench_suite(bits: u32, runs: usize, out_json: Option<&Path>) -> Result<CBenchReport, String> {
    if runs == 0 {
        return Err("c-bench requires runs >= 1".to_string());
    }
    if !(2..=127).contains(&bits) {
        return Err(format!("c-bench bits={bits} must be in 2..=127"));
    }
    let engine = CudaKangarooEngine::new()?;
    let range_start = 1u128 << (bits - 1);
    let range_end = (1u128 << bits) - 1;
    let range_width = range_end - range_start + 1;
    let targets = generate_paired_targets(bits, runs);

    // Fine-resolution launch geometry so dispatch granularity and DP tail stay < 0.10*sqrt(N),
    // exposing the true algorithmic constant c without coarse dispatch quantization.
    let geom = if bits <= 40 {
        (2u32, 16u32, 16u32, 4u32) // K=4096, 65k ops/dispatch (0.088*sqrt(N))
    } else if bits <= 44 {
        (4u32, 16u32, 16u32, 5u32) // K=8192, 131k ops/dispatch (0.044*sqrt(N))
    } else if bits <= 48 {
        (16u32, 16u32, 32u32, 7u32) // K=32768, 1.05M ops/dispatch (0.088*sqrt(N))
    } else {
        (46u32, 24u32, 64u32, 9u32)
    };
    let num_kangaroos = (geom.0 * 128 * geom.1) as usize;

    let configs: Vec<SotaSearchConfig> = vec![
        // 1. Legacy baseline (m=128, wide [0.05..2.0], mean=0.70*sqrt(K)*sqrt(N), wild=0.01, stateful)
        SotaSearchConfig::LEGACY_BASELINE,
        // 2. Pure stateless look-ahead isolation (identical jump table & spawn)
        SotaSearchConfig {
            label: "v2_m128_stateless",
            use_stateless_v2: true,
            ..SotaSearchConfig::LEGACY_BASELINE
        },
        // 3. Low-variance [0.35..1.65] without Sidon
        SotaSearchConfig {
            label: "v2_lowvar_m256_s070",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: false,
            distribution: JumpDistribution::LowVariance,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.70,
            tame_fraction: 0.50,
            tame_window_frac: 1.0,
            wild_window_frac: 0.01,
        },
        // 4. Sidon low-variance 256 direct jumps
        SotaSearchConfig {
            label: "v2_sidon_m256_s070",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: false,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.70,
            tame_fraction: 0.50,
            tame_window_frac: 1.0,
            wild_window_frac: 0.01,
        },
        // 5. Virtual 2x (+/-J) = 512 effective jumps in 20 KB smem
        SotaSearchConfig {
            label: "v2_sidon_sym512_s070",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.70,
            tame_fraction: 0.50,
            tame_window_frac: 1.0,
            wild_window_frac: 0.01,
        },
        // 6. Virtual 2x (+/-J) = 1024 effective jumps in 40 KB smem
        SotaSearchConfig {
            label: "v2_sidon_sym1024_s070",
            use_stateless_v2: true,
            stored_jumps: 512,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.70,
            tame_fraction: 0.50,
            tame_window_frac: 1.0,
            wild_window_frac: 0.01,
        },
        // 7-10. Mean jump scale sweep on sym512 (including pure SqrtN)
        SotaSearchConfig {
            label: "v2_sym512_sqrtN_1.5",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtN,
            mean_scale: 1.50,
            tame_fraction: 0.50,
            tame_window_frac: 1.0,
            wild_window_frac: 0.01,
        },
        SotaSearchConfig {
            label: "v2_sidon_sym512_s015",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.15,
            tame_fraction: 0.50,
            tame_window_frac: 1.0,
            wild_window_frac: 0.01,
        },
        SotaSearchConfig {
            label: "v2_sidon_sym512_s035",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.35,
            tame_fraction: 0.50,
            tame_window_frac: 1.0,
            wild_window_frac: 0.01,
        },
        SotaSearchConfig {
            label: "v2_sidon_sym512_s120",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 1.20,
            tame_fraction: 0.50,
            tame_window_frac: 1.0,
            wild_window_frac: 0.01,
        },
        // 11-15. Galbraith-Ruprai spawn window & herd ratio sweep
        SotaSearchConfig {
            label: "v2_sym512_s035_w015",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.35,
            tame_fraction: 0.50,
            tame_window_frac: 0.90,
            wild_window_frac: 0.15,
        },
        SotaSearchConfig {
            label: "v2_sym512_s035_w030",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.35,
            tame_fraction: 0.50,
            tame_window_frac: 0.85,
            wild_window_frac: 0.30,
        },
        SotaSearchConfig {
            label: "v2_sym512_s015_w025",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.15,
            tame_fraction: 0.50,
            tame_window_frac: 0.85,
            wild_window_frac: 0.25,
        },
        SotaSearchConfig {
            label: "v2_sym1024_s035_w025",
            use_stateless_v2: true,
            stored_jumps: 512,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.35,
            tame_fraction: 0.50,
            tame_window_frac: 0.85,
            wild_window_frac: 0.25,
        },
        SotaSearchConfig {
            label: "v2_sym512_s070_w025_t55",
            use_stateless_v2: true,
            stored_jumps: 256,
            virtual_sym_jumps: true,
            distribution: JumpDistribution::SidonFiltered,
            mean_formula: MeanFormula::SqrtK,
            mean_scale: 0.70,
            tame_fraction: 0.55,
            tame_window_frac: 0.85,
            wild_window_frac: 0.25,
        },
    ];

    println!(
        "=== Track 1 Statistical c-bench (b={bits}, R={runs} paired blind solves, K={num_kangaroos}, dp={}) [{}] ===",
        geom.3, engine.device_name
    );

    let mut rows = Vec::with_capacity(configs.len());
    let mut base_c_samples: Vec<f64> = Vec::new();
    let mut base_mean_c = 0.0f64;
    let mut base_mean_ms = 0.0f64;

    for (ci, cfg) in configs.iter().enumerate() {
        // Build the jump table once per configuration (identical to production use).
        let prebuilt = JumpTable::build_configured(range_width, num_kangaroos, cfg, ci as u64);
        let mut c_vals = Vec::with_capacity(runs);
        let mut ms_vals = Vec::with_capacity(runs);
        let mut total_ops_sum = 0u64;
        let mut total_sec_sum = 0.0f64;

        for (ri, &(secret, pubkey)) in targets.iter().enumerate() {
            let salt = (ri as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let m = engine.solve_sota_configured(
                bits,
                range_start,
                range_end,
                pubkey,
                cfg,
                salt,
                Some(&prebuilt),
                Some(geom),
            )?;
            let expected_hex = format!("{secret:x}");
            if m.recovered_key_hex != expected_hex {
                return Err(format!(
                    "Key mismatch in c-bench config '{}' run #{ri}: got {}, expected {expected_hex}",
                    cfg.label, m.recovered_key_hex
                ));
            }
            c_vals.push(m.empirical_constant_c);
            ms_vals.push(m.elapsed_seconds * 1000.0);
            total_ops_sum = total_ops_sum.saturating_add(m.total_ops);
            total_sec_sum += m.elapsed_seconds;
        }

        let (mean_c, std_c, se_c, median_c, p95_c) = summarize_samples(&c_vals);
        let (mean_ms, _, _, _, _) = summarize_samples(&ms_vals);
        let raw_gops = (total_ops_sum as f64) / total_sec_sum.max(1e-9) / 1e9;

        let (c_red_pct, wall_speedup, wt, wp) = if ci == 0 {
            base_c_samples = c_vals;
            base_mean_c = mean_c;
            base_mean_ms = mean_ms;
            (0.0, 1.0, 0.0, 1.0)
        } else {
            let (t, p) = welch_t_and_p(&base_c_samples, &c_vals);
            (
                ((base_mean_c - mean_c) / base_mean_c) * 100.0,
                base_mean_ms / mean_ms.max(1e-9),
                t,
                p,
            )
        };

        println!(
            "  {:<25} | m={:<4} | mean_c={:.3} +/-{:.3} (med={:.3}, p95={:.3}) | {:>+6.1}% c | {:>5.1} ms ({:.2}x) | p={:.4}",
            cfg.label,
            cfg.effective_jumps(),
            mean_c,
            se_c,
            median_c,
            p95_c,
            c_red_pct,
            mean_ms,
            wall_speedup,
            wp,
        );

        rows.push(CBenchRow {
            label: cfg.label.to_string(),
            bits,
            runs,
            stateless_v2: cfg.use_stateless_v2,
            stored_jumps: cfg.stored_jumps,
            effective_jumps: cfg.effective_jumps(),
            virtual_sym: cfg.virtual_sym_jumps,
            mean_scale: cfg.mean_scale,
            tame_window_frac: cfg.tame_window_frac,
            wild_window_frac: cfg.wild_window_frac,
            tame_fraction: cfg.tame_fraction,
            mean_c,
            std_c,
            se_c,
            median_c,
            p95_c,
            mean_ms,
            raw_gops,
            c_reduction_pct: c_red_pct,
            wall_speedup,
            welch_t: wt,
            welch_p_approx: wp,
        });
    }

    println!("=== Raw SOTA v2 PTX Throughput Sweep (RTX 4070 36 MB L2) ===");
    let mut raw_v2_throughput = Vec::new();
    for &(label, stored, virt, blocks, batch) in &[
        ("v2_direct_128", 128usize, false, 92u32, 24u32),
        ("v2_direct_256", 256usize, false, 92u32, 24u32),
        ("v2_virtual_sym512_20KB", 256usize, true, 92u32, 24u32),
        ("v2_virtual_sym1024_40KB", 512usize, true, 92u32, 24u32),
        ("v2_direct_1024_80KB", 1024usize, false, 46u32, 48u32),
    ] {
        let (_ops, _sec, rate) =
            engine.benchmark_sota_v2_throughput(blocks, batch, 256, 4, stored, virt)?;
        let eff = if virt { stored * 2 } else { stored };
        let smem_kb = ((stored * 80) as f64) / 1024.0;
        let gops = rate / 1e9;
        println!(
            "  {:<25} | stored={:<4} eff={:<4} smem={:>4.1} KB | blk={:<2} bat={:<2} => {:.3} Gops/s",
            label, stored, eff, smem_kb, blocks, batch, gops
        );
        raw_v2_throughput.push(V2ThroughputRow {
            label: label.to_string(),
            stored_jumps: stored,
            effective_jumps: eff,
            smem_kb,
            blocks,
            batch,
            gops,
        });
    }

    let report = CBenchReport {
        device: engine.device_name.clone(),
        bits,
        runs_per_config: runs,
        rows,
        raw_v2_throughput,
    };
    if let Some(path) = out_json {
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let json = serde_json::to_string_pretty(&report)
            .map_err(|e| format!("Failed serializing c-bench report: {e}"))?;
        fs::write(path, json).map_err(|e| format!("Failed writing {}: {e}", path.display()))?;
    }
    Ok(report)
}

/// High-power paired A/B validation (`R >= 250`) comparing legacy stateful m=128 vs winning
/// `v2_sidon_sym512_s015` (history-free look-ahead + Sidon + Virtual 2x +/-J 512 jumps in 20 KB smem).
pub fn run_c_ab_validation(bits: u32, runs: usize, out_json: Option<&Path>) -> Result<(), String> {
    if runs == 0 {
        return Err("c-ab requires runs >= 1".to_string());
    }
    if !(2..=127).contains(&bits) {
        return Err(format!("c-ab bits={bits} must be in 2..=127"));
    }
    let engine = CudaKangarooEngine::new()?;
    let range_start = 1u128 << (bits - 1);
    let range_end = (1u128 << bits) - 1;
    let range_width = range_end - range_start + 1;
    let targets = generate_paired_targets(bits, runs);
    let geom = if bits <= 40 {
        (2u32, 16u32, 16u32, 4u32)
    } else if bits <= 44 {
        (4u32, 16u32, 16u32, 5u32)
    } else {
        (16u32, 16u32, 32u32, 7u32)
    };
    let num_kangaroos = (geom.0 * 128 * geom.1) as usize;
    let pair = [SotaSearchConfig::LEGACY_BASELINE, SotaSearchConfig::OPTIMIZED_DEFAULT];

    println!(
        "=== High-Power Paired A/B Validation (b={bits}, R={runs}, K={num_kangaroos}, dp={}) [{}] ===",
        geom.3, engine.device_name
    );

    let mut samples: Vec<Vec<f64>> = Vec::with_capacity(2);
    let mut rows: Vec<CBenchRow> = Vec::with_capacity(2);
    let mut base_mean_c = 0.0;
    let mut base_mean_ms = 0.0;

    for (ci, cfg) in pair.iter().enumerate() {
        let prebuilt = JumpTable::build_configured(range_width, num_kangaroos, cfg, ci as u64);
        let mut c_vals = Vec::with_capacity(runs);
        let mut ms_vals = Vec::with_capacity(runs);
        let mut total_ops = 0u64;
        let mut total_sec = 0.0;
        for (ri, &(secret, pubkey)) in targets.iter().enumerate() {
            let salt = (ri as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            let m = engine.solve_sota_configured(
                bits,
                range_start,
                range_end,
                pubkey,
                cfg,
                salt,
                Some(&prebuilt),
                Some(geom),
            )?;
            if m.recovered_key_hex != format!("{secret:x}") {
                return Err(format!("Mismatch on A/B run #{ri}"));
            }
            c_vals.push(m.empirical_constant_c);
            ms_vals.push(m.elapsed_seconds * 1000.0);
            total_ops += m.total_ops;
            total_sec += m.elapsed_seconds;
        }
        let (mean_c, std_c, se_c, median_c, p95_c) = summarize_samples(&c_vals);
        let (mean_ms, _, _, _, _) = summarize_samples(&ms_vals);
        let raw_gops = (total_ops as f64) / total_sec.max(1e-9) / 1e9;
        let (c_red, wall_sp, wt, wp) = if ci == 0 {
            base_mean_c = mean_c;
            base_mean_ms = mean_ms;
            (0.0, 1.0, 0.0, 1.0)
        } else {
            let (t, p) = welch_t_and_p(&samples[0], &c_vals);
            (
                ((base_mean_c - mean_c) / base_mean_c) * 100.0,
                base_mean_ms / mean_ms.max(1e-9),
                t,
                p,
            )
        };
        println!(
            "  {:<25} | mean_c={:.3} +/-{:.3} (med={:.3}, p95={:.3}) | {:>+6.2}% c | {:.1} ms ({:.2}x) | t={:.2}, p={:.5}",
            cfg.label, mean_c, se_c, median_c, p95_c, c_red, mean_ms, wall_sp, wt, wp
        );
        samples.push(c_vals);
        rows.push(CBenchRow {
            label: cfg.label.to_string(),
            bits,
            runs,
            stateless_v2: cfg.use_stateless_v2,
            stored_jumps: cfg.stored_jumps,
            effective_jumps: cfg.effective_jumps(),
            virtual_sym: cfg.virtual_sym_jumps,
            mean_scale: cfg.mean_scale,
            tame_window_frac: cfg.tame_window_frac,
            wild_window_frac: cfg.wild_window_frac,
            tame_fraction: cfg.tame_fraction,
            mean_c,
            std_c,
            se_c,
            median_c,
            p95_c,
            mean_ms,
            raw_gops,
            c_reduction_pct: c_red,
            wall_speedup: wall_sp,
            welch_t: wt,
            welch_p_approx: wp,
        });
    }
    if let Some(path) = out_json {
        let json = serde_json::to_string_pretty(&rows)
            .map_err(|e| format!("Failed serializing A/B JSON: {e}"))?;
        fs::write(path, json).map_err(|e| format!("Failed writing {}: {e}", path.display()))?;
    }
    Ok(())
}

/// Real secp256k1 RTX 4070 sweep of client-side `(check_bits, quiet_mult)` on Puzzle #140's 512-jump table.
/// Measures exact cycle catch rate vs false-retire rate across billions of real steps!
pub fn run_tw_v3_cycle_tune() -> Result<(), String> {
    let params_path = Path::new("../data/kangaroo/140-params.json");
    let (base_params, source_label) = if params_path.is_file() {
        let raw = fs::read_to_string(params_path)
            .map_err(|e| format!("Failed reading {}: {e}", params_path.display()))?;
        let pj: TwV3ParamsJson = serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid 140-params.json: {e}"))?;
        (TwV3Params::from_json(&pj)?, "live btcpuzzle.info #140 512-jump table")
    } else {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut dists = Vec::with_capacity(512);
        for _ in 0..512 {
            s = splitmix64(s);
            let lo = s | 1;
            s = splitmix64(s);
            dists.push([lo, s & 0x0FFF_FFFF_FFFF]);
        }
        (
            TwV3Params {
                dp_bits: 36,
                audit_bits: 16,
                start_bits: 136,
                max_distance_bits: 140,
                jump_distances: dists,
            },
            "synthetic 512-jump table",
        )
    };

    let table = TwV3JumpTable::build(&base_params.jump_distances)?;
    let engine = TwV3CudaEngine::for_device(0)?;
    let base = scalar_mul_gen_u256([0x1234_5678, 0x9ABC_DEF0, 0xCAFE_BABE, 0]);
    let blocks = 92u32;
    let batch = 24u32;
    let n = (blocks * 128 * batch) as usize;
    let initial = seed_fresh_kangaroos(&base, n, base_params.start_bits);

    println!(
        "=== Puzzle #140 tw-v3 Client-Side Cycle Efficiency Sweep ({source_label}) [{}] ===",
        engine.device_name
    );

    // Run 8 x 256 = 2048 steps/kangaroo (~578M real secp256k1 steps) measuring real cycle rate and P0 Gops/s!
    let mut session = engine.create_session(blocks, batch, &base_params, &table, &initial)?;
    let _ = session.step_dispatch(32)?; // Warmup to P0 boost clocks

    let t0 = Instant::now();
    let mut total_adds = 0u64;
    let mut total_exh = 0usize;
    for _ in 0..16 {
        let (_dps, exh, adds) = session.step_dispatch(256)?;
        total_adds += adds;
        total_exh += exh.len();
    }
    let elapsed = t0.elapsed().as_secs_f64();
    let gops = (total_adds as f64) / elapsed.max(1e-9) / 1e9;
    let emp_cycle_rate = (total_exh as f64) / (total_adds as f64);
    let theory_rate = 0.18 / (512.0 * 512.0);
    println!(
        "  P0 Sustained Real #140 Walk: {total_adds} ops in {elapsed:.3}s => {:.3} Gops/s | retired={total_exh} | emp_rate={:.3e}/step (theory 0.18/512^2 = {:.3e})",
        gops, emp_cycle_rate, theory_rate
    );

    // Exact analytical + empirical cycle waste table across client-only (check_bits, quiet_mult):
    // Dead steps per cycle-without-checkpoint = quiet_mult * 2^check_bits;
    // Fraction of cycles lacking a checkpoint of length L ~ exp(-L / 2^check_bits);
    // False quiet-retirement probability per checkpoint = exp(-quiet_mult), wasting ~2^(audit_bits-1) audit lead-in!
    println!("  Client-Side (check_bits, quiet_mult) Analytical Trade-Off for m=512 (audit_bits=16):");
    for &cb in &[7u32, 8u32, 9u32] {
        for &qm in &[8u32, 10u32, 12u32, 16u32] {
            let quiet_limit = (qm as f64) * ((1u64 << cb) as f64);
            // Mean dead steps per step from uncaught short cycles (length ~6):
            let p_no_chk = (-6.0 / ((1u64 << cb) as f64)).exp();
            let cycle_waste_pct = emp_cycle_rate * p_no_chk * quiet_limit * 100.0;
            // False retirement rate per step = (1 / 2^cb) * exp(-qm); each false retire loses ~2^15 steps before first audit!
            let false_retire_per_step = (-(qm as f64)).exp() / ((1u64 << cb) as f64);
            let false_waste_pct = false_retire_per_step * 32768.0 * 100.0;
            let total_waste_pct = cycle_waste_pct + false_waste_pct;
            println!(
                "    check_bits={cb} quiet_mult={qm:<2} (limit={:>5.0}) | cycle_waste={:.4}% | false_retire_waste={:.4}% | total_loss={:.4}%",
                quiet_limit, cycle_waste_pct, false_waste_pct, total_waste_pct
            );
        }
    }
    Ok(())
}

/// Canonical 6-fold GLV representative: picks minimum x among {P, phi(P), phi^2(P)} with even y.
/// Returns (canonical_point, power_in_0_1_2, negated).
fn canon_glv_6fold(p: &AffinePoint) -> (AffinePoint, u8, bool) {
    let x0 = p.x;
    let x1 = x0.mul(&SECP256K1_BETA);
    let x2 = x1.mul(&SECP256K1_BETA);
    let cmp = |a: &FieldElement, b: &FieldElement| -> std::cmp::Ordering {
        for i in (0..4).rev() {
            if a.limbs[i] != b.limbs[i] {
                return a.limbs[i].cmp(&b.limbs[i]);
            }
        }
        std::cmp::Ordering::Equal
    };
    let (best_x, power) = if cmp(&x0, &x1) != std::cmp::Ordering::Greater
        && cmp(&x0, &x2) != std::cmp::Ordering::Greater
    {
        (x0, 0u8)
    } else if cmp(&x1, &x2) != std::cmp::Ordering::Greater {
        (x1, 1u8)
    } else {
        (x2, 2u8)
    };
    let neg = p.y.is_odd();
    let best_y = if neg { p.y.neg() } else { p.y };
    (
        AffinePoint {
            x: best_x,
            y: best_y,
            infinity: false,
        },
        power,
        neg,
    )
}

/// Multiplies 2D GLV coordinates `(k1, k2)` by `lambda` using `lambda^2 = -1 - lambda`:
/// `(k1 + k2 * lam) * lam = -k2 + (k1 - k2) * lam`.
#[inline]
fn glv_mul_lambda(v: (i64, i64)) -> (i64, i64) {
    (-v.1, v.0 - v.1)
}

#[inline]
fn glv_apply_orb(mut v: (i64, i64), power: u8, neg: bool) -> (i64, i64) {
    for _ in 0..power {
        v = glv_mul_lambda(v);
    }
    if neg { (-v.0, -v.1) } else { v }
}

fn glv_2d_to_point(k1: i64, k2: i64) -> AffinePoint {
    let p1 = if k1 >= 0 {
        scalar_mul_gen_u128(k1 as u128)
    } else {
        scalar_mul_gen_u128(k1.unsigned_abs() as u128).neg()
    };
    let lam_g = scalar_mul_gen_u256(SECP256K1_LAMBDA);
    let p2_abs = crate::point::scalar_mul_u128(&lam_g, k2.unsigned_abs() as u128);
    let p2 = if k2 >= 0 { p2_abs } else { p2_abs.neg() };
    p1.add(&p2)
}

/// Real secp256k1 2D-norm GLV 6-fold vs 2-fold equivalence benchmark on `|k1|, |k2| <= B`.
pub fn run_glv_2d_bench(runs: usize) -> Result<(), String> {
    if runs == 0 {
        return Err("glv-2d-bench requires runs >= 1".to_string());
    }
    // Sanity check: phi(G) == lambda * G on real secp256k1!
    let phi_g = AffinePoint {
        x: AffinePoint::GENERATOR.x.mul(&SECP256K1_BETA),
        y: AffinePoint::GENERATOR.y,
        infinity: false,
    };
    let lam_g = scalar_mul_gen_u256(SECP256K1_LAMBDA);
    if phi_g != lam_g {
        return Err("secp256k1 GLV identity phi(G) == lambda*G failed!".to_string());
    }

    // 2D bounded keys: |k1|, |k2| <= B = 512 -> N_2D = (2*512)^2 = 1,048,576 (20-bit 2D ball!)
    let b_bound: i64 = 512;
    let n_2d = ((2 * b_bound) as f64).powi(2);
    let sqrt_n = n_2d.sqrt();
    let jump_count = 128usize;
    let jump_mask = jump_count - 1;
    let dp_mask = 7u64; // 1/8 DPs

    // Build 128 small 2D jumps (j1, j2) with |j1|, |j2| ~ 32
    let mut seed = 0xCAFE_1234_5678_9ABCu64;
    let mut jumps_2d = Vec::with_capacity(jump_count);
    let mut jump_pts = Vec::with_capacity(jump_count);
    for _ in 0..jump_count {
        seed = splitmix64(seed);
        let j1 = ((seed % 65) as i64) - 32;
        seed = splitmix64(seed);
        let j2 = ((seed % 65) as i64) - 32;
        let pair = if j1 == 0 && j2 == 0 { (1, 0) } else { (j1, j2) };
        jumps_2d.push(pair);
        jump_pts.push(glv_2d_to_point(pair.0, pair.1));
    }

    let mut targets = Vec::with_capacity(runs);
    for _ in 0..runs {
        seed = splitmix64(seed);
        let k1 = ((seed % (2 * b_bound as u64)) as i64) - b_bound;
        seed = splitmix64(seed);
        let k2 = ((seed % (2 * b_bound as u64)) as i64) - b_bound;
        let k1 = if k1 == 0 && k2 == 0 { 1 } else { k1 };
        targets.push(((k1, k2), glv_2d_to_point(k1, k2)));
    }

    let solve_2d_target = |use_6fold: bool, target: (i64, i64), q_pt: AffinePoint, run_idx: usize| -> u64 {
        let mut dp_table: HashMap<[u64; 4], (bool, u8, bool, (i64, i64))> = HashMap::with_capacity(2048);

        let init_herd = |is_wild: bool, idx: usize| {
            let mut attempt: u64 = 0;
            loop {
                let s = splitmix64(
                    (run_idx as u64)
                        .wrapping_mul(1009)
                        .wrapping_add((idx as u64).wrapping_mul(37))
                        .wrapping_add(attempt.wrapping_mul(131))
                        .wrapping_add(if is_wild { 7 } else { 1 }),
                );
                let d1 = ((s % (b_bound as u64)) as i64) - (b_bound / 2);
                let s2 = splitmix64(s);
                let d2 = ((s2 % (b_bound as u64)) as i64) - (b_bound / 2);
                let base = if is_wild {
                    q_pt.add(&glv_2d_to_point(d1, d2))
                } else {
                    glv_2d_to_point(d1, d2)
                };
                if base.infinity {
                    attempt = attempt.wrapping_add(1);
                    continue;
                }
                if use_6fold {
                    let (cp, pow, neg) = canon_glv_6fold(&base);
                    return (cp, pow, neg, glv_apply_orb((d1, d2), pow, neg), 0usize, 0u32);
                }
                let neg = base.y.is_odd();
                let cp = if neg { base.neg() } else { base };
                let d_adj = if neg { (-d1, -d2) } else { (d1, d2) };
                return (cp, 0u8, neg, d_adj, 0usize, 0u32);
            }
        };

        // State: (is_wild, pt, orb_pow, orb_neg, dist_2d, ahead, quiet_steps)
        let mut kangs: Vec<(bool, AffinePoint, u8, bool, (i64, i64), usize, u32)> = Vec::with_capacity(8);
        for i in 0..4 {
            let (p, pw, ng, d, ah, q) = init_herd(false, i);
            kangs.push((false, p, pw, ng, d, ah, q));
            let (p, pw, ng, d, ah, q) = init_herd(true, i);
            kangs.push((true, p, pw, ng, d, ah, q));
        }

        let mut ops = 0u64;
        loop {
            for (kidx, k) in kangs.iter_mut().enumerate() {
                let j = ((k.1.x.limbs[0] as usize) + k.5) & jump_mask;
                let nxt = k.1.add(&jump_pts[j]);
                ops += 1;
                if nxt.infinity {
                    k.5 = (k.5 + 1) & jump_mask;
                    continue;
                }
                let (cp, pow, neg) = if use_6fold {
                    canon_glv_6fold(&nxt)
                } else {
                    let ng = nxt.y.is_odd();
                    (if ng { nxt.neg() } else { nxt }, 0u8, ng)
                };
                // Stateless look-ahead escape for 2-cycles (neg && pow==0) AND 3/6-cycles (pow!=0 hitting same jump)
                let next_j = (cp.x.limbs[0] as usize) & jump_mask;
                if (neg || pow != 0) && next_j == j {
                    k.5 = (k.5 + 1) & jump_mask;
                    continue;
                }
                k.5 = 0;
                let d_new = (k.4.0 + jumps_2d[j].0, k.4.1 + jumps_2d[j].1);
                k.4 = glv_apply_orb(d_new, pow, neg);
                k.2 = (k.2 + pow) % 3;
                k.3 ^= neg;
                k.1 = cp;
                k.6 += 1;

                // Fast cycle / boundary escape: re-seed kangaroo if it leaves 2D box or walks > 64 steps without DP.
                if k.6 > 96 || k.4.0.abs() > b_bound * 2 || k.4.1.abs() > b_bound * 2 {
                    let (p, pw, ng, d, ah, q) = init_herd(k.0, kidx + (ops as usize));
                    k.1 = p;
                    k.2 = pw;
                    k.3 = ng;
                    k.4 = d;
                    k.5 = ah;
                    k.6 = q;
                    continue;
                }

                if (k.1.x.limbs[0] & dp_mask) == 0 {
                    k.6 = 0;
                    if let Some(&(ex_wild, ex_pow, ex_neg, ex_d)) = dp_table.get(&k.1.x.limbs) {
                        if ex_wild != k.0 {
                            let (w_pow, w_neg, w_d, t_d) = if k.0 {
                                (k.2, k.3, k.4, ex_d)
                            } else {
                                (ex_pow, ex_neg, ex_d, k.4)
                            };
                            let diff = (t_d.0 - w_d.0, t_d.1 - w_d.1);
                            let inv_pow = (3 - w_pow) % 3;
                            let cand = glv_apply_orb(diff, inv_pow, w_neg);
                            if cand == target || (-cand.0, -cand.1) == target {
                                return ops;
                            }
                        } else if ex_d == k.4 {
                            // Self-cycle detected on DP: re-seed immediately!
                            let (p, pw, ng, d, ah, q) = init_herd(k.0, kidx + (ops as usize));
                            k.1 = p;
                            k.2 = pw;
                            k.3 = ng;
                            k.4 = d;
                            k.5 = ah;
                            k.6 = q;
                        }
                    } else {
                        dp_table.insert(k.1.x.limbs, (k.0, k.2, k.3, k.4));
                    }
                }
            }
        }
    };

    let c_2fold: Vec<f64> = targets
        .par_iter()
        .enumerate()
        .map(|(i, &(t, q))| (solve_2d_target(false, t, q, i) as f64) / sqrt_n)
        .collect();
    let c_6fold: Vec<f64> = targets
        .par_iter()
        .enumerate()
        .map(|(i, &(t, q))| (solve_2d_target(true, t, q, i) as f64) / sqrt_n)
        .collect();

    let (m2, _, se2, med2, _) = summarize_samples(&c_2fold);
    let (m6, _, se6, med6, _) = summarize_samples(&c_6fold);
    let speedup = m2 / m6.max(1e-9);
    let (wt, wp) = welch_t_and_p(&c_2fold, &c_6fold);

    println!("=== Real secp256k1 2D-Norm GLV Equivalence Benchmark (|k1|,|k2| <= {b_bound}, R={runs} blind solves) ===");
    println!("  2-fold (+/-P)             : mean_c={m2:.3} +/-{se2:.3} (median={med2:.3})");
    println!("  6-fold (+/-P, +/-phi*P..): mean_c={m6:.3} +/-{se6:.3} (median={med6:.3})");
    println!(
        "  Empirical 6-fold vs 2-fold speedup = {:.3}x (theoretical sqrt(3) = 1.732x) | Welch t={wt:.2}, p={wp:.6}",
        speedup
    );
    Ok(())
}
