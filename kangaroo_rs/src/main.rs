mod field;
mod hash160;
mod kangaroo_common;
mod kangaroo_cpu;
mod kangaroo_cuda;
mod kangaroo_gpu;
mod p71_cuda;
mod p71_ptx;
mod point;
mod ptx_gen;

use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::hash160::{decode_p2pkh_address, private_key_to_compressed_wif};
use crate::kangaroo_common::KangarooMode;
use crate::kangaroo_cpu::{SolveMetrics, solve_cpu};
use crate::kangaroo_cuda::CudaKangarooEngine;
use crate::kangaroo_gpu::GpuKangarooEngine;
use crate::p71_cuda::{
    DEFAULT_P71_BLOCKS, DEFAULT_P71_HALF_WINDOW, DEFAULT_P71_STEPS_PER_DISPATCH, P71CudaEngine,
};
use crate::point::AffinePoint;

const DEFAULT_DATASET_REL_PATH: &str = "../data/puzzles_verified.json";
const DEFAULT_BENCH_OUT_REL_PATH: &str = "../reports/kangaroo_benchmark.json";

#[derive(Deserialize)]
struct VerifiedPuzzleRecord {
    bits: u32,
    address: String,
    range_start_hex: String,
    range_end_hex: String,
    private_key_hex: Option<String>,
    public_key_hex: Option<String>,
}

#[derive(Serialize)]
struct BenchmarkEntry {
    bits: u32,
    backend: String,
    mode: String,
    verified_match_ground_truth: bool,
    recovered_key_hex: String,
    elapsed_seconds: f64,
    total_ops: u64,
    ops_per_second: f64,
    sqrt_n: f64,
    empirical_constant_c: f64,
    total_dps: u64,
    dp_bits: u32,
    num_kangaroos: usize,
}

#[derive(Serialize)]
struct GpuThroughputSummary {
    adapter: String,
    num_workgroups: u32,
    steps_per_dispatch: u32,
    dispatches: u32,
    total_ec_ops: u64,
    elapsed_seconds: f64,
    mops_per_second: f64,
}

#[derive(Serialize)]
struct BenchmarkSuiteReport {
    gpu_pure_throughput: GpuThroughputSummary,
    cuda_ptx_throughput: Option<GpuThroughputSummary>,
    puzzle_solves: Vec<BenchmarkEntry>,
}

fn load_puzzles(path: &PathBuf) -> Result<Vec<VerifiedPuzzleRecord>, String> {
    let raw = fs::read_to_string(path)
        .map_err(|e| format!("Failed reading verified dataset {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("Invalid dataset JSON: {e}"))
}

fn solve_single_puzzle(
    puzzle: &VerifiedPuzzleRecord,
    backend: &str,
    mode: KangarooMode,
    gpu_engine: Option<&GpuKangarooEngine>,
    cuda_engine: Option<&CudaKangarooEngine>,
) -> Result<BenchmarkEntry, String> {
    let pubkey_hex = puzzle
        .public_key_hex
        .as_deref()
        .ok_or_else(|| format!("Puzzle #{} has no exposed public key", puzzle.bits))?;
    let target_pubkey = AffinePoint::from_compressed_hex(pubkey_hex)?;
    let range_start = u128::from_str_radix(&puzzle.range_start_hex, 16)
        .map_err(|e| format!("Invalid range_start_hex: {e}"))?;
    let range_end = u128::from_str_radix(&puzzle.range_end_hex, 16)
        .map_err(|e| format!("Invalid range_end_hex: {e}"))?;

    let metrics: SolveMetrics = match backend {
        "cpu" => solve_cpu(puzzle.bits, range_start, range_end, target_pubkey, mode, None)?,
        "gpu" => {
            let engine = gpu_engine.ok_or_else(|| "WGPU engine not initialized".to_string())?;
            engine.solve(puzzle.bits, range_start, range_end, target_pubkey, mode, None)?
        }
        "cuda" => {
            let engine = cuda_engine.ok_or_else(|| "CUDA PTX engine not initialized".to_string())?;
            engine.solve(puzzle.bits, range_start, range_end, target_pubkey, mode, None)?
        }
        other => return Err(format!("Unsupported backend '{other}' (use 'cpu', 'gpu', or 'cuda')")),
    };

    let matched = match &puzzle.private_key_hex {
        Some(expected) => expected.eq_ignore_ascii_case(&metrics.recovered_key_hex),
        None => true,
    };
    if !matched {
        return Err(format!(
            "CRITICAL MISMATCH on puzzle #{}: recovered={} expected={:?}",
            puzzle.bits, metrics.recovered_key_hex, puzzle.private_key_hex
        ));
    }

    Ok(BenchmarkEntry {
        bits: metrics.bits,
        backend: metrics.backend,
        mode: metrics.mode,
        verified_match_ground_truth: matched,
        recovered_key_hex: metrics.recovered_key_hex,
        elapsed_seconds: metrics.elapsed_seconds,
        total_ops: metrics.total_ops,
        ops_per_second: metrics.ops_per_second,
        sqrt_n: metrics.sqrt_n,
        empirical_constant_c: metrics.empirical_constant_c,
        total_dps: metrics.total_dps,
        dp_bits: metrics.dp_bits,
        num_kangaroos: metrics.num_kangaroos,
    })
}

fn run_benchmark_suite(puzzles: &[VerifiedPuzzleRecord]) -> Result<(), String> {
    println!("Initializing RTX 4070 CUDA PTX sm_89 + wgpu DX12 engines...");
    let cuda_engine = CudaKangarooEngine::new()?;
    let gpu_engine = GpuKangarooEngine::new()?;

    println!("=== 1. Pure Kernel Throughput: WGSL (DX12) vs Native CUDA PTX (sm_89) ===");
    let (w_adapter, w_ops, w_sec, w_rate) = gpu_engine.benchmark_throughput(128, 128, 8)?;
    let w_mops = w_rate / 1e6;
    println!("WGSL DX12 : {w_adapter} | {w_ops} EC ops in {w_sec:.3}s => {w_mops:.2} Mops/s");

    let (c_adapter, c_ops, c_sec, c_rate) = cuda_engine.benchmark_throughput(92, 26, 256, 4)?;
    let c_mops = c_rate / 1e6;
    println!(
        "CUDA PTX  : {c_adapter} | {c_ops} EC ops in {c_sec:.3}s => {c_mops:.2} Mops/s ({:.2}x vs WGSL)",
        c_mops / w_mops.max(1e-9)
    );

    let gpu_summary = GpuThroughputSummary {
        adapter: w_adapter,
        num_workgroups: 128,
        steps_per_dispatch: 128,
        dispatches: 8,
        total_ec_ops: w_ops,
        elapsed_seconds: w_sec,
        mops_per_second: w_mops,
    };
    let cuda_summary = GpuThroughputSummary {
        adapter: c_adapter,
        num_workgroups: 92,
        steps_per_dispatch: 256,
        dispatches: 4,
        total_ec_ops: c_ops,
        elapsed_seconds: c_sec,
        mops_per_second: c_mops,
    };

    println!("\n=== 2. Real Bitcoin Puzzle Blind-Solve Validation & Constant c = Ops / sqrt(N) ===");
    let mut results = Vec::new();
    let test_plan: &[(&str, KangarooMode, &[u32])] = &[
        ("cpu", KangarooMode::ThreeKangaroo, &[36, 40]),
        ("cpu", KangarooMode::SotaEquivalence, &[36, 40]),
        ("gpu", KangarooMode::ThreeKangaroo, &[40, 48, 56]),
        ("cuda", KangarooMode::ThreeKangaroo, &[40, 48, 56]),
        ("cuda", KangarooMode::SotaEquivalence, &[40, 48, 52, 56, 60, 64, 65, 70]),
    ];

    for (backend, mode, bit_list) in test_plan {
        for &bits in *bit_list {
            let puzzle = puzzles
                .iter()
                .find(|p| p.bits == bits)
                .ok_or_else(|| format!("Puzzle #{bits} missing from dataset"))?;
            let entry = solve_single_puzzle(puzzle, backend, *mode, Some(&gpu_engine), Some(&cuda_engine))?;
            println!(
                "Puzzle #{:<2} ({}) | {:<32} | {:<14} | key={:<17} | {:>7.3}s | {:>7.2} Mops/s | c={:.2} | DPs={} (dp={})",
                entry.bits,
                &puzzle.address[..10],
                entry.backend,
                entry.mode,
                entry.recovered_key_hex,
                entry.elapsed_seconds,
                entry.ops_per_second / 1e6,
                entry.empirical_constant_c,
                entry.total_dps,
                entry.dp_bits,
            );
            results.push(entry);
        }
    }

    let report = BenchmarkSuiteReport {
        gpu_pure_throughput: gpu_summary,
        cuda_ptx_throughput: Some(cuda_summary),
        puzzle_solves: results,
    };
    let out_path = PathBuf::from(DEFAULT_BENCH_OUT_REL_PATH);
    if let Some(parent) = out_path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("Failed creating reports dir: {e}"))?;
    }
    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed serializing benchmark JSON: {e}"))?;
    fs::write(&out_path, json)
        .map_err(|e| format!("Failed writing benchmark report {}: {e}", out_path.display()))?;
    println!("\nBenchmark saved -> {}", out_path.display());
    Ok(())
}

#[derive(Serialize)]
struct P71RangeHit {
    target_index: usize,
    address: String,
    private_key_hex: String,
    wif: String,
}

#[derive(Serialize)]
struct P71RangeReport {
    device: String,
    range_start_hex: String,
    range_end_hex: String,
    targets_count: usize,
    keys_checked: u64,
    elapsed_seconds: f64,
    gkeys_per_second: f64,
    found: Vec<P71RangeHit>,
}

fn parse_hex_u128(raw: &str) -> Result<u128, String> {
    let trimmed = raw.trim().trim_start_matches("0x").trim_start_matches("0X");
    u128::from_str_radix(trimmed, 16)
        .map_err(|e| format!("Invalid hex integer '{raw}': {e}"))
}

fn run_p71_range_command(args: &[String]) -> Result<(), String> {
    let start_raw = args
        .get(2)
        .ok_or_else(|| "Usage: kangaroo_rs p71-range <start_hex> <end_hex> <addr1[,addr2,...]>".to_string())?;
    let end_raw = args
        .get(3)
        .ok_or_else(|| "Usage: kangaroo_rs p71-range <start_hex> <end_hex> <addr1[,addr2,...]>".to_string())?;
    let addrs_raw = args
        .get(4)
        .ok_or_else(|| "Usage: kangaroo_rs p71-range <start_hex> <end_hex> <addr1[,addr2,...]>".to_string())?;

    let range_start = parse_hex_u128(start_raw)?;
    let range_end = parse_hex_u128(end_raw)?;
    let addresses: Vec<String> = addrs_raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    if addresses.is_empty() {
        return Err("At least one P2PKH target address is required".to_string());
    }

    let mut target_hashes = Vec::with_capacity(addresses.len());
    for addr in &addresses {
        target_hashes.push(decode_p2pkh_address(addr)?);
    }

    let engine = P71CudaEngine::new()?;
    let (hits, checked, elapsed) = engine.scan_contiguous_multi_target(
        &target_hashes,
        range_start,
        range_end,
        false,
        DEFAULT_P71_BLOCKS,
        DEFAULT_P71_HALF_WINDOW,
        DEFAULT_P71_STEPS_PER_DISPATCH,
    )?;

    let found: Vec<P71RangeHit> = hits
        .into_iter()
        .map(|(tidx, key)| P71RangeHit {
            target_index: tidx,
            address: addresses[tidx].clone(),
            private_key_hex: format!("{key:x}"),
            wif: private_key_to_compressed_wif(key),
        })
        .collect();

    let report = P71RangeReport {
        device: engine.device_name.clone(),
        range_start_hex: format!("{range_start:x}"),
        range_end_hex: format!("{range_end:x}"),
        targets_count: addresses.len(),
        keys_checked: checked,
        elapsed_seconds: elapsed,
        gkeys_per_second: (checked as f64) / elapsed.max(1e-9) / 1e9,
        found,
    };
    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed serializing p71-range JSON: {e}"))?;
    println!("{json}");
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("benchmark");
    if matches!(cmd, "-h" | "--help" | "help") {
        println!(
            "Usage: kangaroo_rs [benchmark | ptx-tune | dump-ptx | solve <bits> <cpu|gpu|cuda> <standard|three|sota> | p71-tune | p71-solve <bits> | p71-scan [seconds] | p71-range <start_hex> <end_hex> <addr1[,addr2,...]> | dump-p71-ptx]"
        );
        return;
    }
    if cmd == "p71-range" {
        if let Err(err) = run_p71_range_command(&args) {
            eprintln!("ERROR: {err}");
            std::process::exit(1);
        }
        return;
    }

    let dataset_path = PathBuf::from(DEFAULT_DATASET_REL_PATH);
    let puzzles = match load_puzzles(&dataset_path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
    };

    let result = match cmd {
        "benchmark" => run_benchmark_suite(&puzzles),
        "dump-ptx" => {
            let ptx = crate::ptx_gen::generate_inline_ptx();
            fs::write("target/generated_inline.ptx", ptx)
                .map_err(|e| format!("Failed writing generated_inline.ptx: {e}"))
        }
        "dump-p71-ptx" => {
            let ptx = crate::p71_ptx::generate_p71_ptx();
            fs::write("target/generated_p71.ptx", ptx)
                .map_err(|e| format!("Failed writing generated_p71.ptx: {e}"))
        }
        "p71-tune" => (|| -> Result<(), String> {
            for &reg_cap in &[None, Some(168u32), Some(128u32), Some(96u32)] {
                let engine = P71CudaEngine::with_max_regs(reg_cap)?;
                let cap_label = match reg_cap {
                    Some(r) => format!("maxnreg={r}"),
                    None => "unconstrained (178r)".to_string(),
                };
                println!(
                    "=== P71 CUDA PTX [{cap_label}] [{}] ===",
                    engine.device_name
                );
                for &(blocks, half_win, steps, dispatches) in &[
                    (92u32, 64u32, 32u32, 4u32),
                    (92u32, 80u32, 32u32, 4u32),
                    (92u32, 96u32, 24u32, 4u32),
                    (92u32, 128u32, 16u32, 4u32),
                    (138u32, 48u32, 32u32, 4u32),
                    (138u32, 64u32, 32u32, 4u32),
                    (138u32, 80u32, 24u32, 4u32),
                    (184u32, 48u32, 32u32, 4u32),
                    (184u32, 64u32, 24u32, 4u32),
                    (230u32, 48u32, 32u32, 4u32),
                ] {
                    let mb = ((blocks as f64) * 128.0 * ((half_win + 1) as f64) * 32.0) / (1024.0 * 1024.0);
                    let (keys, sec, rate) = engine.benchmark_throughput(blocks, half_win, steps, dispatches)?;
                    println!(
                        "  blk={blocks:<3} M={half_win:<3} ({:>3} k/win, L2={mb:>4.1} MB) | {keys:>10} keys in {sec:.3}s => {:>7.2} Mkeys/s ({:.3} Gkeys/s)",
                        2 * half_win + 1,
                        rate / 1e6,
                        rate / 1e9,
                    );
                }
            }
            Ok(())
        })(),
        "p71-solve" => (|| -> Result<(), String> {
            let bits: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(32);
            let puzzle = puzzles
                .iter()
                .find(|p| p.bits == bits)
                .ok_or_else(|| format!("Puzzle #{bits} not found"))?;
            let range_start = u128::from_str_radix(&puzzle.range_start_hex, 16)
                .map_err(|e| format!("Invalid range_start_hex: {e}"))?;
            let range_end = u128::from_str_radix(&puzzle.range_end_hex, 16)
                .map_err(|e| format!("Invalid range_end_hex: {e}"))?;
            let target_h160 = decode_p2pkh_address(&puzzle.address)?;
            let engine = P71CudaEngine::new()?;
            let (found, checked, sec) = engine.scan_contiguous_range(
                target_h160,
                range_start,
                range_end,
                DEFAULT_P71_BLOCKS,
                DEFAULT_P71_HALF_WINDOW,
                DEFAULT_P71_STEPS_PER_DISPATCH,
            )?;
            let key = found.ok_or_else(|| {
                format!("Exhausted Puzzle #{bits} ({}) without finding key", puzzle.address)
            })?;
            let key_hex = format!("{key:x}");
            if let Some(expected) = &puzzle.private_key_hex {
                if !expected.eq_ignore_ascii_case(&key_hex) {
                    return Err(format!("Mismatch on #{bits}: got {key_hex}, expected {expected}"));
                }
            }
            println!(
                "Puzzle #{bits} ({}) P2PKH BLIND-SOLVED [address only, zero pubkey] | key=0x{key_hex} | WIF={} | {checked} keys in {sec:.3}s => {:.3} Gkeys/s",
                puzzle.address,
                private_key_to_compressed_wif(key),
                (checked as f64) / sec.max(1e-9) / 1e9,
            );
            Ok(())
        })(),
        "p71-scan" => (|| -> Result<(), String> {
            let max_seconds: u64 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(10);
            let puzzle = puzzles
                .iter()
                .find(|p| p.bits == 71)
                .ok_or_else(|| "Puzzle #71 not found in dataset".to_string())?;
            let range_start = u128::from_str_radix(&puzzle.range_start_hex, 16)
                .map_err(|e| format!("Invalid range_start_hex: {e}"))?;
            let range_end = u128::from_str_radix(&puzzle.range_end_hex, 16)
                .map_err(|e| format!("Invalid range_end_hex: {e}"))?;
            let engine = P71CudaEngine::new()?;
            let _ = engine.scan_random_subranges(
                &puzzle.address,
                range_start,
                range_end,
                max_seconds,
                DEFAULT_P71_BLOCKS,
                DEFAULT_P71_HALF_WINDOW,
                DEFAULT_P71_STEPS_PER_DISPATCH,
            )?;
            Ok(())
        })(),
        "ptx-tune" => (|| -> Result<(), String> {
            let cuda = CudaKangarooEngine::new()?;
            println!("=== 1. SafeGCD Pure ALU Roofline (zero global mem, 5M+1S+6Sub + SafeGCD/batch) ===");
            for &batch in &[8u32, 12u32, 16u32, 24u32, 32u32, 64u32] {
                let rate = cuda.benchmark_alu_ceiling(184, batch, 64)?;
                println!("ALU Ceiling | blk=184 bat={batch:<3} => {:>7.2} Mops/s ({:.3} Gops/s)", rate / 1e6, rate / 1e9);
            }
            println!("=== 2. SafeGCD L2-Resident Kangaroo Sweep (RTX 4070 36 MB L2!) ===");
            for &(blocks, batch, steps, dispatches) in &[
                (92u32, 12u32, 256u32, 4u32),
                (92u32, 16u32, 256u32, 4u32),
                (92u32, 24u32, 256u32, 4u32),
                (138u32, 8u32, 256u32, 4u32),
                (138u32, 12u32, 256u32, 4u32),
                (138u32, 16u32, 256u32, 4u32),
                (184u32, 8u32, 256u32, 4u32),
                (184u32, 12u32, 256u32, 4u32),
                (184u32, 16u32, 256u32, 4u32),
                (184u32, 24u32, 128u32, 4u32),
                (184u32, 32u32, 128u32, 4u32),
            ] {
                let mb = ((blocks as f64) * 128.0 * (batch as f64) * 116.0) / (1024.0 * 1024.0);
                let (name, ops, sec, rate) =
                    cuda.benchmark_throughput(blocks, batch, steps, dispatches)?;
                println!(
                    "{name} | blk={blocks:<3} bat={batch:<2} ({mb:>5.1} MB) | {ops:>10} ops in {sec:.3}s => {:>7.2} Mops/s ({:.3} Gops/s)",
                    rate / 1e6,
                    rate / 1e9,
                );
            }
            Ok(())
        })(),
        "solve" => {
            let bits: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(48);
            let backend = args.get(3).map(String::as_str).unwrap_or("cuda");
            let mode_str = args.get(4).map(String::as_str).unwrap_or("sota");
            let mode = match mode_str {
                "standard" => KangarooMode::Standard2Herd,
                "three" => KangarooMode::ThreeKangaroo,
                _ => KangarooMode::SotaEquivalence,
            };
            let gpu_engine = if backend == "gpu" {
                Some(GpuKangarooEngine::new().unwrap_or_else(|e| {
                    eprintln!("ERROR: {e}");
                    std::process::exit(1);
                }))
            } else {
                None
            };
            let cuda_engine = if backend == "cuda" {
                Some(CudaKangarooEngine::new().unwrap_or_else(|e| {
                    eprintln!("ERROR: {e}");
                    std::process::exit(1);
                }))
            } else {
                None
            };
            match puzzles.iter().find(|p| p.bits == bits) {
                Some(puzzle) => solve_single_puzzle(
                    puzzle,
                    backend,
                    mode,
                    gpu_engine.as_ref(),
                    cuda_engine.as_ref(),
                )
                .map(|entry| {
                    println!("{}", serde_json::to_string_pretty(&entry).unwrap());
                }),
                None => Err(format!("Puzzle #{bits} not found")),
            }
        }
        other => Err(format!(
            "Unknown command '{other}'. Usage: kangaroo_rs [benchmark | solve <bits> <cpu|gpu|cuda> <standard|three|sota>]"
        )),
    };

    if let Err(err) = result {
        eprintln!("ERROR: {err}");
        std::process::exit(1);
    }
}
