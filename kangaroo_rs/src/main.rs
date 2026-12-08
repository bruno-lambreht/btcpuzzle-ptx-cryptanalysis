mod c_bench;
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
mod tw_v3;
mod tw_v3_ptx;

use std::fs;
use std::io::{BufRead, Write};
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::hash160::{decode_p2pkh_address, private_key_to_compressed_wif};
use crate::kangaroo_common::KangarooMode;
use crate::kangaroo_cpu::{SolveMetrics, solve_cpu};
use crate::kangaroo_cuda::{CudaKangarooEngine, list_cuda_devices};
use crate::kangaroo_gpu::GpuKangarooEngine;
use crate::p71_cuda::{
    DEFAULT_P71_BLOCKS, DEFAULT_P71_HALF_WINDOW, DEFAULT_P71_STEPS_PER_DISPATCH, P71CudaEngine,
};
use crate::point::AffinePoint;
use crate::tw_v3::{
    DEFAULT_TW_V3_STEPS_PER_DISPATCH, TwV3Checkpoint, TwV3CudaEngine, TwV3DpWireEntry,
    TwV3JobJson, TwV3JumpTable, TwV3Params, TwV3ParamsJson, load_checkpoint, restore_kangaroos,
    save_checkpoint, seed_fresh_kangaroos, self_check_dps,
};
use crate::tw_v3_ptx::TW_V3_CUDA_BLOCK_SIZE;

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

fn parse_device_ids(spec: Option<&str>) -> Result<Vec<i32>, String> {
    let available = list_cuda_devices()?;
    if available.is_empty() {
        return Err("No CUDA devices detected".to_string());
    }
    let Some(raw) = spec else {
        return Ok(vec![0]);
    };
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("all") {
        return Ok(available.iter().map(|d| d.index).collect());
    }
    let mut ids = Vec::new();
    for part in trimmed.split(',') {
        let idx: i32 = part
            .trim()
            .parse()
            .map_err(|e| format!("Invalid device id '{part}': {e}"))?;
        if !available.iter().any(|d| d.index == idx) {
            return Err(format!("CUDA device #{idx} not found ({} available)", available.len()));
        }
        if !ids.contains(&idx) {
            ids.push(idx);
        }
    }
    if ids.is_empty() {
        return Err("Empty device list".to_string());
    }
    Ok(ids)
}

fn run_p71_range_command(args: &[String]) -> Result<(), String> {
    let start_raw = args
        .get(2)
        .ok_or_else(|| "Usage: kangaroo_rs p71-range <start_hex> <end_hex> <addr1[,addr2,...]> [--device 0|0,1|all]".to_string())?;
    let end_raw = args
        .get(3)
        .ok_or_else(|| "Usage: kangaroo_rs p71-range <start_hex> <end_hex> <addr1[,addr2,...]> [--device 0|0,1|all]".to_string())?;
    let addrs_raw = args
        .get(4)
        .ok_or_else(|| "Usage: kangaroo_rs p71-range <start_hex> <end_hex> <addr1[,addr2,...]> [--device 0|0,1|all]".to_string())?;

    let mut device_spec: Option<&str> = None;
    let mut idx = 5usize;
    while idx < args.len() {
        if args[idx] == "--device" || args[idx] == "--devices" {
            let val = args
                .get(idx + 1)
                .ok_or_else(|| format!("Missing value for {}", args[idx]))?;
            device_spec = Some(val.as_str());
            idx += 2;
        } else {
            return Err(format!("Unknown p71-range argument '{}'", args[idx]));
        }
    }
    let device_ids = parse_device_ids(device_spec)?;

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

    let started = std::time::Instant::now();
    let total_span = range_end
        .checked_sub(range_start)
        .and_then(|d| d.checked_add(1))
        .ok_or_else(|| "Invalid range: end < start or u128 span overflow".to_string())?;
    let n_gpus = device_ids.len() as u128;
    let per_gpu = total_span.div_ceil(n_gpus);

    let mut gpu_results: Vec<Result<(String, Vec<(usize, u128)>, u64), String>> = Vec::new();
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(device_ids.len());
        for (slot, &dev_id) in device_ids.iter().enumerate() {
            let Some(offset) = (slot as u128).checked_mul(per_gpu) else {
                continue;
            };
            let Some(sub_start) = range_start.checked_add(offset) else {
                continue;
            };
            if sub_start > range_end {
                continue;
            }
            let sub_end = sub_start.saturating_add(per_gpu - 1).min(range_end);
            let hashes_ref = &target_hashes;
            handles.push(s.spawn(move || -> Result<(String, Vec<(usize, u128)>, u64), String> {
                let engine = P71CudaEngine::for_device(dev_id, None)?;
                let blocks = ((engine.sm_count.max(1) as u32) * 5).max(1);
                let (hits, checked, _elapsed) = engine.scan_contiguous_multi_target(
                    hashes_ref,
                    sub_start,
                    sub_end,
                    false,
                    blocks,
                    DEFAULT_P71_HALF_WINDOW,
                    DEFAULT_P71_STEPS_PER_DISPATCH,
                )?;
                Ok((format!("#{}:{}", engine.device_id, engine.device_name), hits, checked))
            }));
        }
        for h in handles {
            match h.join() {
                Ok(res) => gpu_results.push(res),
                Err(_) => gpu_results.push(Err("GPU worker thread panicked".to_string())),
            }
        }
    });

    let elapsed = started.elapsed().as_secs_f64();
    let mut device_names = Vec::new();
    let mut all_hits: Vec<(usize, u128)> = Vec::new();
    let mut total_checked: u64 = 0;
    for res in gpu_results {
        let (dev_label, hits, checked) = res?;
        device_names.push(dev_label);
        total_checked = total_checked.saturating_add(checked);
        for hit in hits {
            if !all_hits.contains(&hit) {
                all_hits.push(hit);
            }
        }
    }

    let found: Vec<P71RangeHit> = all_hits
        .into_iter()
        .map(|(tidx, key)| P71RangeHit {
            target_index: tidx,
            address: addresses[tidx].clone(),
            private_key_hex: format!("{key:x}"),
            wif: private_key_to_compressed_wif(key),
        })
        .collect();

    let report = P71RangeReport {
        device: device_names.join(" + "),
        range_start_hex: format!("{range_start:x}"),
        range_end_hex: format!("{range_end:x}"),
        targets_count: addresses.len(),
        keys_checked: total_checked,
        elapsed_seconds: elapsed,
        gkeys_per_second: (total_checked as f64) / elapsed.max(1e-9) / 1e9,
        found,
    };
    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| format!("Failed serializing p71-range JSON: {e}"))?;
    println!("{json}");
    Ok(())
}

#[derive(Deserialize)]
#[serde(tag = "cmd", rename_all = "snake_case")]
enum TwV3ServeCommand {
    RunMs {
        ms: u64,
        #[serde(default)]
        steps_per_dispatch: Option<u32>,
    },
    Reseed {
        indices: Vec<usize>,
    },
    Checkpoint,
    Quit,
}

fn run_tw_v3_capacity_command(args: &[String]) -> Result<(), String> {
    let mut device_id = 0i32;
    let mut max_k = 16_777_216u64;
    let mut idx = 2usize;
    while idx < args.len() {
        if args[idx] == "--device" {
            let raw = args
                .get(idx + 1)
                .ok_or_else(|| "Missing value for --device".to_string())?;
            device_id = raw.parse().map_err(|e| format!("Invalid --device '{raw}': {e}"))?;
            idx += 2;
        } else if args[idx] == "--max-kangaroos" {
            let raw = args
                .get(idx + 1)
                .ok_or_else(|| "Missing value for --max-kangaroos".to_string())?;
            max_k = raw.parse().map_err(|e| format!("Invalid --max-kangaroos '{raw}': {e}"))?;
            idx += 2;
        } else {
            return Err(format!("Unknown tw-v3-capacity argument '{}'", args[idx]));
        }
    }
    let engine = TwV3CudaEngine::for_device(device_id)?;
    let (blocks, batch) = engine.recommended_geometry(max_k);
    let kangaroos = (blocks as u64) * (TW_V3_CUDA_BLOCK_SIZE as u64) * (batch as u64);
    let out = serde_json::json!({
        "device_id": engine.device_id,
        "device_name": engine.device_name,
        "sm_count": engine.sm_count,
        "blocks": blocks,
        "batch": batch,
        "kangaroos": kangaroos,
    });
    println!("{out}");
    Ok(())
}

fn run_tw_v3_bench_command(args: &[String]) -> Result<(), String> {
    let device_id: i32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(0);
    let engine = TwV3CudaEngine::for_device(device_id)?;
    println!(
        "=== Puzzle #140 tw-v3 Shared Kangaroo PTX Sweep (512 jumps in 40 KB smem) [{}] ===",
        engine.device_name
    );
    let sm = engine.sm_count.max(1) as u32;
    let configs = [
        (sm, 32u32, 256u32, 4u32),
        (sm, 44u32, 256u32, 4u32),
        (sm * 2, 16u32, 256u32, 4u32),
        (sm * 2, 20u32, 256u32, 4u32),
        (sm * 2, 22u32, 256u32, 4u32),
        (sm * 2, 24u32, 256u32, 4u32),
        (sm * 2, 26u32, 256u32, 4u32),
        (sm * 2, 32u32, 128u32, 4u32),
    ];
    for (blocks, batch, steps, dispatches) in configs {
        let n_k = (blocks as u64) * (TW_V3_CUDA_BLOCK_SIZE as u64) * (batch as u64);
        let hot_mb = ((n_k as f64) * 120.0) / (1024.0 * 1024.0);
        let (adds, sec, rate) = engine.benchmark_throughput(blocks, batch, steps, dispatches, 512)?;
        println!(
            "  tw-v3 blk={blocks:<3} bat={batch:<2} (K={n_k:>7}, hotL2={hot_mb:>4.1} MB) | {adds:>10} ops in {sec:.3}s => {:>7.2} Mops/s ({:.3} Gops/s)",
            rate / 1e6,
            rate / 1e9,
        );
    }
    Ok(())
}

fn run_tw_v3_serve_command(args: &[String]) -> Result<(), String> {
    let params_path = args
        .get(2)
        .ok_or_else(|| "Usage: kangaroo_rs tw-v3-serve <params.json> <job.json> <checkpoint.bin> [--device <id>]".to_string())?;
    let job_path = args
        .get(3)
        .ok_or_else(|| "Usage: kangaroo_rs tw-v3-serve <params.json> <job.json> <checkpoint.bin> [--device <id>]".to_string())?;
    let checkpoint_path = PathBuf::from(
        args.get(4)
            .ok_or_else(|| "Usage: kangaroo_rs tw-v3-serve <params.json> <job.json> <checkpoint.bin> [--device <id>]".to_string())?,
    );
    let mut device_id = 0i32;
    let mut idx = 5usize;
    while idx < args.len() {
        if args[idx] == "--device" {
            let raw = args
                .get(idx + 1)
                .ok_or_else(|| "Missing value for --device".to_string())?;
            device_id = raw.parse().map_err(|e| format!("Invalid --device '{raw}': {e}"))?;
            idx += 2;
        } else {
            return Err(format!("Unknown tw-v3-serve argument '{}'", args[idx]));
        }
    }

    let params_raw = fs::read_to_string(params_path)
        .map_err(|e| format!("Failed reading params file '{params_path}': {e}"))?;
    let params_json: TwV3ParamsJson = serde_json::from_str(&params_raw)
        .map_err(|e| format!("Invalid params JSON '{params_path}': {e}"))?;
    let job_raw = fs::read_to_string(job_path)
        .map_err(|e| format!("Failed reading job file '{job_path}': {e}"))?;
    let job_json: TwV3JobJson = serde_json::from_str(&job_raw)
        .map_err(|e| format!("Invalid job JSON '{job_path}': {e}"))?;

    let params = TwV3Params::from_json(&params_json)?;
    let table = TwV3JumpTable::build(&params.jump_distances)?;
    let base = AffinePoint::from_compressed_hex(&job_json.base_point)?;

    let engine = TwV3CudaEngine::for_device(device_id)?;
    let cap = job_json.kangaroos.min(params_json.max_kangaroos_per_job);
    let min_gpu_kangaroos = TW_V3_CUDA_BLOCK_SIZE as u64;
    if cap < min_gpu_kangaroos {
        return Err(format!(
            "Job kangaroo cap ({cap}) is below minimum single-block CUDA geometry ({min_gpu_kangaroos})"
        ));
    }
    let (blocks, batch) = engine.recommended_geometry(cap);
    let num_kangaroos = (blocks as usize) * (TW_V3_CUDA_BLOCK_SIZE as usize) * (batch as usize);
    if (num_kangaroos as u64) > cap {
        return Err(format!(
            "Selected geometry ({num_kangaroos} kangaroos) exceeds server cap ({cap})"
        ));
    }

    let loaded_ck = load_checkpoint(&checkpoint_path).filter(|c| {
        c.job_id == job_json.job_id
            && c.epoch == job_json.epoch
            && c.base_point.eq_ignore_ascii_case(&job_json.base_point)
    });
    let restored = loaded_ck.is_some();
    let seed_t0 = std::time::Instant::now();
    let initial = match loaded_ck {
        Some(ck) => restore_kangaroos(&base, &ck.kangaroos, num_kangaroos, params.start_bits),
        None => seed_fresh_kangaroos(&base, num_kangaroos, params.start_bits),
    };
    let seed_sec = seed_t0.elapsed().as_secs_f64();

    let mut session = engine.create_session(blocks, batch, &params, &table, &initial)?;
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());
    let ready_msg = serde_json::json!({
        "event": "ready",
        "device_id": engine.device_id,
        "device_name": engine.device_name,
        "sm_count": engine.sm_count,
        "blocks": blocks,
        "batch": batch,
        "kangaroos": num_kangaroos,
        "restored": restored,
        "init_seconds": seed_sec,
    });
    writeln!(out, "{ready_msg}").map_err(|e| format!("stdout write error: {e}"))?;
    out.flush().map_err(|e| format!("stdout flush error: {e}"))?;

    let stdin = std::io::stdin();
    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| format!("stdin read error: {e}"))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cmd: TwV3ServeCommand = serde_json::from_str(trimmed)
            .map_err(|e| format!("Invalid tw-v3-serve command '{trimmed}': {e}"))?;
        match cmd {
            TwV3ServeCommand::RunMs {
                ms,
                steps_per_dispatch,
            } => {
                let steps = steps_per_dispatch.unwrap_or(DEFAULT_TW_V3_STEPS_PER_DISPATCH);
                let target_dur = std::time::Duration::from_millis(ms.max(10));
                let t0 = std::time::Instant::now();
                let mut total_adds = 0u64;
                let mut good_dps: Vec<TwV3DpWireEntry> = Vec::new();
                let mut bad_dp_count = 0usize;
                let mut pending_reseed: Vec<usize> = Vec::new();

                while t0.elapsed() < target_dur {
                    let (dps, exh, adds) = session.step_dispatch(steps)?;
                    total_adds = total_adds.saturating_add(adds);
                    let (good, bad) = self_check_dps(dps, &base, &params, &table);
                    bad_dp_count += bad.len();
                    pending_reseed.extend(exh);
                    pending_reseed.extend(bad);
                    for g in &good {
                        good_dps.push(g.to_wire_entry());
                    }
                }
                let mut reseeded_count = 0usize;
                if !pending_reseed.is_empty() {
                    pending_reseed.sort_unstable();
                    pending_reseed.dedup();
                    let fresh = seed_fresh_kangaroos(&base, pending_reseed.len(), params.start_bits);
                    let updates: Vec<(usize, _)> = pending_reseed.into_iter().zip(fresh).collect();
                    reseeded_count = session.write_kangaroos(&updates)?;
                }
                let elapsed = t0.elapsed().as_secs_f64();
                let msg = serde_json::json!({
                    "event": "step",
                    "adds": total_adds,
                    "elapsed_seconds": elapsed,
                    "gops": (total_adds as f64) / elapsed.max(1e-9) / 1e9,
                    "dps": good_dps,
                    "bad_dps": bad_dp_count,
                    "reseeded": reseeded_count,
                });
                writeln!(out, "{msg}").map_err(|e| format!("stdout write error: {e}"))?;
                out.flush().map_err(|e| format!("stdout flush error: {e}"))?;
            }
            TwV3ServeCommand::Reseed { mut indices } => {
                indices.sort_unstable();
                indices.dedup();
                let fresh = seed_fresh_kangaroos(&base, indices.len(), params.start_bits);
                let updates: Vec<(usize, _)> = indices.into_iter().zip(fresh).collect();
                let cnt = session.write_kangaroos(&updates)?;
                let msg = serde_json::json!({ "event": "reseeded", "count": cnt });
                writeln!(out, "{msg}").map_err(|e| format!("stdout write error: {e}"))?;
                out.flush().map_err(|e| format!("stdout flush error: {e}"))?;
            }
            TwV3ServeCommand::Checkpoint => {
                let dists = session.snapshot_distances()?;
                let ck = TwV3Checkpoint {
                    job_id: job_json.job_id.clone(),
                    epoch: job_json.epoch,
                    base_index: job_json.base_index,
                    base_point: job_json.base_point.clone(),
                    kangaroos: dists,
                };
                save_checkpoint(&checkpoint_path, &ck)?;
                let msg = serde_json::json!({
                    "event": "checkpoint",
                    "saved": true,
                    "kangaroos": ck.kangaroos.len(),
                });
                writeln!(out, "{msg}").map_err(|e| format!("stdout write error: {e}"))?;
                out.flush().map_err(|e| format!("stdout flush error: {e}"))?;
            }
            TwV3ServeCommand::Quit => {
                let dists = session.snapshot_distances()?;
                let ck = TwV3Checkpoint {
                    job_id: job_json.job_id.clone(),
                    epoch: job_json.epoch,
                    base_index: job_json.base_index,
                    base_point: job_json.base_point.clone(),
                    kangaroos: dists,
                };
                save_checkpoint(&checkpoint_path, &ck)?;
                let msg = serde_json::json!({ "event": "bye", "checkpoint_saved": true });
                writeln!(out, "{msg}").map_err(|e| format!("stdout write error: {e}"))?;
                out.flush().map_err(|e| format!("stdout flush error: {e}"))?;
                break;
            }
        }
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(String::as_str).unwrap_or("benchmark");
    if matches!(cmd, "-h" | "--help" | "help") {
        println!(
            "Usage: kangaroo_rs [devices | benchmark | ptx-tune | dump-ptx | dump-p71-ptx | dump-tw-v3-ptx | solve <bits> <cpu|gpu|cuda> <standard|three|sota> | p71-tune | p71-solve <bits> | p71-scan [seconds] | p71-range <start_hex> <end_hex> <addr1[,addr2,...]> [--device 0|0,1|all] | tw-v3-capacity [--device <id>] | tw-v3-bench [device_id] | tw-v3-serve <params.json> <job.json> <checkpoint.bin> [--device <id>]]"
        );
        return;
    }
    if cmd == "devices" {
        match list_cuda_devices() {
            Ok(devs) => {
                for d in devs {
                    println!("CUDA #{}: {} ({} SMs)", d.index, d.name, d.sm_count);
                }
            }
            Err(err) => {
                eprintln!("ERROR: {err}");
                std::process::exit(1);
            }
        }
        return;
    }
    if cmd == "dump-tw-v3-ptx" {
        let ptx = crate::tw_v3_ptx::generate_tw_v3_ptx();
        if let Err(e) = fs::write("target/generated_tw_v3.ptx", ptx) {
            eprintln!("ERROR: Failed writing generated_tw_v3.ptx: {e}");
            std::process::exit(1);
        }
        return;
    }
    if cmd == "tw-v3-capacity" {
        if let Err(err) = run_tw_v3_capacity_command(&args) {
            eprintln!("ERROR: {err}");
            std::process::exit(1);
        }
        return;
    }
    if cmd == "tw-v3-bench" {
        if let Err(err) = run_tw_v3_bench_command(&args) {
            eprintln!("ERROR: {err}");
            std::process::exit(1);
        }
        return;
    }
    if cmd == "tw-v3-serve" {
        if let Err(err) = run_tw_v3_serve_command(&args) {
            eprintln!("ERROR: {err}");
            std::process::exit(1);
        }
        return;
    }
    if cmd == "c-bench" {
        let bits: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(40);
        let runs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(100);
        let out_path = args.get(4).map(PathBuf::from);
        if let Err(err) = crate::c_bench::run_c_bench_suite(bits, runs, out_path.as_deref()) {
            eprintln!("ERROR: {err}");
            std::process::exit(1);
        }
        return;
    }
    if cmd == "c-ab" {
        let bits: u32 = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(44);
        let runs: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(250);
        let out_path = args.get(4).map(PathBuf::from);
        if let Err(err) = crate::c_bench::run_c_ab_validation(bits, runs, out_path.as_deref()) {
            eprintln!("ERROR: {err}");
            std::process::exit(1);
        }
        return;
    }
    if cmd == "tw-v3-cycle-tune" {
        if let Err(err) = crate::c_bench::run_tw_v3_cycle_tune() {
            eprintln!("ERROR: {err}");
            std::process::exit(1);
        }
        return;
    }
    if cmd == "glv-2d-bench" {
        let runs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(40);
        if let Err(err) = crate::c_bench::run_glv_2d_bench(runs) {
            eprintln!("ERROR: {err}");
            std::process::exit(1);
        }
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
            let engine = P71CudaEngine::new()?;
            println!(
                "=== 1. FUSED P71 PTX (178 regs, 0 spills) [{}] ===",
                engine.device_name
            );
            for &(blocks, half_win, steps, dispatches) in &[
                (92u32, 80u32, 32u32, 4u32),
                (92u32, 128u32, 16u32, 4u32),
                (138u32, 64u32, 32u32, 4u32),
                (184u32, 64u32, 24u32, 4u32),
            ] {
                let mb = ((blocks as f64) * 128.0 * ((half_win + 1) as f64) * 32.0) / (1024.0 * 1024.0);
                let (keys, sec, rate) = engine.benchmark_throughput(blocks, half_win, steps, dispatches)?;
                println!(
                    "  FUSED blk={blocks:<3} M={half_win:<3} ({:>3} k/win, L2={mb:>4.1} MB) | {keys:>10} keys in {sec:.3}s => {:>7.2} Mkeys/s ({:.3} Gkeys/s)",
                    2 * half_win + 1,
                    rate / 1e6,
                    rate / 1e9,
                );
            }
            println!(
                "=== 2. SPLIT P71 PTX (Pass1 SafeGCD + Pass2 Hash <=128 regs, 4-5 blk/SM) [{}] ===",
                engine.device_name
            );
            for &(blocks, half_win, steps, dispatches) in &[
                (92u32, 80u32, 32u32, 4u32),
                (92u32, 128u32, 16u32, 4u32),
                (138u32, 64u32, 32u32, 4u32),
                (138u32, 96u32, 16u32, 4u32),
                (184u32, 48u32, 32u32, 4u32),
                (184u32, 64u32, 24u32, 4u32),
                (184u32, 80u32, 16u32, 4u32),
                (230u32, 48u32, 32u32, 4u32),
                (230u32, 64u32, 24u32, 4u32),
                (276u32, 48u32, 24u32, 4u32),
            ] {
                let mb = ((blocks as f64) * 128.0 * ((half_win + 1) as f64) * 32.0) / (1024.0 * 1024.0);
                let (keys, sec, rate) = engine.benchmark_split_throughput(blocks, half_win, steps, dispatches)?;
                println!(
                    "  SPLIT blk={blocks:<3} M={half_win:<3} ({:>3} k/win, L2={mb:>4.1} MB) | {keys:>10} keys in {sec:.3}s => {:>7.2} Mkeys/s ({:.3} Gkeys/s)",
                    2 * half_win + 1,
                    rate / 1e6,
                    rate / 1e9,
                );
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
                (46u32, 32u32, 256u32, 4u32),
                (46u32, 48u32, 256u32, 4u32),
                (46u32, 64u32, 128u32, 4u32),
                (69u32, 24u32, 256u32, 4u32),
                (69u32, 32u32, 256u32, 4u32),
                (69u32, 48u32, 128u32, 4u32),
                (92u32, 24u32, 256u32, 4u32),
                (92u32, 26u32, 256u32, 4u32),
                (92u32, 32u32, 256u32, 4u32),
                (92u32, 48u32, 128u32, 4u32),
                (138u32, 16u32, 256u32, 4u32),
                (138u32, 24u32, 128u32, 4u32),
                (184u32, 16u32, 256u32, 4u32),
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
            let default_mode = if backend == "gpu" { "three" } else { "sota" };
            let mode_str = args.get(4).map(String::as_str).unwrap_or(default_mode);
            if backend == "cuda" && mode_str == "sota-v2" {
                let cuda_engine = CudaKangarooEngine::new().unwrap_or_else(|e| {
                    eprintln!("ERROR: {e}");
                    std::process::exit(1);
                });
                match puzzles.iter().find(|p| p.bits == bits) {
                    Some(puzzle) => (|| -> Result<(), String> {
                        let range_start = parse_hex_u128(&puzzle.range_start_hex)?;
                        let range_end = parse_hex_u128(&puzzle.range_end_hex)?;
                        let pk_hex = puzzle
                            .public_key_hex
                            .as_deref()
                            .ok_or_else(|| format!("Puzzle #{bits} has no exposed pubkey"))?;
                        let pubkey = AffinePoint::from_compressed_hex(pk_hex)?;
                        let m = cuda_engine.solve_sota_configured(
                            bits,
                            range_start,
                            range_end,
                            pubkey,
                            &crate::kangaroo_common::SotaSearchConfig::OPTIMIZED_DEFAULT,
                            0,
                            None,
                            None,
                        )?;
                        let expected = puzzle.private_key_hex.as_deref().unwrap_or("");
                        if !expected.is_empty() && !expected.eq_ignore_ascii_case(&m.recovered_key_hex) {
                            return Err(format!("Mismatch on #{bits}: got {}, expected {expected}", m.recovered_key_hex));
                        }
                        println!(
                            "Puzzle #{bits} BLIND-SOLVED [sota-v2] | key=0x{} | c={:.3} | {} ops in {:.3}s => {:.3} Gops/s",
                            m.recovered_key_hex,
                            m.empirical_constant_c,
                            m.total_ops,
                            m.elapsed_seconds,
                            m.ops_per_second / 1e9,
                        );
                        Ok(())
                    })(),
                    None => Err(format!("Puzzle #{bits} not found")),
                }
            } else {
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
