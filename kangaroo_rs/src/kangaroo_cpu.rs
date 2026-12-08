use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use rayon::prelude::*;

use crate::field::FieldElement;
use crate::kangaroo_common::{
    DpCollisionTable, DpObservation, HERD_WILD_NEG, HERD_WILD_POS, JUMP_TABLE_MASK, JumpTable,
    KangarooMode, SOTA_JUMP_TABLE_MASK, build_initial_kangaroos, choose_dp_bits,
};
use crate::point::AffinePoint;

const CPU_BATCH_SIZE: usize = 64;
const STEPS_PER_SYNC_CHUNK: usize = 512;

#[derive(Clone, Debug)]
pub struct SolveMetrics {
    pub backend: String,
    pub mode: String,
    pub bits: u32,
    pub recovered_key_hex: String,
    pub elapsed_seconds: f64,
    pub total_ops: u64,
    pub ops_per_second: f64,
    pub sqrt_n: f64,
    pub empirical_constant_c: f64,
    pub total_dps: u64,
    pub dp_bits: u32,
    pub num_kangaroos: usize,
}

pub fn solve_cpu(
    bits: u32,
    range_start: u128,
    range_end: u128,
    target_pubkey: AffinePoint,
    mode: KangarooMode,
    dp_bits_override: Option<u32>,
) -> Result<SolveMetrics, String> {
    if range_end < range_start {
        return Err("Invalid range: range_end < range_start".to_string());
    }
    let range_width = range_end.saturating_sub(range_start).saturating_add(1);
    let num_threads = rayon::current_num_threads().max(1);
    let num_kangaroos = num_threads * CPU_BATCH_SIZE;
    let dp_bits = dp_bits_override.unwrap_or_else(|| choose_dp_bits(bits, num_kangaroos));
    if dp_bits == 0 || dp_bits > 63 {
        return Err(format!("Invalid CPU dp_bits={dp_bits} (expected 1..=63)"));
    }
    let dp_mask: u64 = (1u64 << dp_bits) - 1;

    let jump_table = JumpTable::build(range_width, num_kangaroos, mode);
    let initial = build_initial_kangaroos(range_start, range_end, target_pubkey, num_kangaroos, mode);

    let collision_table = Arc::new(Mutex::new(DpCollisionTable::new(
        range_start,
        range_end,
        target_pubkey,
    )));
    let found_flag = Arc::new(AtomicBool::new(false));
    let found_key = Arc::new(Mutex::new(None::<u128>));
    let total_ops_atomic = Arc::new(AtomicU64::new(0));

    let started = Instant::now();

    let chunks: Vec<_> = initial
        .chunks(CPU_BATCH_SIZE)
        .map(|slice| slice.to_vec())
        .collect();

    let is_sota = mode == KangarooMode::SotaEquivalence;
    let jump_mask = if is_sota {
        SOTA_JUMP_TABLE_MASK
    } else {
        JUMP_TABLE_MASK
    };

    chunks.into_par_iter().for_each(|mut batch| {
        let count = batch.len();
        let mut jump_indices = vec![0usize; count];
        let mut dx_values = vec![FieldElement::ZERO; count];
        let mut inv_scratch = vec![FieldElement::ZERO; count];
        let mut local_dps: Vec<DpObservation> = Vec::with_capacity(64);
        let mut local_ops: u64 = 0;

        while !found_flag.load(Ordering::Relaxed) {
            for _ in 0..STEPS_PER_SYNC_CHUNK {
                for i in 0..count {
                    let mut j_idx = (batch[i].point.x.limbs[0] as usize) & jump_mask;
                    if is_sota && (j_idx as u32) == batch[i].last_jump {
                        j_idx = (j_idx + 1) & jump_mask;
                    }
                    jump_indices[i] = j_idx;
                    dx_values[i] = jump_table.points[j_idx].x.sub(&batch[i].point.x);
                }

                FieldElement::batch_inv_in_place(&mut dx_values, &mut inv_scratch);

                for i in 0..count {
                    let j_idx = jump_indices[i];
                    let jump_point = &jump_table.points[j_idx];
                    let mut next_point = if batch[i].point.infinity || dx_values[i].is_zero() {
                        batch[i].point.add(jump_point)
                    } else {
                        batch[i].point.add_with_inv_dx(jump_point, &dx_values[i])
                    };
                    let mut next_dist = batch[i]
                        .distance
                        .wrapping_add(jump_table.distances[j_idx] as i128);

                    if is_sota {
                        if !next_point.infinity && next_point.y.is_odd() {
                            next_point = next_point.neg();
                            next_dist = next_dist.wrapping_neg();
                            batch[i].herd = match batch[i].herd {
                                HERD_WILD_POS => HERD_WILD_NEG,
                                HERD_WILD_NEG => HERD_WILD_POS,
                                other => other,
                            };
                            batch[i].last_jump = j_idx as u32;
                        } else {
                            batch[i].last_jump = u32::MAX;
                        }
                    }

                    batch[i].point = next_point;
                    batch[i].distance = next_dist;

                    if (next_point.x.limbs[0] & dp_mask) == 0 && !next_point.infinity {
                        local_dps.push(DpObservation {
                            x_limbs: next_point.x.limbs,
                            y_is_odd: next_point.y.is_odd(),
                            distance: batch[i].distance,
                            herd: batch[i].herd,
                        });
                    }
                }
                local_ops += count as u64;
            }

            if !local_dps.is_empty() {
                let mut table = collision_table.lock().expect("DP table lock poisoned");
                for obs in local_dps.drain(..) {
                    if let Some(recovered) = table.insert_and_check(obs) {
                        *found_key.lock().expect("found_key lock poisoned") = Some(recovered);
                        found_flag.store(true, Ordering::Release);
                        break;
                    }
                }
            }
        }
        total_ops_atomic.fetch_add(local_ops, Ordering::Relaxed);
    });

    let elapsed = started.elapsed().as_secs_f64();
    let recovered = found_key
        .lock()
        .expect("found_key lock poisoned")
        .ok_or_else(|| "CPU Kangaroo terminated without finding key".to_string())?;
    let total_ops = total_ops_atomic.load(Ordering::Relaxed);
    let total_dps = collision_table.lock().expect("DP table lock poisoned").total_dps;
    let sqrt_n = (range_width as f64).sqrt();

    Ok(SolveMetrics {
        backend: format!("cpu_{num_threads}t"),
        mode: mode.label().to_string(),
        bits,
        recovered_key_hex: format!("{recovered:x}"),
        elapsed_seconds: elapsed,
        total_ops,
        ops_per_second: (total_ops as f64) / elapsed.max(1e-9),
        sqrt_n,
        empirical_constant_c: (total_ops as f64) / sqrt_n,
        total_dps,
        dp_bits,
        num_kangaroos,
    })
}
