use std::collections::{HashMap, HashSet};

use crate::point::{
    AffinePoint, batch_add_base_mul_gen, scalar_mul_gen_u128, scalar_mul_i128,
};
use crate::tw_v3::SECP256K1_N;

pub const JUMP_TABLE_SIZE: usize = 32;
pub const JUMP_TABLE_MASK: usize = JUMP_TABLE_SIZE - 1;
// 128 jumps x 80B = 10 KB: fits in RTX 4070 default 48 KB static shared memory at 4 blocks/SM (zero occupancy drop).
pub const SOTA_JUMP_TABLE_SIZE: usize = 128;
pub const SOTA_JUMP_TABLE_MASK: usize = SOTA_JUMP_TABLE_SIZE - 1;

pub const HERD_TAME: u8 = 0;
pub const HERD_WILD_POS: u8 = 1;
pub const HERD_WILD_NEG: u8 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KangarooMode {
    Standard2Herd,
    ThreeKangaroo,
    SotaEquivalence,
}

impl KangarooMode {
    pub fn label(&self) -> &'static str {
        match self {
            Self::Standard2Herd => "standard_2herd",
            Self::ThreeKangaroo => "three_kangaroo",
            Self::SotaEquivalence => "sota_equiv",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JumpDistribution {
    /// Legacy wide uniform [0.05, 2.00] * target_mean.
    LegacyWide,
    /// Low-variance uniform [0.35, 1.65] * target_mean (3.2x lower variance).
    LowVariance,
    /// Sidon-filtered low-variance [0.35, 1.65] * target_mean eliminating trivial 4-cycle sum/diff collisions.
    SidonFiltered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeanFormula {
    /// Legacy `scale * sqrt(num_kangaroos) * sqrt(N)`.
    SqrtK,
    /// Pure `scale * sqrt(N)` independent of herd size.
    SqrtN,
}

#[derive(Clone, Copy, Debug)]
pub struct SotaSearchConfig {
    pub label: &'static str,
    pub use_stateless_v2: bool,
    pub stored_jumps: usize,
    pub virtual_sym_jumps: bool,
    pub distribution: JumpDistribution,
    pub mean_formula: MeanFormula,
    pub mean_scale: f64,
    pub tame_fraction: f64,
    pub tame_window_frac: f64,
    pub wild_window_frac: f64,
}

impl SotaSearchConfig {
    pub const LEGACY_BASELINE: Self = Self {
        label: "legacy_m128_stateful",
        use_stateless_v2: false,
        stored_jumps: SOTA_JUMP_TABLE_SIZE,
        virtual_sym_jumps: false,
        distribution: JumpDistribution::LegacyWide,
        mean_formula: MeanFormula::SqrtK,
        mean_scale: 0.70,
        tame_fraction: 0.50,
        tame_window_frac: 1.0,
        wild_window_frac: 0.01,
    };

    pub const OPTIMIZED_DEFAULT: Self = Self {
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
    };

    pub fn effective_jumps(&self) -> usize {
        if self.virtual_sym_jumps {
            self.stored_jumps * 2
        } else {
            self.stored_jumps
        }
    }
}

#[derive(Clone, Debug)]
pub struct JumpTable {
    pub distances: Vec<u64>,
    pub points: Vec<AffinePoint>,
}

fn i128_to_scalar_mod_n(val: i128) -> [u64; 4] {
    if val >= 0 {
        let u = val as u128;
        return [u as u64, (u >> 64) as u64, 0, 0];
    }
    let abs_u = val.unsigned_abs();
    let mag = [abs_u as u64, (abs_u >> 64) as u64, 0, 0];
    let (r0, b0) = SECP256K1_N[0].overflowing_sub(mag[0]);
    let (t1, b1a) = SECP256K1_N[1].overflowing_sub(mag[1]);
    let (r1, b1b) = t1.overflowing_sub(b0 as u64);
    let (t2, b2a) = SECP256K1_N[2].overflowing_sub(0);
    let (r2, b2b) = t2.overflowing_sub((b1a | b1b) as u64);
    let (t3, _) = SECP256K1_N[3].overflowing_sub(0);
    let (r3, _) = t3.overflowing_sub((b2a | b2b) as u64);
    [r0, r1, r2, r3]
}

const MAX_JUMP_DIST: u64 = 0xFFFF_FFFF_FFFF_0000;

fn mul_div_u128(idx: usize, span: u128, denom: usize) -> u128 {
    let d = denom.max(1) as u128;
    let i = idx as u128;
    i.saturating_mul(span / d)
        .saturating_add(i.saturating_mul(span % d) / d)
}

fn next_unused_distance(start: u64, used: &HashSet<u64>) -> u64 {
    let mut cand = start.clamp(1, MAX_JUMP_DIST);
    while used.contains(&cand) {
        if cand < MAX_JUMP_DIST {
            cand += 1;
        } else {
            break;
        }
    }
    if !used.contains(&cand) {
        return cand;
    }
    cand = start.clamp(1, MAX_JUMP_DIST);
    while cand > 1 && used.contains(&cand) {
        cand -= 1;
    }
    cand
}

impl JumpTable {
    pub fn build(range_width: u128, num_kangaroos: usize, mode: KangarooMode) -> Self {
        let size = match mode {
            KangarooMode::SotaEquivalence => SOTA_JUMP_TABLE_SIZE,
            _ => JUMP_TABLE_SIZE,
        };
        Self::build_with_size(range_width, num_kangaroos, mode, size)
    }

    pub fn build_configured(
        range_width: u128,
        num_kangaroos: usize,
        cfg: &SotaSearchConfig,
        seed_salt: u64,
    ) -> Self {
        let size = cfg.stored_jumps;
        let sqrt_n = (range_width as f64).sqrt();
        let max_safe = (range_width as f64 / 8.0).max(8.0);
        let target_mean = match cfg.mean_formula {
            MeanFormula::SqrtK => {
                (cfg.mean_scale * (num_kangaroos as f64).sqrt() * sqrt_n).clamp(4.0, max_safe)
            }
            MeanFormula::SqrtN => (cfg.mean_scale * sqrt_n).clamp(4.0, max_safe),
        };

        let (lo_mult, hi_mult) = match cfg.distribution {
            JumpDistribution::LegacyWide => (0.05f64, 2.00f64),
            JumpDistribution::LowVariance | JumpDistribution::SidonFiltered => (0.35f64, 1.65f64),
        };

        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15
            ^ (range_width as u64)
            ^ ((size as u64).wrapping_mul(0x517C_C1B7_2722_0A95))
            ^ seed_salt;

        if size == 0 {
            return Self {
                distances: Vec::new(),
                points: Vec::new(),
            };
        }
        let max_lo = MAX_JUMP_DIST.saturating_sub((size as u64).saturating_mul(4).max(1)).max(1);
        let mut distances = Vec::with_capacity(size);
        let lo_val = ((target_mean * lo_mult).round().clamp(1.0, max_lo as f64) as u64).min(max_lo);
        let min_hi = lo_val.saturating_add((size as u64).saturating_mul(4).max(1)).min(MAX_JUMP_DIST);
        let hi_val = ((target_mean * hi_mult)
            .round()
            .clamp(min_hi as f64, MAX_JUMP_DIST as f64) as u64)
            .max(min_hi);
        let span = hi_val.saturating_sub(lo_val).max(1);

        if cfg.distribution == JumpDistribution::SidonFiltered && size <= 512 {
            // Greedy Sidon filter: reject any candidate creating a+b == c+d or a-b == c-d 4-cycle.
            let mut used: HashSet<u64> = HashSet::with_capacity(size * 2);
            let mut pair_sums: HashSet<u128> = HashSet::with_capacity(size * size / 2);
            let mut pair_diffs: HashSet<u64> = HashSet::with_capacity(size * size / 2);
            for _ in 0..size {
                let mut chosen = 0u64;
                for attempt in 0..64 {
                    seed = splitmix64(seed);
                    let cand = lo_val + (seed % span);
                    if used.contains(&cand) {
                        continue;
                    }
                    if attempt < 48 {
                        let mut collides = false;
                        for &prev in &distances {
                            let sum = (cand as u128) + (prev as u128);
                            let diff = cand.abs_diff(prev);
                            if pair_sums.contains(&sum) || pair_diffs.contains(&diff) {
                                collides = true;
                                break;
                            }
                        }
                        if collides {
                            continue;
                        }
                    }
                    chosen = cand;
                    break;
                }
                if chosen == 0 {
                    let start = lo_val.saturating_add(seed % span);
                    chosen = next_unused_distance(start, &used);
                }
                for &prev in &distances {
                    pair_sums.insert((chosen as u128) + (prev as u128));
                    pair_diffs.insert(chosen.abs_diff(prev));
                }
                used.insert(chosen);
                distances.push(chosen);
            }
        } else {
            let mut raw_weights = vec![0.0f64; size];
            let mut sum_raw = 0.0f64;
            for w in &mut raw_weights {
                seed = splitmix64(seed);
                let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
                let val = lo_mult + (hi_mult - lo_mult) * u;
                *w = val;
                sum_raw += val;
            }
            let scale = (target_mean * (size as f64)) / sum_raw;
            let mut used: HashSet<u64> = HashSet::with_capacity(size * 2);
            for raw_w in raw_weights {
                let raw_dist = (raw_w * scale).round().clamp(1.0, MAX_JUMP_DIST as f64) as u64;
                let dist = next_unused_distance(raw_dist, &used);
                used.insert(dist);
                distances.push(dist);
            }
        }

        let scalars: Vec<[u64; 4]> = distances.iter().map(|&d| [d, 0, 0, 0]).collect();
        let points = batch_add_base_mul_gen(&AffinePoint::INFINITY, &scalars);
        Self { distances, points }
    }

    pub fn build_with_size(
        range_width: u128,
        num_kangaroos: usize,
        mode: KangarooMode,
        size: usize,
    ) -> Self {
        let sqrt_n = (range_width as f64).sqrt();
        let target_mean = match mode {
            KangarooMode::Standard2Herd => {
                let max_safe = (range_width as f64 / 8.0).max(2.0);
                (0.25 * (num_kangaroos as f64) * sqrt_n).clamp(2.0, max_safe)
            }
            KangarooMode::ThreeKangaroo => {
                let max_safe = (range_width as f64 / 8.0).max(2.0);
                (0.22 * (num_kangaroos as f64) * sqrt_n).clamp(2.0, max_safe)
            }
            KangarooMode::SotaEquivalence => {
                // Stratified Tame covers [0, N/2]; jumps scale as ~0.7 * sqrt(m) * sqrt(N)
                // so random-walk diffusion spans multiple tame strata without escaping [-N/2, N/2].
                let max_safe = (range_width as f64 / 32.0).max(4.0);
                (0.70 * (num_kangaroos as f64).sqrt() * sqrt_n).clamp(4.0, max_safe)
            }
        };

        let mut raw_weights = vec![0.0f64; size];
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15 ^ (range_width as u64) ^ (size as u64);
        let mut sum_raw = 0.0f64;
        for w in &mut raw_weights {
            seed = splitmix64(seed);
            let u = ((seed >> 11) as f64) / ((1u64 << 53) as f64);
            let val = 0.05 + 1.95 * u;
            *w = val;
            sum_raw += val;
        }
        let scale = (target_mean * (size as f64)) / sum_raw;

        let mut distances = Vec::with_capacity(size);
        let mut points = Vec::with_capacity(size);
        let mut used: HashSet<u64> = HashSet::with_capacity(size * 2);

        for raw_w in raw_weights {
            let raw_dist = (raw_w * scale).round().clamp(1.0, MAX_JUMP_DIST as f64) as u64;
            let dist = next_unused_distance(raw_dist, &used);
            used.insert(dist);
            distances.push(dist);
            points.push(scalar_mul_gen_u128(dist as u128));
        }

        Self { distances, points }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct DpObservation {
    pub x_limbs: [u64; 4],
    pub y_is_odd: bool,
    pub distance: i128,
    pub herd: u8,
}

#[derive(Clone, Copy, Debug)]
struct StoredDp {
    y_is_odd: bool,
    distance: i128,
    herd: u8,
}

pub struct DpCollisionTable {
    entries: HashMap<[u64; 4], StoredDp>,
    range_start: u128,
    range_end: u128,
    midpoint: u128,
    target_pubkey: AffinePoint,
    pub total_dps: u64,
    pub collisions_checked: u64,
}

impl DpCollisionTable {
    pub fn new(range_start: u128, range_end: u128, target_pubkey: AffinePoint) -> Self {
        let midpoint = range_start + range_end.saturating_sub(range_start).div_ceil(2);
        Self {
            entries: HashMap::with_capacity(65_536),
            range_start,
            range_end,
            midpoint,
            target_pubkey,
            total_dps: 0,
            collisions_checked: 0,
        }
    }

    pub fn unique_entries(&self) -> usize {
        self.entries.len()
    }

    pub fn insert_and_check(&mut self, obs: DpObservation) -> Option<u128> {
        self.total_dps += 1;
        let existing = match self.entries.get(&obs.x_limbs) {
            Some(entry) => *entry,
            None => {
                self.entries.insert(
                    obs.x_limbs,
                    StoredDp {
                        y_is_odd: obs.y_is_odd,
                        distance: obs.distance,
                        herd: obs.herd,
                    },
                );
                return None;
            }
        };

        self.collisions_checked += 1;
        let same_point = existing.y_is_odd == obs.y_is_odd;
        if let Some(k_offset) = resolve_shifted_offset(
            existing.herd,
            existing.distance,
            obs.herd,
            obs.distance,
            same_point,
        ) {
            if let Some(candidate) = self.offset_to_key(k_offset) {
                if scalar_mul_gen_u128(candidate) == self.target_pubkey {
                    return Some(candidate);
                }
            }
        }

        if existing.herd != obs.herd {
            self.entries.insert(
                obs.x_limbs,
                StoredDp {
                    y_is_odd: obs.y_is_odd,
                    distance: obs.distance,
                    herd: obs.herd,
                },
            );
        }
        None
    }

    fn offset_to_key(&self, k_offset: i128) -> Option<u128> {
        let k = if k_offset >= 0 {
            self.midpoint.checked_add(k_offset as u128)?
        } else {
            self.midpoint.checked_sub(k_offset.unsigned_abs())?
        };
        if k >= self.range_start && k <= self.range_end {
            Some(k)
        } else {
            None
        }
    }
}

/// Resolves shifted discrete log k' where:
/// - Tame (0):  P = d_T * G
/// - Wild+ (1): P = (+k' + d_{W+}) * G
/// - Wild- (2): P = (-k' + d_{W-}) * G
/// Handles both P1 == P2 (same_point = true) and P1 == -P2 (same_point = false).
fn resolve_shifted_offset(h1: u8, d1: i128, h2: u8, d2: i128, same_point: bool) -> Option<i128> {
    let coeff = |h: u8| -> i128 {
        match h {
            HERD_TAME => 0,
            HERD_WILD_POS => 1,
            HERD_WILD_NEG => -1,
            _ => 0,
        }
    };

    let c1 = coeff(h1);
    let c2 = coeff(h2);

    let (denom, numer) = if same_point {
        (c1 - c2, d2.checked_sub(d1)?)
    } else {
        (c1 + c2, d1.checked_add(d2)?.checked_neg()?)
    };

    if denom == 0 || numer % denom != 0 {
        return None;
    }
    Some(numer / denom)
}

#[derive(Clone, Debug)]
pub struct InitialKangaroo {
    pub point: AffinePoint,
    pub distance: i128,
    pub herd: u8,
    pub last_jump: u32,
}

pub fn wild_sign_to_herd(sign: i32) -> u8 {
    match sign {
        1 => HERD_WILD_POS,
        -1 => HERD_WILD_NEG,
        _ => HERD_TAME,
    }
}

/// Canonicalizes a kangaroo state to even y (negating point, distance, and wild sign when y is odd).
fn canonicalize_initial(mut point: AffinePoint, mut distance: i128, mut herd: u8) -> InitialKangaroo {
    if !point.infinity && point.y.is_odd() {
        point = point.neg();
        distance = distance.wrapping_neg();
        herd = match herd {
            HERD_WILD_POS => HERD_WILD_NEG,
            HERD_WILD_NEG => HERD_WILD_POS,
            other => other,
        };
    }
    InitialKangaroo {
        point,
        distance,
        herd,
        last_jump: u32::MAX,
    }
}

/// Builds configurable initial kangaroo states for SOTA equivalence walks using
/// fast 8-bit fixed-base windowed `batch_add_base_mul_gen` (20x faster than scalar_mul_i128).
pub fn build_sota_kangaroos_configured(
    range_start: u128,
    range_end: u128,
    target_pubkey: AffinePoint,
    num_kangaroos: usize,
    cfg: &SotaSearchConfig,
    seed_salt: u64,
) -> Vec<InitialKangaroo> {
    use rayon::prelude::*;

    let span_diff = range_end.saturating_sub(range_start);
    let midpoint = range_start + span_diff.div_ceil(2);
    let width = span_diff.saturating_add(1);
    let mid_point = scalar_mul_gen_u128(midpoint);
    let q_shifted = target_pubkey.add(&mid_point.neg());

    let num_tame = ((num_kangaroos as f64) * cfg.tame_fraction)
        .round()
        .clamp(1.0, (num_kangaroos.saturating_sub(1)).max(1) as f64) as usize;
    let num_wild = num_kangaroos.saturating_sub(num_tame);
    let half_width = (width / 2).max(1);
    let tame_span = (((half_width as f64) * cfg.tame_window_frac).round() as u128)
        .clamp(1, i128::MAX as u128);
    let tame_lo = half_width.saturating_sub(tame_span) / 2;
    let wild_spread = (((width as f64) * cfg.wild_window_frac).round() as u128)
        .clamp(16, i128::MAX as u128);
    let base_seed: u64 = 0xD1B5_4A32_D192_ED03 ^ (range_start as u64) ^ seed_salt;

    let tame_dists: Vec<i128> = (0..num_tame)
        .into_par_iter()
        .map(|idx| {
            let s = splitmix64(base_seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let stratum = mul_div_u128(idx, tame_span, num_tame);
            let jitter_span = (tame_span / (num_tame.max(1) as u128)).max(1);
            let raw = tame_lo
                .saturating_add(stratum)
                .saturating_add((s as u128) % jitter_span)
                .clamp(1, i128::MAX as u128);
            raw as i128
        })
        .collect();

    let wild_dists: Vec<i128> = (0..num_wild)
        .into_par_iter()
        .map(|w_idx| {
            let idx = num_tame + w_idx;
            let s = splitmix64(base_seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let offset_u = (s as u128) % wild_spread;
            let signed_offset = (offset_u as i128) - ((wild_spread / 2) as i128);
            if signed_offset == 0 { 1 } else { signed_offset }
        })
        .collect();

    const CHUNK: usize = 2048;
    let tame_kangs: Vec<InitialKangaroo> = tame_dists
        .par_chunks(CHUNK)
        .flat_map_iter(|chunk| {
            let scalars: Vec<[u64; 4]> = chunk.iter().map(|&d| i128_to_scalar_mod_n(d)).collect();
            let pts = batch_add_base_mul_gen(&AffinePoint::INFINITY, &scalars);
            pts.into_iter()
                .zip(chunk.iter())
                .map(|(pt, &d)| canonicalize_initial(pt, d, HERD_TAME))
                .collect::<Vec<_>>()
        })
        .collect();

    let wild_kangs: Vec<InitialKangaroo> = wild_dists
        .par_chunks(CHUNK)
        .flat_map_iter(|chunk| {
            let scalars: Vec<[u64; 4]> = chunk.iter().map(|&d| i128_to_scalar_mod_n(d)).collect();
            let pts = batch_add_base_mul_gen(&q_shifted, &scalars);
            pts.into_iter()
                .zip(chunk.iter())
                .map(|(mut pt, &d)| {
                    let mut adj_d = d;
                    if pt.infinity {
                        adj_d += 1;
                        pt = q_shifted.add(&scalar_mul_i128(&AffinePoint::GENERATOR, adj_d));
                    }
                    canonicalize_initial(pt, adj_d, HERD_WILD_POS)
                })
                .collect::<Vec<_>>()
        })
        .collect();

    let mut out = Vec::with_capacity(num_kangaroos);
    out.extend(tame_kangs);
    out.extend(wild_kangs);
    out
}

/// Builds deterministic initial kangaroo states centered around the shifted midpoint Q' = Q - M*G.
/// In SOTA equivalence mode, Tame kangaroos are stratified uniformly across [0, N/2] (covering
/// all of [-N/2, +N/2] under P ~ -P) and all starting points are canonicalized to even y.
pub fn build_initial_kangaroos(
    range_start: u128,
    range_end: u128,
    target_pubkey: AffinePoint,
    num_kangaroos: usize,
    mode: KangarooMode,
) -> Vec<InitialKangaroo> {
    let span_diff = range_end.saturating_sub(range_start);
    let midpoint = range_start + span_diff.div_ceil(2);
    let width = span_diff.saturating_add(1);
    let mid_point = scalar_mul_gen_u128(midpoint);
    let q_shifted = target_pubkey.add(&mid_point.neg());
    let q_shifted_neg = q_shifted.neg();

    let mut seed: u64 = 0xD1B5_4A32_D192_ED03 ^ (range_start as u64);
    let mut kangaroos = Vec::with_capacity(num_kangaroos);

    if mode == KangarooMode::SotaEquivalence {
        use rayon::prelude::*;
        let num_tame = num_kangaroos / 2;
        let half_width = (width / 2).max(1);
        let wild_spread = (((width as f64) * 0.01).max(16.0) as u128).clamp(16, i128::MAX as u128);
        let base_seed: u64 = 0xD1B5_4A32_D192_ED03 ^ (range_start as u64);

        return (0..num_kangaroos)
            .into_par_iter()
            .map(|idx| {
                let s = splitmix64(base_seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
                if idx < num_tame {
                    let stratum = mul_div_u128(idx, half_width, num_tame).max(1);
                    let jitter_span = (half_width / (num_tame.max(1) as u128)).max(1);
                    let d0 = stratum
                        .saturating_add((s as u128) % jitter_span)
                        .clamp(1, i128::MAX as u128) as i128;
                    let pt = scalar_mul_i128(&AffinePoint::GENERATOR, d0);
                    canonicalize_initial(pt, d0, HERD_TAME)
                } else {
                    let offset_u = (s as u128) % wild_spread;
                    let mut signed_offset = (offset_u as i128) - ((wild_spread / 2) as i128);
                    if signed_offset == 0 {
                        signed_offset = 1;
                    }
                    let mut pt = q_shifted.add(&scalar_mul_i128(&AffinePoint::GENERATOR, signed_offset));
                    if pt.infinity {
                        signed_offset += 1;
                        pt = q_shifted.add(&scalar_mul_i128(&AffinePoint::GENERATOR, signed_offset));
                    }
                    canonicalize_initial(pt, signed_offset, HERD_WILD_POS)
                }
            })
            .collect();
    }

    let max_spread = (((width as f64).sqrt() * 0.25) as u128).clamp(16, (width / 8).max(16));
    for idx in 0..num_kangaroos {
        seed = splitmix64(seed);
        let offset_u = (seed as u128) % max_spread;
        let mut signed_offset = (offset_u as i128) - ((max_spread / 2) as i128);
        if signed_offset == 0 {
            signed_offset = 1;
        }

        let herd = match mode {
            KangarooMode::Standard2Herd => {
                if idx % 2 == 0 {
                    HERD_TAME
                } else {
                    HERD_WILD_POS
                }
            }
            KangarooMode::ThreeKangaroo => match idx % 4 {
                0 | 1 => HERD_TAME,
                2 => HERD_WILD_POS,
                _ => HERD_WILD_NEG,
            },
            KangarooMode::SotaEquivalence => unreachable!(),
        };

        let offset_point = scalar_mul_i128(&AffinePoint::GENERATOR, signed_offset);
        let mut start_point = match herd {
            HERD_TAME => offset_point,
            HERD_WILD_POS => q_shifted.add(&offset_point),
            HERD_WILD_NEG => q_shifted_neg.add(&offset_point),
            _ => unreachable!(),
        };
        if start_point.infinity {
            signed_offset += 1;
            let extra = scalar_mul_i128(&AffinePoint::GENERATOR, signed_offset);
            start_point = match herd {
                HERD_TAME => extra,
                HERD_WILD_POS => q_shifted.add(&extra),
                HERD_WILD_NEG => q_shifted_neg.add(&extra),
                _ => unreachable!(),
            };
        }

        kangaroos.push(InitialKangaroo {
            point: start_point,
            distance: signed_offset,
            herd,
            last_jump: u32::MAX,
        });
    }
    kangaroos
}

pub fn choose_dp_bits(range_bits: u32, num_kangaroos: usize) -> u32 {
    let half_bits = (range_bits.saturating_sub(1)) / 2;
    let herd_log2 = (num_kangaroos as f64).log2().ceil() as u32;
    let desired = half_bits.saturating_sub(herd_log2 + 2);
    desired.clamp(4, 24)
}

#[inline]
pub fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_jump_table_high_bits_terminates_with_unique_distances() {
        let range_width = 1u128 << 127;
        let tbl = JumpTable::build_configured(
            range_width,
            1_048_576,
            &SotaSearchConfig::OPTIMIZED_DEFAULT,
            42,
        );
        assert_eq!(tbl.distances.len(), SotaSearchConfig::OPTIMIZED_DEFAULT.stored_jumps);
        let uniq: HashSet<u64> = tbl.distances.iter().copied().collect();
        assert_eq!(uniq.len(), tbl.distances.len());
        assert!(tbl.distances.iter().all(|&d| d >= 1 && d <= MAX_JUMP_DIST));
    }

    #[test]
    fn test_offset_to_key_and_mul_div_support_128_bit_ranges() {
        let start = 1u128 << 127;
        let end = u128::MAX;
        let tbl = DpCollisionTable::new(start, end, AffinePoint::GENERATOR);
        assert_eq!(tbl.offset_to_key(0), Some(tbl.midpoint));
        assert_eq!(tbl.offset_to_key(1024), Some(tbl.midpoint + 1024));
        assert_eq!(tbl.offset_to_key(-1024), Some(tbl.midpoint - 1024));
        assert!(mul_div_u128(999_999, 1u128 << 126, 1_000_000) < (1u128 << 126));
    }
}
