use std::collections::HashMap;

use crate::point::{AffinePoint, scalar_mul_gen_u128, scalar_mul_i128};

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

#[derive(Clone, Debug)]
pub struct JumpTable {
    pub distances: Vec<u64>,
    pub points: Vec<AffinePoint>,
}

impl JumpTable {
    pub fn build(range_width: u128, num_kangaroos: usize, mode: KangarooMode) -> Self {
        let size = match mode {
            KangarooMode::SotaEquivalence => SOTA_JUMP_TABLE_SIZE,
            _ => JUMP_TABLE_SIZE,
        };
        Self::build_with_size(range_width, num_kangaroos, mode, size)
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

        for raw_w in raw_weights {
            let mut dist = (raw_w * scale).round().clamp(1.0, (u64::MAX - 256) as f64) as u64;
            while distances.contains(&dist) {
                dist = dist.saturating_add(1);
            }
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
        let width = range_end - range_start + 1;
        let midpoint = range_start + (width / 2);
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
        let candidate = (self.midpoint as i128).checked_add(k_offset)?;
        if candidate < 0 {
            return None;
        }
        let k = candidate as u128;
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
    let width = range_end - range_start + 1;
    let midpoint = range_start + (width / 2);
    let mid_point = scalar_mul_gen_u128(midpoint);
    let q_shifted = target_pubkey.add(&mid_point.neg());
    let q_shifted_neg = q_shifted.neg();

    let mut seed: u64 = 0xD1B5_4A32_D192_ED03 ^ (range_start as u64);
    let mut kangaroos = Vec::with_capacity(num_kangaroos);

    if mode == KangarooMode::SotaEquivalence {
        use rayon::prelude::*;
        let num_tame = num_kangaroos / 2;
        let half_width = (width / 2).max(1);
        let wild_spread = ((width as f64) * 0.01).max(16.0) as u128;
        let base_seed: u64 = 0xD1B5_4A32_D192_ED03 ^ (range_start as u64);

        return (0..num_kangaroos)
            .into_par_iter()
            .map(|idx| {
                let s = splitmix64(base_seed.wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
                if idx < num_tame {
                    let stratum = (((idx as u128) * half_width) / (num_tame.max(1) as u128)).max(1);
                    let jitter_span = (half_width / (num_tame.max(1) as u128)).max(1);
                    let d0 = (stratum + ((s as u128) % jitter_span)).max(1) as i128;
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
