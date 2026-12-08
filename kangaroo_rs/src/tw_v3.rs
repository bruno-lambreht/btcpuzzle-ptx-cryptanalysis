//! Exact `btcpuzzle.info` `tw-v3` negation-map Shared Kangaroo engine:
//! - Exact 192-bit signed distances (`SDist`) matching `btcpuzzle-v2` wire format (`"-ab12"`, `"0"`)
//! - Exact CPU reference (`step_cpu`, `walk_cpu`, `verify_dp`, `verify_audit`)
//! - Fast 8-bit fixed-base windowed seeding & checkpoint restore (`rayon` + batch inversion)
//! - Native Ada Lovelace (`sm_89`) CUDA PTX engine (`TwV3CudaEngine`) with dynamic 40-80 KB
//!   shared-memory jump table (`512`..`1024` server jumps) and SafeGCD early-exit batch inversion.

use std::cmp::Ordering;
use std::collections::hash_map::RandomState;
use std::ffi::{CStr, CString, c_void};
use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::io::Write;
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::field::FieldElement;
use crate::hash160::sha256;
use crate::kangaroo_cuda::{
    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_JIT_ERROR_LOG_BUFFER, CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES, CU_JIT_INFO_LOG_BUFFER,
    CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES, CUDA_SUCCESS, CudaApi, DeviceBuffer, JIT_LOG_CAPACITY,
    check_cu,
};
use crate::point::{AffinePoint, batch_add_base_mul_gen, scalar_mul_gen_u256};
use crate::tw_v3_ptx::{TW_V3_CUDA_BLOCK_SIZE, TW_V3_JUMP_ENTRY_BYTES, generate_tw_v3_ptx};

pub const TW_V3_ALGORITHM: &str = "tw-v3";
pub const TW_V3_QUIET_CHECKPOINT_SPACINGS: u64 = 16;
pub const DEFAULT_TW_V3_BLOCKS_PER_SM: u32 = 2;
pub const DEFAULT_TW_V3_BATCH: u32 = 24;
pub const DEFAULT_TW_V3_STEPS_PER_DISPATCH: u32 = 256;

const MAX_TW_V3_DPS_PER_DISPATCH: u32 = 65_536;
const MAX_TW_V3_EXH_PER_DISPATCH: u32 = 65_536;
const CHECKPOINT_MAGIC: &[u8] = b"BPKC3\n";
const CHECKPOINT_SD_BYTES: usize = 33;

/// secp256k1 group order `n` in little-endian 64-bit limbs.
pub const SECP256K1_N: [u64; 4] = [
    0xBFD2_5E8C_D036_4141,
    0xBAAE_DCE6_AF48_A03B,
    0xFFFF_FFFF_FFFF_FFFE,
    0xFFFF_FFFF_FFFF_FFFF,
];

// ---------------------------------------------------------------------------
// 192-bit signed distance (`SDist`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SDist {
    pub neg: bool,
    pub mag: [u64; 3],
}

impl SDist {
    pub const ZERO: Self = Self {
        neg: false,
        mag: [0, 0, 0],
    };

    pub const fn positive(mag: [u64; 3]) -> Self {
        Self { neg: false, mag }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        (self.mag[0] | self.mag[1] | self.mag[2]) == 0
    }

    #[inline]
    pub fn bit_len(&self) -> u32 {
        if self.mag[2] != 0 {
            192 - self.mag[2].leading_zeros()
        } else if self.mag[1] != 0 {
            128 - self.mag[1].leading_zeros()
        } else {
            64 - self.mag[0].leading_zeros()
        }
    }

    #[cfg(test)]
    pub fn parse(raw: &str) -> Result<Self, String> {
        let trimmed = raw.trim();
        let (neg, digits) = match trimmed.strip_prefix('-') {
            Some(rest) => (true, rest),
            None => (false, trimmed),
        };
        let digits = digits.strip_prefix("0x").unwrap_or(digits);
        if digits.is_empty() || digits.len() > 48 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(format!("Invalid 192-bit signed distance hex '{raw}'"));
        }
        let mag = parse_hex_u192(digits)?;
        if neg && (mag[0] | mag[1] | mag[2]) == 0 {
            return Err("Negative zero signed distance is forbidden".to_string());
        }
        Ok(Self { neg, mag })
    }

    pub fn to_hex(&self) -> String {
        if self.is_zero() {
            return "0".to_string();
        }
        let mag_hex = if self.mag[2] != 0 {
            format!("{:x}{:016x}{:016x}", self.mag[2], self.mag[1], self.mag[0])
        } else if self.mag[1] != 0 {
            format!("{:x}{:016x}", self.mag[1], self.mag[0])
        } else {
            format!("{:x}", self.mag[0])
        };
        if self.neg {
            format!("-{mag_hex}")
        } else {
            mag_hex
        }
    }

    /// Computes `self + (if negative_jump { -j } else { +j })` identically to `tw-v3`.
    #[inline]
    pub fn add_signed(&self, negative_jump: bool, j: [u64; 2]) -> Self {
        let j192 = [j[0], j[1], 0];
        if self.neg == negative_jump {
            Self {
                neg: self.neg,
                mag: add_u192(self.mag, j192),
            }
        } else if cmp_u192(self.mag, j192) != Ordering::Less {
            let mag = sub_u192(self.mag, j192);
            let zero = (mag[0] | mag[1] | mag[2]) == 0;
            Self {
                neg: self.neg && !zero,
                mag,
            }
        } else {
            Self {
                neg: negative_jump,
                mag: sub_u192(j192, self.mag),
            }
        }
    }

    /// Converts signed distance into canonical scalar `d mod n` in `[0, n-1]`.
    pub fn scalar_mod_n(&self) -> [u64; 4] {
        let mag256 = [self.mag[0], self.mag[1], self.mag[2], 0];
        if !self.neg || self.is_zero() {
            return mag256;
        }
        sub_u256_wrapping(SECP256K1_N, mag256)
    }

    /// Packs `(mag[2], neg)` into a single `u64` (bit 63 = `neg`).
    #[inline]
    fn to_signed_hi(&self) -> u64 {
        self.mag[2] | ((self.neg as u64) << 63)
    }

    #[inline]
    fn from_lo_and_signed_hi(lo: [u64; 2], signed_hi: u64) -> Self {
        let neg = (signed_hi >> 63) != 0;
        let hi = signed_hi & 0x7FFF_FFFF_FFFF_FFFF;
        let zero = (lo[0] | lo[1] | hi) == 0;
        Self {
            neg: neg && !zero,
            mag: [lo[0], lo[1], hi],
        }
    }

    /// Encodes as 33-byte `BPKC3` checkpoint entry: 1 sign byte + 32-byte big-endian magnitude.
    fn encode_bpkc3(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.neg));
        out.extend_from_slice(&0u64.to_be_bytes());
        out.extend_from_slice(&self.mag[2].to_be_bytes());
        out.extend_from_slice(&self.mag[1].to_be_bytes());
        out.extend_from_slice(&self.mag[0].to_be_bytes());
    }

    fn decode_bpkc3(bytes: &[u8]) -> Option<Self> {
        if bytes.len() != CHECKPOINT_SD_BYTES {
            return None;
        }
        let neg = match bytes[0] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let top = u64::from_be_bytes(bytes[1..9].try_into().ok()?);
        if top != 0 {
            return None;
        }
        let m2 = u64::from_be_bytes(bytes[9..17].try_into().ok()?);
        if m2 > u32::MAX as u64 {
            return None;
        }
        let m1 = u64::from_be_bytes(bytes[17..25].try_into().ok()?);
        let m0 = u64::from_be_bytes(bytes[25..33].try_into().ok()?);
        if neg && (m0 | m1 | m2) == 0 {
            return None;
        }
        Some(Self {
            neg,
            mag: [m0, m1, m2],
        })
    }
}

pub fn parse_hex_u128_limbs(raw: &str) -> Result<[u64; 2], String> {
    let digits = raw.trim().strip_prefix("0x").unwrap_or(raw.trim());
    if digits.is_empty() || digits.len() > 32 || !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(format!("Invalid 128-bit hex jump distance '{raw}'"));
    }
    let val = u128::from_str_radix(digits, 16)
        .map_err(|e| format!("Failed parsing hex jump '{raw}': {e}"))?;
    Ok([val as u64, (val >> 64) as u64])
}

#[cfg(test)]
fn parse_hex_u192(digits: &str) -> Result<[u64; 3], String> {
    let mut padded = [b'0'; 48];
    let start = 48 - digits.len();
    padded[start..].copy_from_slice(digits.as_bytes());
    let s = std::str::from_utf8(&padded).map_err(|e| format!("UTF-8 error: {e}"))?;
    let m2 = u64::from_str_radix(&s[0..16], 16).map_err(|e| format!("Hex parse m2: {e}"))?;
    let m1 = u64::from_str_radix(&s[16..32], 16).map_err(|e| format!("Hex parse m1: {e}"))?;
    let m0 = u64::from_str_radix(&s[32..48], 16).map_err(|e| format!("Hex parse m0: {e}"))?;
    Ok([m0, m1, m2])
}

#[inline]
fn cmp_u192(a: [u64; 3], b: [u64; 3]) -> Ordering {
    for i in (0..3).rev() {
        if a[i] < b[i] {
            return Ordering::Less;
        }
        if a[i] > b[i] {
            return Ordering::Greater;
        }
    }
    Ordering::Equal
}

#[inline]
fn add_u192(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
    let (r0, c0) = a[0].overflowing_add(b[0]);
    let (t1, c1a) = a[1].overflowing_add(b[1]);
    let (r1, c1b) = t1.overflowing_add(c0 as u64);
    let (t2, _) = a[2].overflowing_add(b[2]);
    let (r2, _) = t2.overflowing_add((c1a | c1b) as u64);
    [r0, r1, r2]
}

#[inline]
fn sub_u192(a: [u64; 3], b: [u64; 3]) -> [u64; 3] {
    let (r0, b0) = a[0].overflowing_sub(b[0]);
    let (t1, b1a) = a[1].overflowing_sub(b[1]);
    let (r1, b1b) = t1.overflowing_sub(b0 as u64);
    let (t2, _) = a[2].overflowing_sub(b[2]);
    let (r2, _) = t2.overflowing_sub((b1a | b1b) as u64);
    [r0, r1, r2]
}

#[inline]
fn sub_u256_wrapping(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {
    let (r0, b0) = a[0].overflowing_sub(b[0]);
    let (t1, b1a) = a[1].overflowing_sub(b[1]);
    let (r1, b1b) = t1.overflowing_sub(b0 as u64);
    let (t2, b2a) = a[2].overflowing_sub(b[2]);
    let (r2, b2b) = t2.overflowing_sub((b1a | b1b) as u64);
    let (t3, _) = a[3].overflowing_sub(b[3]);
    let (r3, _) = t3.overflowing_sub((b2a | b2b) as u64);
    [r0, r1, r2, r3]
}

/// Computes `2^(max_distance_bits - 1)` as `[u64; 3]` for fast GPU distance-bound checks.
fn dist_limit_u192(max_distance_bits: u32) -> Result<[u64; 3], String> {
    if max_distance_bits == 0 || max_distance_bits > 158 {
        return Err(format!(
            "Unsupported max_distance_bits={max_distance_bits} (expected 1..=158)"
        ));
    }
    let bit = max_distance_bits - 1;
    let mut lim = [0u64; 3];
    lim[(bit / 64) as usize] = 1u64 << (bit % 64);
    Ok(lim)
}

// ---------------------------------------------------------------------------
// Protocol parameters, jump table, and exact CPU reference walk + verifiers
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TwV3ParamsJson {
    pub puzzle_code: u32,
    pub algorithm: String,
    pub epoch: u32,
    pub dp_bits: u32,
    pub audit_bits: u32,
    pub start_bits: u32,
    pub max_distance_bits: u32,
    pub jump_count: usize,
    pub jump_distances: Vec<String>,
    pub max_kangaroos_per_job: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TwV3JobJson {
    pub job_id: String,
    pub puzzle_code: u32,
    pub epoch: u32,
    pub base_index: u64,
    pub base_point: String,
    pub kangaroos: u64,
}

#[derive(Clone, Debug)]
pub struct TwV3Params {
    pub dp_bits: u32,
    pub audit_bits: u32,
    pub start_bits: u32,
    pub max_distance_bits: u32,
    pub jump_distances: Vec<[u64; 2]>,
}

impl TwV3Params {
    pub fn from_json(raw: &TwV3ParamsJson) -> Result<Self, String> {
        if raw.algorithm != TW_V3_ALGORITHM {
            return Err(format!(
                "Unsupported kangaroo algorithm '{}' (expected '{TW_V3_ALGORITHM}')",
                raw.algorithm
            ));
        }
        if !raw.jump_count.is_power_of_two() || raw.jump_count < 2 || raw.jump_count > 1024 {
            return Err(format!(
                "Unsupported jump_count={} (must be power of two in 2..=1024)",
                raw.jump_count
            ));
        }
        if raw.jump_distances.len() != raw.jump_count {
            return Err(format!(
                "jump_distances len {} != jump_count {}",
                raw.jump_distances.len(),
                raw.jump_count
            ));
        }
        if raw.dp_bits == 0 || raw.dp_bits > 63 || raw.audit_bits == 0 || raw.audit_bits > 63 {
            return Err(format!(
                "dp_bits ({}) and audit_bits ({}) must be in 1..=63",
                raw.dp_bits, raw.audit_bits
            ));
        }
        if raw.audit_bits > raw.dp_bits {
            return Err(format!(
                "audit_bits ({}) > dp_bits ({})",
                raw.audit_bits, raw.dp_bits
            ));
        }
        let _ = dist_limit_u192(raw.max_distance_bits)?;
        if raw.start_bits == 0 || raw.start_bits > raw.max_distance_bits {
            return Err(format!(
                "Invalid start_bits={} (must be in 1..={})",
                raw.start_bits, raw.max_distance_bits
            ));
        }
        if raw.max_kangaroos_per_job == 0 {
            return Err("max_kangaroos_per_job must be > 0".to_string());
        }
        let mut jump_distances = Vec::with_capacity(raw.jump_count);
        for s in &raw.jump_distances {
            let d = parse_hex_u128_limbs(s)?;
            if d == [0, 0] {
                return Err("Jump distance 0 is forbidden".to_string());
            }
            jump_distances.push(d);
        }
        Ok(Self {
            dp_bits: raw.dp_bits,
            audit_bits: raw.audit_bits,
            start_bits: raw.start_bits,
            max_distance_bits: raw.max_distance_bits,
            jump_distances,
        })
    }
}

#[derive(Clone, Debug)]
pub struct TwV3JumpTable {
    pub pts: Vec<AffinePoint>,
    pub dists: Vec<[u64; 2]>,
}

impl TwV3JumpTable {
    pub fn build(dists: &[[u64; 2]]) -> Result<Self, String> {
        if !dists.len().is_power_of_two() || dists.len() < 2 || dists.len() > 1024 {
            return Err(format!("Invalid jump table size {}", dists.len()));
        }
        let pts: Vec<AffinePoint> = dists
            .par_iter()
            .map(|&d| scalar_mul_gen_u256([d[0], d[1], 0, 0]))
            .collect();
        Ok(Self {
            pts,
            dists: dists.to_vec(),
        })
    }
}

#[inline(always)]
pub fn checkpoint_bits(jump_count: usize) -> u32 {
    (2 * jump_count.max(2).ilog2()).saturating_sub(10).max(1)
}

#[inline(always)]
pub fn has_leading_zero_bits(x: &FieldElement, bits: u32) -> bool {
    bits == 0 || (x.limbs[3] >> (64 - bits)) == 0
}

#[inline(always)]
pub fn canon(p: &AffinePoint) -> (AffinePoint, bool) {
    if p.y.is_odd() {
        (p.neg(), true)
    } else {
        (*p, false)
    }
}

#[inline(always)]
pub fn jump_index(x: &FieldElement, jump_count: usize) -> usize {
    (x.limbs[0] as usize) & (jump_count - 1)
}

#[inline(always)]
pub fn undoes(t: &AffinePoint, jump: usize, jump_count: usize) -> bool {
    t.y.is_odd() && jump_index(&t.x, jump_count) == jump
}

/// Computes `B + d * G` for signed distance `d` (returns `None` for `d == 0` or infinity).
pub fn point_at(base: &AffinePoint, d: &SDist) -> Option<AffinePoint> {
    if d.is_zero() {
        return None;
    }
    let dg = scalar_mul_gen_u256(d.scalar_mod_n());
    let pt = base.add(&dg);
    if pt.infinity { None } else { Some(pt) }
}

/// Exact server DP verifier: checks `d != 0`, `|d|` within bound, `x(B + d*G) == x`, and `dp_bits`.
pub fn verify_dp(base: &AffinePoint, d: &SDist, x: &FieldElement, params: &TwV3Params) -> bool {
    if d.is_zero() || d.bit_len() > params.max_distance_bits {
        return false;
    }
    match point_at(base, d) {
        Some(p) => p.x == *x && has_leading_zero_bits(&p.x, params.dp_bits),
        None => false,
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TwV3Step {
    pub point: AffinePoint,
    pub jump: usize,
    pub flip: bool,
}

/// Stateless reference single step from canonical `p` with look-ahead 2-cycle avoidance.
pub fn step_cpu(p: &AffinePoint, table: &TwV3JumpTable) -> Option<TwV3Step> {
    let m = table.pts.len();
    let first = jump_index(&p.x, m);
    for offset in 0..m {
        let j = (first + offset) & (m - 1);
        let q = &table.pts[j];
        if q.x == p.x {
            return None;
        }
        let t = p.add(q);
        if t.infinity {
            return None;
        }
        if !undoes(&t, j, m) {
            let (point, flip) = canon(&t);
            return Some(TwV3Step { point, jump: j, flip });
        }
    }
    None
}

/// Exact server stateless audit verifier: walks from `canon(B + p*G)` to the first `audit_bits`
/// point and asserts it matches `(x, d)`.
pub fn verify_audit(
    base: &AffinePoint,
    p: &SDist,
    d: &SDist,
    x: &FieldElement,
    params: &TwV3Params,
    table: &TwV3JumpTable,
    max_steps: u64,
) -> bool {
    if p.is_zero() || p.bit_len() > params.max_distance_bits || p == d {
        return false;
    }
    let Some(start) = point_at(base, p) else {
        return false;
    };
    if !has_leading_zero_bits(&start.x, params.audit_bits) {
        return false;
    }
    let (mut pt, mut neg_e) = canon(&start);
    let mut dist = *p;
    for _ in 0..max_steps {
        let Some(s) = step_cpu(&pt, table) else {
            return false;
        };
        dist = dist.add_signed(neg_e, table.dists[s.jump]);
        if s.flip {
            neg_e = !neg_e;
        }
        pt = s.point;
        if has_leading_zero_bits(&pt.x, params.audit_bits) {
            return pt.x == *x && dist == *d;
        }
    }
    false
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TwV3Kangaroo {
    pub pos: AffinePoint,
    pub neg_e: bool,
    pub dist: SDist,
    pub last_audit: SDist,
    pub quiet: u32,
    pub anchor: SDist,
    pub checks: u32,
    pub ahead: u32,
    pub frozen: bool,
}

impl TwV3Kangaroo {
    pub fn from_point_and_dist(pt: AffinePoint, dist: SDist, last_audit: SDist) -> Self {
        let (pos, flip) = canon(&pt);
        Self {
            pos,
            neg_e: flip,
            dist,
            last_audit,
            quiet: 0,
            anchor: SDist::ZERO,
            checks: 0,
            ahead: 0,
            frozen: false,
        }
    }

    fn pack_meta_hot(&self) -> u32 {
        (self.ahead & 0x7FF)
            | ((self.frozen as u32) << 11)
            | ((self.dist.neg as u32) << 12)
            | ((self.neg_e as u32) << 13)
            | (self.quiet.min(262_143) << 14)
    }

    fn unpack_meta_hot(meta: u32) -> (u32, bool, bool, bool, u32) {
        let ahead = meta & 0x7FF;
        let frozen = ((meta >> 11) & 1) != 0;
        let d_neg = ((meta >> 12) & 1) != 0;
        let neg_e = ((meta >> 13) & 1) != 0;
        let quiet = meta >> 14;
        (ahead, frozen, d_neg, neg_e, quiet)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TwV3FoundDp {
    pub k: usize,
    pub x: FieldElement,
    pub d: SDist,
    pub p: SDist,
}

impl TwV3FoundDp {
    pub fn to_wire_entry(&self) -> TwV3DpWireEntry {
        let bytes = self.x.to_be_bytes();
        let mut x_hex = String::with_capacity(64);
        for b in bytes {
            x_hex.push_str(&format!("{b:02x}"));
        }
        TwV3DpWireEntry {
            k: self.k as u64,
            x: x_hex,
            d: self.d.to_hex(),
            p: self.p.to_hex(),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TwV3DpWireEntry {
    pub k: u64,
    pub x: String,
    pub d: String,
    pub p: String,
}

/// Exact CPU reference batch walk matching `btcpuzzle-v2`'s `kangaroo_v3::walk` line-for-line.
#[cfg(test)]
pub fn walk_cpu(
    herd: &mut [TwV3Kangaroo],
    table: &TwV3JumpTable,
    params: &TwV3Params,
    steps: u32,
) -> (Vec<TwV3FoundDp>, Vec<usize>, u64) {
    let n = herd.len();
    let m = table.pts.len();
    let check_bits = checkpoint_bits(m);
    let quiet_limit = (TW_V3_QUIET_CHECKPOINT_SPACINGS << check_bits) as u32;
    let mut dxs = vec![FieldElement::ZERO; n];
    let mut scratch = vec![FieldElement::ZERO; n];
    let mut found = Vec::new();
    let mut exhausted = Vec::new();
    let mut adds = 0u64;

    for _ in 0..steps {
        for (i, k) in herd.iter().enumerate() {
            if k.frozen {
                dxs[i] = FieldElement::ONE;
            } else {
                let j = (jump_index(&k.pos.x, m) + k.ahead as usize) & (m - 1);
                let dx = table.pts[j].x.sub(&k.pos.x);
                dxs[i] = if dx.is_zero() { FieldElement::ONE } else { dx };
            }
        }
        FieldElement::batch_inv_in_place(&mut dxs, &mut scratch);

        for i in 0..n {
            if herd[i].frozen {
                continue;
            }
            let k = &mut herd[i];
            let j = (jump_index(&k.pos.x, m) + k.ahead as usize) & (m - 1);
            let q = &table.pts[j];
            if q.x == k.pos.x {
                k.frozen = true;
                exhausted.push(i);
                continue;
            }
            adds += 1;
            let t = k.pos.add_with_inv_dx(q, &dxs[i]);
            if undoes(&t, j, m) {
                k.ahead += 1;
                if k.ahead as usize >= m {
                    k.frozen = true;
                    exhausted.push(i);
                }
                continue;
            }
            let (point, flip) = canon(&t);
            let step_adds = k.ahead + 1;
            k.ahead = 0;
            k.dist = k.dist.add_signed(k.neg_e, table.dists[j]);
            if flip {
                k.neg_e = !k.neg_e;
            }
            k.pos = point;
            k.quiet = k.quiet.saturating_add(step_adds).min(262_143);

            if has_leading_zero_bits(&k.pos.x, check_bits) {
                if k.checks > 0 && k.dist == k.anchor {
                    k.frozen = true;
                    exhausted.push(i);
                    continue;
                }
                k.checks = k.checks.saturating_add(1);
                if k.checks.is_power_of_two() {
                    k.anchor = k.dist;
                }
                k.quiet = 0;
            }
            if has_leading_zero_bits(&k.pos.x, params.audit_bits) {
                if k.dist == k.last_audit {
                    k.frozen = true;
                    exhausted.push(i);
                    continue;
                }
                if has_leading_zero_bits(&k.pos.x, params.dp_bits) && !k.last_audit.is_zero() {
                    found.push(TwV3FoundDp {
                        k: i,
                        x: k.pos.x,
                        d: k.dist,
                        p: k.last_audit,
                    });
                }
                k.last_audit = k.dist;
            }
            if k.dist.bit_len() >= params.max_distance_bits || k.quiet > quiet_limit {
                k.frozen = true;
                exhausted.push(i);
            }
        }
    }
    (found, exhausted, adds)
}

// ---------------------------------------------------------------------------
// Fast SHA-256 CTR-DRBG random seeding + batched fixed-base seeding & restore
// ---------------------------------------------------------------------------

static DRBG_COUNTER: AtomicU64 = AtomicU64::new(1);

fn fresh_entropy_seed() -> [u8; 32] {
    let mut raw = [0u8; 56];
    for chunk in 0..4 {
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u64(DRBG_COUNTER.fetch_add(1, AtomicOrdering::Relaxed));
        raw[chunk * 8..(chunk + 1) * 8].copy_from_slice(&hasher.finish().to_le_bytes());
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    raw[32..48].copy_from_slice(&nanos.to_le_bytes());
    let pid = std::process::id() as u64;
    raw[48..56].copy_from_slice(&pid.to_le_bytes());
    sha256(&raw)
}

fn random_dist_below_bits(seed: &[u8; 32], idx: u64, start_bits: u32) -> SDist {
    let mut attempt: u64 = 0;
    loop {
        let mut msg = [0u8; 48];
        msg[0..32].copy_from_slice(seed);
        msg[32..40].copy_from_slice(&idx.to_le_bytes());
        msg[40..48].copy_from_slice(&attempt.to_le_bytes());
        let digest = sha256(&msg);
        let mut mag = [
            u64::from_le_bytes(digest[0..8].try_into().unwrap()),
            u64::from_le_bytes(digest[8..16].try_into().unwrap()),
            u64::from_le_bytes(digest[16..24].try_into().unwrap()),
        ];
        for limb_idx in 0..3 {
            let lo = (limb_idx as u32) * 64;
            if start_bits <= lo {
                mag[limb_idx] = 0;
            } else if start_bits < lo + 64 {
                mag[limb_idx] &= (1u64 << (start_bits - lo)) - 1;
            }
        }
        if (mag[0] | mag[1] | mag[2]) != 0 {
            return SDist::positive(mag);
        }
        attempt = attempt.wrapping_add(1);
    }
}

/// Generates `count` independent fresh kangaroos in parallel using 8-bit windowed `G` + batch inv.
pub fn seed_fresh_kangaroos(base: &AffinePoint, count: usize, start_bits: u32) -> Vec<TwV3Kangaroo> {
    if count == 0 {
        return Vec::new();
    }
    let seed = fresh_entropy_seed();
    const CHUNK: usize = 4096;
    let dists: Vec<SDist> = (0..count)
        .into_par_iter()
        .map(|i| random_dist_below_bits(&seed, i as u64, start_bits))
        .collect();
    let mut out = Vec::with_capacity(count);
    let chunks: Vec<Vec<TwV3Kangaroo>> = dists
        .par_chunks(CHUNK)
        .map(|d_chunk| {
            let scalars: Vec<[u64; 4]> = d_chunk.iter().map(SDist::scalar_mod_n).collect();
            let pts = batch_add_base_mul_gen(base, &scalars);
            pts.into_iter()
                .zip(d_chunk.iter())
                .map(|(pt, &d)| {
                    if pt.infinity {
                        // Astronomically unlikely fallback (1 in 2^256).
                        let fallback = SDist::positive([1, 0, 0]);
                        TwV3Kangaroo::from_point_and_dist(
                            point_at(base, &fallback).unwrap(),
                            fallback,
                            SDist::ZERO,
                        )
                    } else {
                        TwV3Kangaroo::from_point_and_dist(pt, d, SDist::ZERO)
                    }
                })
                .collect()
        })
        .collect();
    for c in chunks {
        out.extend(c);
    }
    out
}

/// Restores saved `(dist, last_audit)` kangaroos in parallel using 8-bit windowed `G` + batch inv.
pub fn restore_kangaroos(
    base: &AffinePoint,
    saved: &[(SDist, SDist)],
    target_count: usize,
    start_bits: u32,
) -> Vec<TwV3Kangaroo> {
    let take = saved.len().min(target_count);
    const CHUNK: usize = 4096;
    let restored_chunks: Vec<Vec<TwV3Kangaroo>> = saved[..take]
        .par_chunks(CHUNK)
        .map(|slice| {
            let scalars: Vec<[u64; 4]> = slice.iter().map(|(d, _)| d.scalar_mod_n()).collect();
            let pts = batch_add_base_mul_gen(base, &scalars);
            pts.into_iter()
                .zip(slice.iter())
                .map(|(pt, &(d, last_audit))| {
                    if pt.infinity || d.is_zero() {
                        let fallback = seed_fresh_kangaroos(base, 1, start_bits)[0];
                        fallback
                    } else {
                        TwV3Kangaroo::from_point_and_dist(pt, d, last_audit)
                    }
                })
                .collect()
        })
        .collect();
    let mut herd = Vec::with_capacity(target_count);
    for c in restored_chunks {
        herd.extend(c);
    }
    if herd.len() < target_count {
        let extra = seed_fresh_kangaroos(base, target_count - herd.len(), start_bits);
        herd.extend(extra);
    }
    herd
}

// ---------------------------------------------------------------------------
// Atomic `BPKC3` binary checkpoint persistence
// ---------------------------------------------------------------------------

pub struct TwV3Checkpoint {
    pub job_id: String,
    pub epoch: u32,
    pub base_index: u64,
    pub base_point: String,
    pub kangaroos: Vec<(SDist, SDist)>,
}

pub fn save_checkpoint(path: &Path, ck: &TwV3Checkpoint) -> Result<(), String> {
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)
            .map_err(|e| format!("Failed creating checkpoint dir {}: {e}", parent.display()))?;
    }
    let header = serde_json::json!({
        "jobId": ck.job_id,
        "epoch": ck.epoch,
        "baseIndex": ck.base_index,
        "basePoint": ck.base_point,
    });
    let header_bytes = header.to_string().into_bytes();
    let payload_bytes = ck
        .kangaroos
        .len()
        .checked_mul(2 * CHECKPOINT_SD_BYTES)
        .ok_or_else(|| "Checkpoint kangaroo count overflows byte size".to_string())?;
    let mut buf = Vec::with_capacity(
        CHECKPOINT_MAGIC.len() + header_bytes.len() + 9 + payload_bytes + 32,
    );
    buf.extend_from_slice(CHECKPOINT_MAGIC);
    buf.extend_from_slice(&header_bytes);
    buf.push(b'\n');
    buf.extend_from_slice(&(ck.kangaroos.len() as u64).to_le_bytes());
    for (d, a) in &ck.kangaroos {
        d.encode_bpkc3(&mut buf);
        a.encode_bpkc3(&mut buf);
    }
    let checksum = sha256(&buf);
    buf.extend_from_slice(&checksum);

    let mut tmp_os = path.as_os_str().to_os_string();
    tmp_os.push(format!(".{}.tmp", std::process::id()));
    let tmp = std::path::PathBuf::from(tmp_os);
    {
        let mut f = fs::File::create(&tmp)
            .map_err(|e| format!("Failed creating temp checkpoint {}: {e}", tmp.display()))?;
        f.write_all(&buf)
            .map_err(|e| format!("Failed writing checkpoint {}: {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("Failed fsync checkpoint {}: {e}", tmp.display()))?;
    }
    fs::rename(&tmp, path)
        .map_err(|e| format!("Failed renaming checkpoint to {}: {e}", path.display()))
}

pub fn load_checkpoint(path: &Path) -> Option<TwV3Checkpoint> {
    let bytes = match fs::read(path) {
        Ok(b) => b,
        Err(err) => {
            if err.kind() != std::io::ErrorKind::NotFound {
                eprintln!("[tw-v3] WARNING: failed reading checkpoint {}: {err}", path.display());
            }
            return None;
        }
    };
    if bytes.len() < CHECKPOINT_MAGIC.len() + 32 || !bytes.starts_with(CHECKPOINT_MAGIC) {
        eprintln!("[tw-v3] WARNING: invalid checkpoint header/size in {}", path.display());
        return None;
    }
    let (body, sum) = bytes.split_at(bytes.len() - 32);
    if sha256(body) != sum {
        eprintln!("[tw-v3] WARNING: checkpoint SHA-256 mismatch in {}", path.display());
        return None;
    }
    let rest = &body[CHECKPOINT_MAGIC.len()..];
    let Some(nl) = rest.iter().position(|&b| b == b'\n') else {
        eprintln!("[tw-v3] WARNING: malformed checkpoint newline in {}", path.display());
        return None;
    };
    let header: serde_json::Value = match serde_json::from_slice(&rest[..nl]) {
        Ok(v) => v,
        Err(err) => {
            eprintln!("[tw-v3] WARNING: invalid checkpoint JSON header in {}: {err}", path.display());
            return None;
        }
    };
    let mut p = &rest[nl + 1..];
    let Some(count_bytes) = p.get(..8).and_then(|s| s.try_into().ok()) else {
        eprintln!("[tw-v3] WARNING: truncated checkpoint kangaroo count in {}", path.display());
        return None;
    };
    let Ok(count) = usize::try_from(u64::from_le_bytes(count_bytes)) else {
        eprintln!("[tw-v3] WARNING: checkpoint kangaroo count exceeds usize in {}", path.display());
        return None;
    };
    p = &p[8..];
    if count.checked_mul(2 * CHECKPOINT_SD_BYTES) != Some(p.len()) {
        eprintln!("[tw-v3] WARNING: checkpoint payload length mismatch in {}", path.display());
        return None;
    }
    let mut kangaroos = Vec::with_capacity(count);
    for chunk in p.chunks_exact(2 * CHECKPOINT_SD_BYTES) {
        let Some(d) = SDist::decode_bpkc3(&chunk[..CHECKPOINT_SD_BYTES]) else {
            eprintln!("[tw-v3] WARNING: corrupt distance entry in {}", path.display());
            return None;
        };
        let Some(a) = SDist::decode_bpkc3(&chunk[CHECKPOINT_SD_BYTES..]) else {
            eprintln!("[tw-v3] WARNING: corrupt audit entry in {}", path.display());
            return None;
        };
        kangaroos.push((d, a));
    }
    let epoch_u64 = header["epoch"].as_u64()?;
    let epoch = u32::try_from(epoch_u64).ok()?;
    Some(TwV3Checkpoint {
        job_id: header["jobId"].as_str()?.to_string(),
        epoch,
        base_index: header["baseIndex"].as_u64()?,
        base_point: header["basePoint"].as_str()?.to_string(),
        kangaroos,
    })
}

// ---------------------------------------------------------------------------
// Native CUDA PTX `TwV3CudaEngine`
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
struct CudaTwV3Jump {
    x: [u64; 4],
    y: [u64; 4],
    dist: [u64; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CudaTwV3DpRecord {
    x: [u64; 4],
    d_mag: [u64; 3],
    p_mag: [u64; 3],
    k_idx: u32,
    flags: u32,
    pad: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct CudaTwV3ReseedRecord {
    x: [u64; 4],
    y: [u64; 4],
    d_lo: [u64; 2],
    d_hi: u32,
    meta: u32,
    k_idx: u32,
    pad: u32,
}

pub struct TwV3CudaEngine {
    api: CudaApi,
    ctx: *mut c_void,
    module: *mut c_void,
    step_kernel: *mut c_void,
    scatter_kernel: *mut c_void,
    pub device_id: i32,
    pub device_name: String,
    pub sm_count: i32,
}

impl TwV3CudaEngine {
    pub fn for_device(device_id: i32) -> Result<Self, String> {
        let api = CudaApi::load()?;
        check_cu(unsafe { (api.cu_init)(0) }, "cuInit")?;

        let mut dev: i32 = 0;
        check_cu(unsafe { (api.cu_device_get)(&mut dev, device_id) }, "cuDeviceGet")?;

        let mut name_buf = [0u8; 128];
        check_cu(
            unsafe { (api.cu_device_get_name)(name_buf.as_mut_ptr(), name_buf.len() as i32, dev) },
            "cuDeviceGetName",
        )?;
        let device_name = CStr::from_bytes_until_nul(&name_buf)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| format!("NVIDIA CUDA GPU #{device_id}"));

        let mut sm_count: i32 = 0;
        check_cu(
            unsafe {
                (api.cu_device_get_attribute)(
                    &mut sm_count,
                    CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    dev,
                )
            },
            "cuDeviceGetAttribute(MULTIPROCESSOR_COUNT)",
        )?;

        let mut ctx: *mut c_void = ptr::null_mut();
        check_cu(unsafe { (api.cu_ctx_create)(&mut ctx, 0, dev) }, "cuCtxCreate_v2")?;

        let ptx_source = generate_tw_v3_ptx();
        let ptx_cstr = match CString::new(ptx_source) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    let _ = (api.cu_ctx_destroy)(ctx);
                }
                return Err(format!("Invalid tw-v3 PTX string (interior NUL): {e}"));
            }
        };

        let mut info_log = vec![0u8; JIT_LOG_CAPACITY];
        let mut err_log = vec![0u8; JIT_LOG_CAPACITY];
        let mut opts = [
            CU_JIT_INFO_LOG_BUFFER,
            CU_JIT_INFO_LOG_BUFFER_SIZE_BYTES,
            CU_JIT_ERROR_LOG_BUFFER,
            CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES,
        ];
        let mut opt_vals: [*mut c_void; 4] = [
            info_log.as_mut_ptr() as *mut c_void,
            JIT_LOG_CAPACITY as *mut c_void,
            err_log.as_mut_ptr() as *mut c_void,
            JIT_LOG_CAPACITY as *mut c_void,
        ];

        let mut module: *mut c_void = ptr::null_mut();
        let rc = unsafe {
            (api.cu_module_load_data_ex)(
                &mut module,
                ptx_cstr.as_ptr() as *const c_void,
                opts.len() as u32,
                opts.as_mut_ptr(),
                opt_vals.as_mut_ptr(),
            )
        };
        if rc != CUDA_SUCCESS {
            let err_msg = CStr::from_bytes_until_nul(&err_log)
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_default();
            unsafe {
                let _ = (api.cu_ctx_destroy)(ctx);
            }
            return Err(format!("tw-v3 PTX JIT compilation failed (code {rc}): {err_msg}"));
        }

        let mut step_kernel: *mut c_void = ptr::null_mut();
        let kernel_name = b"tw_v3_step_kernel\0";
        if let Err(e) = check_cu(
            unsafe { (api.cu_module_get_function)(&mut step_kernel, module, kernel_name.as_ptr()) },
            "cuModuleGetFunction(tw_v3_step_kernel)",
        ) {
            unsafe {
                let _ = (api.cu_module_unload)(module);
                let _ = (api.cu_ctx_destroy)(ctx);
            }
            return Err(e);
        }

        let mut scatter_kernel: *mut c_void = ptr::null_mut();
        let scatter_name = b"tw_v3_scatter_reseed\0";
        if let Err(e) = check_cu(
            unsafe {
                (api.cu_module_get_function)(&mut scatter_kernel, module, scatter_name.as_ptr())
            },
            "cuModuleGetFunction(tw_v3_scatter_reseed)",
        ) {
            unsafe {
                let _ = (api.cu_module_unload)(module);
                let _ = (api.cu_ctx_destroy)(ctx);
            }
            return Err(e);
        }

        Ok(Self {
            api,
            ctx,
            module,
            step_kernel,
            scatter_kernel,
            device_id,
            device_name,
            sm_count,
        })
    }

    fn bind_ctx(&self) -> Result<(), String> {
        check_cu(
            unsafe { (self.api.cu_ctx_set_current)(self.ctx) },
            "cuCtxSetCurrent(TwV3CudaEngine)",
        )
    }

    pub fn recommended_geometry(&self, max_kangaroos: u64) -> (u32, u32) {
        let mut blocks = ((self.sm_count.max(1) as u32) * DEFAULT_TW_V3_BLOCKS_PER_SM).max(1);
        let mut batch = DEFAULT_TW_V3_BATCH;
        while (blocks as u64) * (TW_V3_CUDA_BLOCK_SIZE as u64) * (batch as u64) > max_kangaroos && batch > 1 {
            batch -= 1;
        }
        while (blocks as u64) * (TW_V3_CUDA_BLOCK_SIZE as u64) * (batch as u64) > max_kangaroos && blocks > 1 {
            blocks -= 1;
        }
        (blocks, batch)
    }

    pub fn create_session<'a>(
        &'a self,
        blocks: u32,
        batch: u32,
        params: &TwV3Params,
        table: &TwV3JumpTable,
        initial: &[TwV3Kangaroo],
    ) -> Result<TwV3GpuSession<'a>, String> {
        self.bind_ctx()?;
        if blocks == 0 || batch == 0 {
            return Err("tw-v3 session requires blocks > 0 and batch > 0".to_string());
        }
        let num_threads = blocks * TW_V3_CUDA_BLOCK_SIZE;
        let num_kangaroos = (num_threads * batch) as usize;
        if initial.len() != num_kangaroos {
            return Err(format!(
                "Initial herd len {} != geometry num_kangaroos {}",
                initial.len(),
                num_kangaroos
            ));
        }
        let jump_count = table.pts.len();
        let smem_bytes = jump_count * TW_V3_JUMP_ENTRY_BYTES;
        check_cu(
            unsafe {
                (self.api.cu_func_set_attribute)(
                    self.step_kernel,
                    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem_bytes as i32,
                )
            },
            "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
        )?;

        let cuda_jumps: Vec<CudaTwV3Jump> = table
            .pts
            .iter()
            .zip(table.dists.iter())
            .map(|(pt, &dist)| CudaTwV3Jump {
                x: pt.x.limbs,
                y: pt.y.limbs,
                dist,
            })
            .collect();
        let d_jumps = DeviceBuffer::alloc(&self.api, std::mem::size_of_val(cuda_jumps.as_slice()))?;
        d_jumps.upload_slice(&cuda_jumps)?;

        let mut x_lo = Vec::with_capacity(num_kangaroos);
        let mut x_hi = Vec::with_capacity(num_kangaroos);
        let mut y_lo = Vec::with_capacity(num_kangaroos);
        let mut y_hi = Vec::with_capacity(num_kangaroos);
        let mut d_lo = Vec::with_capacity(num_kangaroos);
        let mut d_hi = Vec::with_capacity(num_kangaroos);
        let mut meta = Vec::with_capacity(num_kangaroos);
        let mut checks = Vec::with_capacity(num_kangaroos);
        let mut anchor_lo = Vec::with_capacity(num_kangaroos);
        let mut anchor_hi = Vec::with_capacity(num_kangaroos);
        let mut audit_lo = Vec::with_capacity(num_kangaroos);
        let mut audit_hi = Vec::with_capacity(num_kangaroos);

        for (k_i, k) in initial.iter().enumerate() {
            if k.dist.mag[2] > u32::MAX as u64 {
                return Err(format!(
                    "Kangaroo #{k_i} distance limb[2] (0x{:x}) exceeds 160-bit GPU d_hi capacity",
                    k.dist.mag[2]
                ));
            }
            x_lo.push([k.pos.x.limbs[0], k.pos.x.limbs[1]]);
            x_hi.push([k.pos.x.limbs[2], k.pos.x.limbs[3]]);
            y_lo.push([k.pos.y.limbs[0], k.pos.y.limbs[1]]);
            y_hi.push([k.pos.y.limbs[2], k.pos.y.limbs[3]]);
            d_lo.push([k.dist.mag[0], k.dist.mag[1]]);
            d_hi.push(k.dist.mag[2] as u32);
            meta.push(k.pack_meta_hot());
            checks.push(k.checks);
            anchor_lo.push([k.anchor.mag[0], k.anchor.mag[1]]);
            anchor_hi.push(k.anchor.to_signed_hi());
            audit_lo.push([k.last_audit.mag[0], k.last_audit.mag[1]]);
            audit_hi.push(k.last_audit.to_signed_hi());
        }

        let b16 = num_kangaroos * 16;
        let b8 = num_kangaroos * 8;
        let b4 = num_kangaroos * 4;
        let d_x_lo = DeviceBuffer::alloc(&self.api, b16)?;
        let d_x_hi = DeviceBuffer::alloc(&self.api, b16)?;
        let d_y_lo = DeviceBuffer::alloc(&self.api, b16)?;
        let d_y_hi = DeviceBuffer::alloc(&self.api, b16)?;
        let d_d_lo = DeviceBuffer::alloc(&self.api, b16)?;
        let d_d_hi = DeviceBuffer::alloc(&self.api, b4)?;
        let d_meta = DeviceBuffer::alloc(&self.api, b4)?;
        let d_checks = DeviceBuffer::alloc(&self.api, b4)?;
        let d_anchor_lo = DeviceBuffer::alloc(&self.api, b16)?;
        let d_anchor_hi = DeviceBuffer::alloc(&self.api, b8)?;
        let d_audit_lo = DeviceBuffer::alloc(&self.api, b16)?;
        let d_audit_hi = DeviceBuffer::alloc(&self.api, b8)?;
        let d_pref_lo = DeviceBuffer::alloc(&self.api, b16)?;
        let d_pref_hi = DeviceBuffer::alloc(&self.api, b16)?;

        d_x_lo.upload_slice(&x_lo)?;
        d_x_hi.upload_slice(&x_hi)?;
        d_y_lo.upload_slice(&y_lo)?;
        d_y_hi.upload_slice(&y_hi)?;
        d_d_lo.upload_slice(&d_lo)?;
        d_d_hi.upload_slice(&d_hi)?;
        d_meta.upload_slice(&meta)?;
        d_checks.upload_slice(&checks)?;
        d_anchor_lo.upload_slice(&anchor_lo)?;
        d_anchor_hi.upload_slice(&anchor_hi)?;
        d_audit_lo.upload_slice(&audit_lo)?;
        d_audit_hi.upload_slice(&audit_hi)?;

        let d_dp_out = DeviceBuffer::alloc(
            &self.api,
            (MAX_TW_V3_DPS_PER_DISPATCH as usize) * std::mem::size_of::<CudaTwV3DpRecord>(),
        )?;
        let d_dp_counter = DeviceBuffer::alloc(&self.api, 4)?;
        let d_exh_out = DeviceBuffer::alloc(&self.api, (MAX_TW_V3_EXH_PER_DISPATCH as usize) * 4)?;
        let d_exh_counter = DeviceBuffer::alloc(&self.api, 4)?;
        let d_adds_out = DeviceBuffer::alloc(&self.api, 8)?;
        let d_reseed_stage = DeviceBuffer::alloc(
            &self.api,
            (MAX_TW_V3_EXH_PER_DISPATCH as usize) * std::mem::size_of::<CudaTwV3ReseedRecord>(),
        )?;

        let check_bits = checkpoint_bits(jump_count);
        let dist_lim = dist_limit_u192(params.max_distance_bits)?;

        Ok(TwV3GpuSession {
            engine: self,
            blocks,
            num_threads,
            batch,
            num_kangaroos,
            jump_mask: (jump_count - 1) as u32,
            smem_bytes: smem_bytes as u32,
            check_shift: 64 - check_bits,
            audit_shift: 64 - params.audit_bits,
            dp_shift: 64 - params.dp_bits,
            quiet_limit: (TW_V3_QUIET_CHECKPOINT_SPACINGS << check_bits) as u32,
            dist_lim,
            d_jumps,
            d_x_lo,
            d_x_hi,
            d_y_lo,
            d_y_hi,
            d_d_lo,
            d_d_hi,
            d_meta,
            d_checks,
            d_anchor_lo,
            d_anchor_hi,
            d_audit_lo,
            d_audit_hi,
            d_pref_lo,
            d_pref_hi,
            d_dp_out,
            d_dp_counter,
            d_exh_out,
            d_exh_counter,
            d_adds_out,
            d_reseed_stage,
            host_dp_buf: vec![CudaTwV3DpRecord::default(); MAX_TW_V3_DPS_PER_DISPATCH as usize],
            host_exh_buf: vec![0u32; MAX_TW_V3_EXH_PER_DISPATCH as usize],
        })
    }

    /// Benchmarks `#140` 512-jump `tw-v3` throughput across `(blocks, batch)` geometries.
    pub fn benchmark_throughput(
        &self,
        blocks: u32,
        batch: u32,
        steps_per_dispatch: u32,
        dispatches: u32,
        jump_count: usize,
    ) -> Result<(u64, f64, f64), String> {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut jump_dists = Vec::with_capacity(jump_count);
        for _ in 0..jump_count {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let lo = s | 1;
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let hi = s & 0x0FFF_FFFF_FFFF;
            jump_dists.push([lo, hi]);
        }
        let params = TwV3Params {
            dp_bits: 36,
            audit_bits: 16,
            start_bits: 136,
            max_distance_bits: 140,
            jump_distances: jump_dists.clone(),
        };
        let table = TwV3JumpTable::build(&jump_dists)?;
        let base = scalar_mul_gen_u256([0x1234_5678, 0x9ABC_DEF0, 0xCAFE_BABE, 0]);
        let n = (blocks * TW_V3_CUDA_BLOCK_SIZE * batch) as usize;
        let initial = seed_fresh_kangaroos(&base, n, params.start_bits);
        let mut session = self.create_session(blocks, batch, &params, &table, &initial)?;

        // Warmup dispatch
        let _ = session.step_dispatch(32)?;

        let started = Instant::now();
        let mut total_adds = 0u64;
        for _ in 0..dispatches {
            let (_dps, _exh, adds) = session.step_dispatch(steps_per_dispatch)?;
            total_adds = total_adds.saturating_add(adds);
        }
        let elapsed = started.elapsed().as_secs_f64();
        Ok((total_adds, elapsed, (total_adds as f64) / elapsed.max(1e-9)))
    }
}

impl Drop for TwV3CudaEngine {
    fn drop(&mut self) {
        unsafe {
            if !self.module.is_null() {
                let _ = (self.api.cu_module_unload)(self.module);
            }
            if !self.ctx.is_null() {
                let _ = (self.api.cu_ctx_destroy)(self.ctx);
            }
        }
    }
}

pub struct TwV3GpuSession<'a> {
    engine: &'a TwV3CudaEngine,
    pub blocks: u32,
    pub num_threads: u32,
    pub batch: u32,
    pub num_kangaroos: usize,
    jump_mask: u32,
    smem_bytes: u32,
    check_shift: u32,
    audit_shift: u32,
    dp_shift: u32,
    quiet_limit: u32,
    dist_lim: [u64; 3],
    d_jumps: DeviceBuffer<'a>,
    d_x_lo: DeviceBuffer<'a>,
    d_x_hi: DeviceBuffer<'a>,
    d_y_lo: DeviceBuffer<'a>,
    d_y_hi: DeviceBuffer<'a>,
    d_d_lo: DeviceBuffer<'a>,
    d_d_hi: DeviceBuffer<'a>,
    d_meta: DeviceBuffer<'a>,
    d_checks: DeviceBuffer<'a>,
    d_anchor_lo: DeviceBuffer<'a>,
    d_anchor_hi: DeviceBuffer<'a>,
    d_audit_lo: DeviceBuffer<'a>,
    d_audit_hi: DeviceBuffer<'a>,
    d_pref_lo: DeviceBuffer<'a>,
    d_pref_hi: DeviceBuffer<'a>,
    d_dp_out: DeviceBuffer<'a>,
    d_dp_counter: DeviceBuffer<'a>,
    d_exh_out: DeviceBuffer<'a>,
    d_exh_counter: DeviceBuffer<'a>,
    d_adds_out: DeviceBuffer<'a>,
    d_reseed_stage: DeviceBuffer<'a>,
    host_dp_buf: Vec<CudaTwV3DpRecord>,
    host_exh_buf: Vec<u32>,
}

impl<'a> TwV3GpuSession<'a> {
    pub fn step_dispatch(
        &mut self,
        steps_per_dispatch: u32,
    ) -> Result<(Vec<TwV3FoundDp>, Vec<usize>, u64), String> {
        self.engine.bind_ctx()?;
        if steps_per_dispatch == 0 {
            return Ok((Vec::new(), Vec::new(), 0));
        }
        self.d_dp_counter.zero_u32(1)?;
        self.d_exh_counter.zero_u32(1)?;
        self.d_adds_out.zero_u32(2)?;

        let mut p_jumps = self.d_jumps.ptr;
        let mut p_x_lo = self.d_x_lo.ptr;
        let mut p_x_hi = self.d_x_hi.ptr;
        let mut p_y_lo = self.d_y_lo.ptr;
        let mut p_y_hi = self.d_y_hi.ptr;
        let mut p_d_lo = self.d_d_lo.ptr;
        let mut p_d_hi = self.d_d_hi.ptr;
        let mut p_meta = self.d_meta.ptr;
        let mut p_checks = self.d_checks.ptr;
        let mut p_anchor_lo = self.d_anchor_lo.ptr;
        let mut p_anchor_hi = self.d_anchor_hi.ptr;
        let mut p_audit_lo = self.d_audit_lo.ptr;
        let mut p_audit_hi = self.d_audit_hi.ptr;
        let mut p_pref_lo = self.d_pref_lo.ptr;
        let mut p_pref_hi = self.d_pref_hi.ptr;
        let mut p_dp_out = self.d_dp_out.ptr;
        let mut p_dp_counter = self.d_dp_counter.ptr;
        let mut p_exh_out = self.d_exh_out.ptr;
        let mut p_exh_counter = self.d_exh_counter.ptr;
        let mut p_adds_out = self.d_adds_out.ptr;
        let mut p_num_threads = self.num_threads;
        let mut p_batch = self.batch;
        let mut p_steps = steps_per_dispatch;
        let mut p_jump_mask = self.jump_mask;
        let mut p_check_shift = self.check_shift;
        let mut p_audit_shift = self.audit_shift;
        let mut p_dp_shift = self.dp_shift;
        let mut p_quiet_limit = self.quiet_limit;
        let mut p_max_dps = MAX_TW_V3_DPS_PER_DISPATCH;
        let mut p_max_exh = MAX_TW_V3_EXH_PER_DISPATCH;
        let mut p_dist_lim0 = self.dist_lim[0];
        let mut p_dist_lim1 = self.dist_lim[1];
        let mut p_dist_lim2 = self.dist_lim[2];

        let mut args: [*mut c_void; 33] = [
            (&mut p_jumps as *mut u64).cast(),
            (&mut p_x_lo as *mut u64).cast(),
            (&mut p_x_hi as *mut u64).cast(),
            (&mut p_y_lo as *mut u64).cast(),
            (&mut p_y_hi as *mut u64).cast(),
            (&mut p_d_lo as *mut u64).cast(),
            (&mut p_d_hi as *mut u64).cast(),
            (&mut p_meta as *mut u64).cast(),
            (&mut p_checks as *mut u64).cast(),
            (&mut p_anchor_lo as *mut u64).cast(),
            (&mut p_anchor_hi as *mut u64).cast(),
            (&mut p_audit_lo as *mut u64).cast(),
            (&mut p_audit_hi as *mut u64).cast(),
            (&mut p_pref_lo as *mut u64).cast(),
            (&mut p_pref_hi as *mut u64).cast(),
            (&mut p_dp_out as *mut u64).cast(),
            (&mut p_dp_counter as *mut u64).cast(),
            (&mut p_exh_out as *mut u64).cast(),
            (&mut p_exh_counter as *mut u64).cast(),
            (&mut p_adds_out as *mut u64).cast(),
            (&mut p_num_threads as *mut u32).cast(),
            (&mut p_batch as *mut u32).cast(),
            (&mut p_steps as *mut u32).cast(),
            (&mut p_jump_mask as *mut u32).cast(),
            (&mut p_check_shift as *mut u32).cast(),
            (&mut p_audit_shift as *mut u32).cast(),
            (&mut p_dp_shift as *mut u32).cast(),
            (&mut p_quiet_limit as *mut u32).cast(),
            (&mut p_max_dps as *mut u32).cast(),
            (&mut p_max_exh as *mut u32).cast(),
            (&mut p_dist_lim0 as *mut u64).cast(),
            (&mut p_dist_lim1 as *mut u64).cast(),
            (&mut p_dist_lim2 as *mut u64).cast(),
        ];

        check_cu(
            unsafe {
                (self.engine.api.cu_launch_kernel)(
                    self.engine.step_kernel,
                    self.blocks,
                    1,
                    1,
                    TW_V3_CUDA_BLOCK_SIZE,
                    1,
                    1,
                    self.smem_bytes,
                    ptr::null_mut(),
                    args.as_mut_ptr(),
                    ptr::null_mut(),
                )
            },
            "cuLaunchKernel(tw_v3_step_kernel)",
        )?;
        check_cu(
            unsafe { (self.engine.api.cu_ctx_synchronize)() },
            "cuCtxSynchronize(tw_v3)",
        )?;

        let mut dp_cnt = [0u32; 1];
        let mut exh_cnt = [0u32; 1];
        let mut adds_arr = [0u64; 1];
        self.d_dp_counter.download_slice(&mut dp_cnt)?;
        self.d_exh_counter.download_slice(&mut exh_cnt)?;
        self.d_adds_out.download_slice(&mut adds_arr)?;

        if dp_cnt[0] > MAX_TW_V3_DPS_PER_DISPATCH {
            eprintln!(
                "[tw-v3] WARNING: DP output buffer overflow ({} > {}), dropping excess DPs",
                dp_cnt[0], MAX_TW_V3_DPS_PER_DISPATCH
            );
        }
        let n_dps = (dp_cnt[0] as usize).min(MAX_TW_V3_DPS_PER_DISPATCH as usize);
        let mut dps = Vec::with_capacity(n_dps);
        if n_dps > 0 {
            let slice = &mut self.host_dp_buf[..n_dps];
            let byte_len = std::mem::size_of_val(slice);
            check_cu(
                unsafe {
                    (self.engine.api.cu_memcpy_dtoh)(
                        slice.as_mut_ptr() as *mut c_void,
                        self.d_dp_out.ptr,
                        byte_len,
                    )
                },
                "cuMemcpyDtoH(tw_v3_dps)",
            )?;
            for rec in slice {
                let d_neg = (rec.flags & 1) != 0;
                let p_neg = ((rec.flags >> 1) & 1) != 0;
                dps.push(TwV3FoundDp {
                    k: rec.k_idx as usize,
                    x: FieldElement::from_limbs(rec.x),
                    d: SDist {
                        neg: d_neg && (rec.d_mag[0] | rec.d_mag[1] | rec.d_mag[2]) != 0,
                        mag: rec.d_mag,
                    },
                    p: SDist {
                        neg: p_neg && (rec.p_mag[0] | rec.p_mag[1] | rec.p_mag[2]) != 0,
                        mag: rec.p_mag,
                    },
                });
            }
        }

        if exh_cnt[0] > MAX_TW_V3_EXH_PER_DISPATCH {
            eprintln!(
                "[tw-v3] WARNING: exhausted output buffer overflow ({} > {}), {} frozen kangaroos deferred",
                exh_cnt[0],
                MAX_TW_V3_EXH_PER_DISPATCH,
                exh_cnt[0] - MAX_TW_V3_EXH_PER_DISPATCH
            );
        }
        let n_exh = (exh_cnt[0] as usize).min(MAX_TW_V3_EXH_PER_DISPATCH as usize);
        let mut exhausted = Vec::with_capacity(n_exh);
        if n_exh > 0 {
            let slice = &mut self.host_exh_buf[..n_exh];
            let byte_len = std::mem::size_of_val(slice);
            check_cu(
                unsafe {
                    (self.engine.api.cu_memcpy_dtoh)(
                        slice.as_mut_ptr() as *mut c_void,
                        self.d_exh_out.ptr,
                        byte_len,
                    )
                },
                "cuMemcpyDtoH(tw_v3_exh)",
            )?;
            for &idx in slice.iter() {
                exhausted.push(idx as usize);
            }
        }

        Ok((dps, exhausted, adds_arr[0]))
    }

    /// Writes freshly reseeded kangaroos in a single DMA upload + GPU scatter kernel launch.
    pub fn write_kangaroos(&mut self, updates: &[(usize, TwV3Kangaroo)]) -> Result<usize, String> {
        self.engine.bind_ctx()?;
        if updates.is_empty() {
            return Ok(0);
        }
        let mut written_total = 0usize;
        const CHUNK: usize = MAX_TW_V3_EXH_PER_DISPATCH as usize;
        for chunk in updates.chunks(CHUNK) {
            let mut records = Vec::with_capacity(chunk.len());
            for &(idx, ref k) in chunk {
                if idx >= self.num_kangaroos {
                    continue;
                }
                if k.dist.mag[2] > u32::MAX as u64 {
                    return Err(format!(
                        "Reseed kangaroo #{idx} distance limb[2] (0x{:x}) exceeds 160-bit GPU d_hi capacity",
                        k.dist.mag[2]
                    ));
                }
                records.push(CudaTwV3ReseedRecord {
                    x: k.pos.x.limbs,
                    y: k.pos.y.limbs,
                    d_lo: [k.dist.mag[0], k.dist.mag[1]],
                    d_hi: k.dist.mag[2] as u32,
                    meta: k.pack_meta_hot(),
                    k_idx: idx as u32,
                    pad: 0,
                });
            }
            if records.is_empty() {
                continue;
            }
            written_total += records.len();
            self.d_reseed_stage.upload_slice(&records)?;

            let mut p_records = self.d_reseed_stage.ptr;
            let mut p_count = records.len() as u32;
            let mut p_x_lo = self.d_x_lo.ptr;
            let mut p_x_hi = self.d_x_hi.ptr;
            let mut p_y_lo = self.d_y_lo.ptr;
            let mut p_y_hi = self.d_y_hi.ptr;
            let mut p_d_lo = self.d_d_lo.ptr;
            let mut p_d_hi = self.d_d_hi.ptr;
            let mut p_meta = self.d_meta.ptr;
            let mut p_checks = self.d_checks.ptr;
            let mut p_anchor_lo = self.d_anchor_lo.ptr;
            let mut p_anchor_hi = self.d_anchor_hi.ptr;
            let mut p_audit_lo = self.d_audit_lo.ptr;
            let mut p_audit_hi = self.d_audit_hi.ptr;

            let mut args: [*mut c_void; 14] = [
                (&mut p_records as *mut u64).cast(),
                (&mut p_count as *mut u32).cast(),
                (&mut p_x_lo as *mut u64).cast(),
                (&mut p_x_hi as *mut u64).cast(),
                (&mut p_y_lo as *mut u64).cast(),
                (&mut p_y_hi as *mut u64).cast(),
                (&mut p_d_lo as *mut u64).cast(),
                (&mut p_d_hi as *mut u64).cast(),
                (&mut p_meta as *mut u64).cast(),
                (&mut p_checks as *mut u64).cast(),
                (&mut p_anchor_lo as *mut u64).cast(),
                (&mut p_anchor_hi as *mut u64).cast(),
                (&mut p_audit_lo as *mut u64).cast(),
                (&mut p_audit_hi as *mut u64).cast(),
            ];
            let grid = (p_count + TW_V3_CUDA_BLOCK_SIZE - 1) / TW_V3_CUDA_BLOCK_SIZE;
            check_cu(
                unsafe {
                    (self.engine.api.cu_launch_kernel)(
                        self.engine.scatter_kernel,
                        grid,
                        1,
                        1,
                        TW_V3_CUDA_BLOCK_SIZE,
                        1,
                        1,
                        0,
                        ptr::null_mut(),
                        args.as_mut_ptr(),
                        ptr::null_mut(),
                    )
                },
                "cuLaunchKernel(tw_v3_scatter_reseed)",
            )?;
        }
        check_cu(
            unsafe { (self.engine.api.cu_ctx_synchronize)() },
            "cuCtxSynchronize(scatter_reseed)",
        )?;
        Ok(written_total)
    }

    /// Downloads `(dist, last_audit)` pairs for atomic `BPKC3` checkpointing.
    pub fn snapshot_distances(&self) -> Result<Vec<(SDist, SDist)>, String> {
        self.engine.bind_ctx()?;
        let mut d_lo = vec![[0u64; 2]; self.num_kangaroos];
        let mut d_hi = vec![0u32; self.num_kangaroos];
        let mut meta = vec![0u32; self.num_kangaroos];
        let mut audit_lo = vec![[0u64; 2]; self.num_kangaroos];
        let mut audit_hi = vec![0u64; self.num_kangaroos];
        self.d_d_lo.download_slice(&mut d_lo)?;
        self.d_d_hi.download_slice(&mut d_hi)?;
        self.d_meta.download_slice(&mut meta)?;
        self.d_audit_lo.download_slice(&mut audit_lo)?;
        self.d_audit_hi.download_slice(&mut audit_hi)?;

        let mut out = Vec::with_capacity(self.num_kangaroos);
        for i in 0..self.num_kangaroos {
            let (_, _, d_neg, _, _) = TwV3Kangaroo::unpack_meta_hot(meta[i]);
            let mag = [d_lo[i][0], d_lo[i][1], d_hi[i] as u64];
            let zero = (mag[0] | mag[1] | mag[2]) == 0;
            let dist = SDist {
                neg: d_neg && !zero,
                mag,
            };
            let last_audit = SDist::from_lo_and_signed_hi(audit_lo[i], audit_hi[i]);
            out.push((dist, last_audit));
        }
        Ok(out)
    }

    #[cfg(test)]
    fn download_full_state(&self) -> Result<Vec<TwV3Kangaroo>, String> {
        self.engine.bind_ctx()?;
        let n = self.num_kangaroos;
        let mut x_lo = vec![[0u64; 2]; n];
        let mut x_hi = vec![[0u64; 2]; n];
        let mut y_lo = vec![[0u64; 2]; n];
        let mut y_hi = vec![[0u64; 2]; n];
        let mut d_lo = vec![[0u64; 2]; n];
        let mut d_hi = vec![0u32; n];
        let mut meta = vec![0u32; n];
        let mut checks = vec![0u32; n];
        let mut anchor_lo = vec![[0u64; 2]; n];
        let mut anchor_hi = vec![0u64; n];
        let mut audit_lo = vec![[0u64; 2]; n];
        let mut audit_hi = vec![0u64; n];
        self.d_x_lo.download_slice(&mut x_lo)?;
        self.d_x_hi.download_slice(&mut x_hi)?;
        self.d_y_lo.download_slice(&mut y_lo)?;
        self.d_y_hi.download_slice(&mut y_hi)?;
        self.d_d_lo.download_slice(&mut d_lo)?;
        self.d_d_hi.download_slice(&mut d_hi)?;
        self.d_meta.download_slice(&mut meta)?;
        self.d_checks.download_slice(&mut checks)?;
        self.d_anchor_lo.download_slice(&mut anchor_lo)?;
        self.d_anchor_hi.download_slice(&mut anchor_hi)?;
        self.d_audit_lo.download_slice(&mut audit_lo)?;
        self.d_audit_hi.download_slice(&mut audit_hi)?;

        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let (ahead, frozen, d_neg, neg_e, quiet) = TwV3Kangaroo::unpack_meta_hot(meta[i]);
            let mag = [d_lo[i][0], d_lo[i][1], d_hi[i] as u64];
            let zero = (mag[0] | mag[1] | mag[2]) == 0;
            out.push(TwV3Kangaroo {
                pos: AffinePoint {
                    x: FieldElement::from_limbs([x_lo[i][0], x_lo[i][1], x_hi[i][0], x_hi[i][1]]),
                    y: FieldElement::from_limbs([y_lo[i][0], y_lo[i][1], y_hi[i][0], y_hi[i][1]]),
                    infinity: false,
                },
                neg_e,
                dist: SDist {
                    neg: d_neg && !zero,
                    mag,
                },
                last_audit: SDist::from_lo_and_signed_hi(audit_lo[i], audit_hi[i]),
                quiet,
                anchor: SDist::from_lo_and_signed_hi(anchor_lo[i], anchor_hi[i]),
                checks: checks[i],
                ahead,
                frozen,
            });
        }
        Ok(out)
    }
}

/// CPU self-check filter: verifies EVERY candidate DP via `verify_dp` + `verify_audit` in parallel.
pub fn self_check_dps(
    dps: Vec<TwV3FoundDp>,
    base: &AffinePoint,
    params: &TwV3Params,
    table: &TwV3JumpTable,
) -> (Vec<TwV3FoundDp>, Vec<usize>) {
    if dps.is_empty() {
        return (dps, Vec::new());
    }
    let audit_cap = 1u64 << (params.audit_bits + 8).min(40);
    let checked: Vec<(TwV3FoundDp, bool)> = dps
        .into_par_iter()
        .map(|dp| {
            let ok = verify_dp(base, &dp.d, &dp.x, params)
                && verify_audit(base, &dp.p, &dp.d, &dp.x, params, table, audit_cap);
            (dp, ok)
        })
        .collect();
    let mut good = Vec::new();
    let mut bad = Vec::new();
    for (dp, ok) in checked {
        if ok {
            good.push(dp);
        } else {
            bad.push(dp.k);
        }
    }
    (good, bad)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tw_v3_sdist_arithmetic_and_point_at() {
        let base = scalar_mul_gen_u256([0xABC1_2345, 0x9988_7766, 0, 0]);
        let d_pos = SDist::parse("1a2b3c4d5e6f708192a3b4c5d6e7f8").unwrap();
        let d_neg = SDist::parse("-1a2b3c4d5e6f708192a3b4c5d6e7f8").unwrap();
        assert_eq!(d_pos.to_hex(), "1a2b3c4d5e6f708192a3b4c5d6e7f8");
        assert_eq!(d_neg.to_hex(), "-1a2b3c4d5e6f708192a3b4c5d6e7f8");

        // All signed addition sign cases
        let a = SDist::positive([5, 0, 0]);
        assert_eq!(a.add_signed(false, [3, 0]), SDist::positive([8, 0, 0]));
        assert_eq!(a.add_signed(true, [3, 0]), SDist::positive([2, 0, 0]));
        assert_eq!(a.add_signed(true, [5, 0]), SDist::ZERO);
        assert_eq!(
            a.add_signed(true, [8, 0]),
            SDist { neg: true, mag: [3, 0, 0] }
        );
        let b = SDist { neg: true, mag: [5, 0, 0] };
        assert_eq!(
            b.add_signed(true, [3, 0]),
            SDist { neg: true, mag: [8, 0, 0] }
        );
        assert_eq!(
            b.add_signed(false, [3, 0]),
            SDist { neg: true, mag: [2, 0, 0] }
        );
        assert_eq!(b.add_signed(false, [5, 0]), SDist::ZERO);
        assert_eq!(b.add_signed(false, [8, 0]), SDist::positive([3, 0, 0]));

        // (B + d*G) + (-d)*G == B
        let p_plus = point_at(&base, &d_pos).unwrap();
        let p_back = point_at(&p_plus, &d_neg).unwrap();
        assert_eq!(p_back, base);

        // Reject >160-bit BPKC3 distance limb (prevents GPU d_hi truncation)
        let mut raw_bad = Vec::new();
        SDist::positive([1, 0, (u32::MAX as u64) + 1]).encode_bpkc3(&mut raw_bad);
        assert!(SDist::decode_bpkc3(&raw_bad).is_none());

        // Bare-filename checkpoint round-trip must succeed without create_dir_all("") error
        let bare = Path::new("tw_v3_test_bare_ck.bin");
        let ck = TwV3Checkpoint {
            job_id: "test-job".to_string(),
            epoch: 7,
            base_index: 1,
            base_point: "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798".to_string(),
            kangaroos: vec![(d_pos, SDist::ZERO)],
        };
        save_checkpoint(bare, &ck).expect("save_checkpoint failed on bare filename");
        let loaded = load_checkpoint(bare).expect("load_checkpoint failed on bare filename");
        let _ = fs::remove_file(bare);
        assert_eq!(loaded.epoch, 7);
        assert_eq!(loaded.kangaroos, vec![(d_pos, SDist::ZERO)]);
    }

    #[test]
    fn test_tw_v3_gpu_matches_cpu_bit_exact() {
        // Small jump table (m=16) + tight parameters force frequent 2-cycle look-aheads (`undoes`),
        // negative distances, Brent checkpoints, audits, DPs, and retirements inside 400 steps!
        let m = 16usize;
        let mut s = 0x1337_CAFE_DEAD_BEEFu64;
        let mut jump_dists = Vec::with_capacity(m);
        for _ in 0..m {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            jump_dists.push([(s % 5000) + 1, 0]);
        }
        let params = TwV3Params {
            dp_bits: 8,
            audit_bits: 5,
            start_bits: 20,
            max_distance_bits: 24,
            jump_distances: jump_dists.clone(),
        };
        let table = TwV3JumpTable::build(&jump_dists).expect("jump table");
        let base = scalar_mul_gen_u256([0x4242_4242, 0x1111_2222, 0x3333_4444, 0]);

        let blocks = 1u32;
        let batch = 2u32;
        let n = (blocks * TW_V3_CUDA_BLOCK_SIZE * batch) as usize; // 256 kangaroos
        let initial = seed_fresh_kangaroos(&base, n, params.start_bits);

        let mut cpu_herd = initial.clone();
        let (cpu_dps, mut cpu_exh, cpu_adds) = walk_cpu(&mut cpu_herd, &table, &params, 400);

        let engine = TwV3CudaEngine::for_device(0).expect("CUDA tw-v3 init");
        let mut session = engine
            .create_session(blocks, batch, &params, &table, &initial)
            .expect("tw-v3 session");
        let (mut gpu_dps, mut gpu_exh, gpu_adds) =
            session.step_dispatch(400).expect("tw-v3 GPU step");
        let gpu_herd = session.download_full_state().expect("download state");

        assert_eq!(gpu_adds, cpu_adds, "Exact addition count diverged");

        // Sort DPs and exhausted indices because GPU threads emit atomically in parallel order.
        let mut cpu_dps_sorted = cpu_dps;
        cpu_dps_sorted.sort_by_key(|d| (d.k, d.x.limbs, d.d.mag, d.d.neg));
        gpu_dps.sort_by_key(|d| (d.k, d.x.limbs, d.d.mag, d.d.neg));
        assert!(
            !gpu_dps.is_empty(),
            "Test must exercise real DP emission (got 0 DPs)"
        );
        assert_eq!(gpu_dps, cpu_dps_sorted, "GPU DPs diverged from CPU reference");

        cpu_exh.sort_unstable();
        gpu_exh.sort_unstable();
        assert_eq!(gpu_exh, cpu_exh, "GPU exhausted kangaroos diverged from CPU");

        for (i, (g, c)) in gpu_herd.iter().zip(cpu_herd.iter()).enumerate() {
            assert_eq!(g, c, "Kangaroo #{i} final state diverged between GPU and CPU");
        }

        // Verify EVERY emitted GPU DP passes exact server verify_dp + verify_audit!
        let (good, bad) = self_check_dps(gpu_dps.clone(), &base, &params, &table);
        assert!(bad.is_empty(), "Some GPU DPs failed CPU verify_dp/verify_audit: {bad:?}");
        assert_eq!(good.len(), gpu_dps.len());
        eprintln!(
            "tw-v3 GPU==CPU bit-exact verified: {} kangaroos x 400 steps | adds={} | DPs={}/{} verified | exhausted={}",
            n,
            gpu_adds,
            good.len(),
            gpu_dps.len(),
            gpu_exh.len()
        );
    }
}
