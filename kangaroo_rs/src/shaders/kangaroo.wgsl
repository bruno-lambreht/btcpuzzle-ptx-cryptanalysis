// secp256k1 256-bit finite field + Montgomery batch affine Pollard's Kangaroo compute shader.
// Register-only struct representation (Fe256) ensures zero array-spilling and clean HLSL/DX12 & SPIR-V compilation.
// Prime p = 2^256 - 2^32 - 977 = 0xFFFFFFFF...FFFFFFFEFFFFFC2F (8 little-endian u32 limbs).

const P0: u32 = 0xFFFFFC2Fu;
const P1: u32 = 0xFFFFFFFEu;
const P2: u32 = 0xFFFFFFFFu;
const P3: u32 = 0xFFFFFFFFu;
const P4: u32 = 0xFFFFFFFFu;
const P5: u32 = 0xFFFFFFFFu;
const P6: u32 = 0xFFFFFFFFu;
const P7: u32 = 0xFFFFFFFFu;

const REDUCE_K0: u32 = 977u;
const JUMP_MASK: u32 = 31u;
const MAX_BATCH: u32 = 16u;

struct Fe256 {
    l0: u32,
    l1: u32,
    l2: u32,
    l3: u32,
    l4: u32,
    l5: u32,
    l6: u32,
    l7: u32,
}

struct Dist128 {
    d0: u32,
    d1: u32,
    d2: u32,
    d3: u32,
}

struct MulRowOut {
    out: Fe256,
    carry: u32,
}

struct GpuParams {
    num_threads: u32,
    batch_per_thread: u32,
    steps_per_dispatch: u32,
    dp_mask: u32,
    max_dps: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct GpuKangaroo {
    x: Fe256,
    y: Fe256,
    dist: Dist128,
    herd: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

struct GpuJump {
    x: Fe256,
    y: Fe256,
    dist_lo: u32,
    dist_hi: u32,
    pad0: u32,
    pad1: u32,
}

struct GpuDpRecord {
    x: Fe256,
    dist: Dist128,
    herd: u32,
    y_is_odd: u32,
    pad0: u32,
    pad1: u32,
}

struct DpCounter {
    count: atomic<u32>,
}

@group(0) @binding(0) var<uniform> params: GpuParams;
@group(0) @binding(1) var<storage, read> jumps: array<GpuJump, 32>;
@group(0) @binding(2) var<storage, read_write> kangaroos: array<GpuKangaroo>;
@group(0) @binding(3) var<storage, read_write> dp_out: array<GpuDpRecord>;
@group(0) @binding(4) var<storage, read_write> dp_counter: DpCounter;

fn fe_zero() -> Fe256 {
    return Fe256(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
}

fn fe_one() -> Fe256 {
    return Fe256(1u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
}

fn fe_is_zero(a: Fe256) -> bool {
    return (a.l0 | a.l1 | a.l2 | a.l3 | a.l4 | a.l5 | a.l6 | a.l7) == 0u;
}

fn mul32_to_64(a: u32, b: u32) -> vec2<u32> {
    let a0 = a & 0xFFFFu;
    let a1 = a >> 16u;
    let b0 = b & 0xFFFFu;
    let b1 = b >> 16u;

    let p00 = a0 * b0;
    let p01 = a0 * b1;
    let p10 = a1 * b0;
    let p11 = a1 * b1;

    let mid = (p00 >> 16u) + (p01 & 0xFFFFu) + (p10 & 0xFFFFu);
    let lo = (p00 & 0xFFFFu) | ((mid & 0xFFFFu) << 16u);
    let hi = p11 + (p01 >> 16u) + (p10 >> 16u) + (mid >> 16u);
    return vec2<u32>(lo, hi);
}

fn mul_add_carry(acc: u32, a: u32, b: u32, carry: u32) -> vec2<u32> {
    let prod = mul32_to_64(a, b);
    let s1 = acc + prod.x;
    let c1 = select(0u, 1u, s1 < acc);
    let s2 = s1 + carry;
    let c2 = select(0u, 1u, s2 < s1);
    return vec2<u32>(s2, prod.y + c1 + c2);
}

fn add_carry(a: u32, b: u32, carry: u32) -> vec2<u32> {
    let s1 = a + b;
    let c1 = select(0u, 1u, s1 < a);
    let s2 = s1 + carry;
    let c2 = select(0u, 1u, s2 < s1);
    return vec2<u32>(s2, c1 + c2);
}

fn sub_borrow(a: u32, b: u32, borrow: u32) -> vec2<u32> {
    let d1 = a - b;
    let b1 = select(0u, 1u, a < b);
    let d2 = d1 - borrow;
    let b2 = select(0u, 1u, d1 < borrow);
    return vec2<u32>(d2, b1 + b2);
}

fn fe_gte_p(a: Fe256) -> bool {
    if (a.l7 != P7) { return a.l7 > P7; }
    if (a.l6 != P6) { return a.l6 > P6; }
    if (a.l5 != P5) { return a.l5 > P5; }
    if (a.l4 != P4) { return a.l4 > P4; }
    if (a.l3 != P3) { return a.l3 > P3; }
    if (a.l2 != P2) { return a.l2 > P2; }
    if (a.l1 != P1) { return a.l1 > P1; }
    return a.l0 >= P0;
}

fn fe_sub_p_raw(a: Fe256) -> Fe256 {
    let r0 = sub_borrow(a.l0, P0, 0u);
    let r1 = sub_borrow(a.l1, P1, r0.y);
    let r2 = sub_borrow(a.l2, P2, r1.y);
    let r3 = sub_borrow(a.l3, P3, r2.y);
    let r4 = sub_borrow(a.l4, P4, r3.y);
    let r5 = sub_borrow(a.l5, P5, r4.y);
    let r6 = sub_borrow(a.l6, P6, r5.y);
    let r7 = sub_borrow(a.l7, P7, r6.y);
    return Fe256(r0.x, r1.x, r2.x, r3.x, r4.x, r5.x, r6.x, r7.x);
}

fn fe_add_p_raw(a: Fe256) -> Fe256 {
    let r0 = add_carry(a.l0, P0, 0u);
    let r1 = add_carry(a.l1, P1, r0.y);
    let r2 = add_carry(a.l2, P2, r1.y);
    let r3 = add_carry(a.l3, P3, r2.y);
    let r4 = add_carry(a.l4, P4, r3.y);
    let r5 = add_carry(a.l5, P5, r4.y);
    let r6 = add_carry(a.l6, P6, r5.y);
    let r7 = add_carry(a.l7, P7, r6.y);
    return Fe256(r0.x, r1.x, r2.x, r3.x, r4.x, r5.x, r6.x, r7.x);
}

fn fe_sub(a: Fe256, b: Fe256) -> Fe256 {
    let r0 = sub_borrow(a.l0, b.l0, 0u);
    let r1 = sub_borrow(a.l1, b.l1, r0.y);
    let r2 = sub_borrow(a.l2, b.l2, r1.y);
    let r3 = sub_borrow(a.l3, b.l3, r2.y);
    let r4 = sub_borrow(a.l4, b.l4, r3.y);
    let r5 = sub_borrow(a.l5, b.l5, r4.y);
    let r6 = sub_borrow(a.l6, b.l6, r5.y);
    let r7 = sub_borrow(a.l7, b.l7, r6.y);
    let res = Fe256(r0.x, r1.x, r2.x, r3.x, r4.x, r5.x, r6.x, r7.x);
    if (r7.y != 0u) {
        return fe_add_p_raw(res);
    }
    return res;
}

fn mul_row(ai: u32, b: Fe256, acc: Fe256) -> MulRowOut {
    let m0 = mul_add_carry(acc.l0, ai, b.l0, 0u);
    let m1 = mul_add_carry(acc.l1, ai, b.l1, m0.y);
    let m2 = mul_add_carry(acc.l2, ai, b.l2, m1.y);
    let m3 = mul_add_carry(acc.l3, ai, b.l3, m2.y);
    let m4 = mul_add_carry(acc.l4, ai, b.l4, m3.y);
    let m5 = mul_add_carry(acc.l5, ai, b.l5, m4.y);
    let m6 = mul_add_carry(acc.l6, ai, b.l6, m5.y);
    let m7 = mul_add_carry(acc.l7, ai, b.l7, m6.y);
    return MulRowOut(
        Fe256(m0.x, m1.x, m2.x, m3.x, m4.x, m5.x, m6.x, m7.x),
        m7.y
    );
}

fn shift_row_acc(row: MulRowOut) -> Fe256 {
    return Fe256(
        row.out.l1, row.out.l2, row.out.l3, row.out.l4,
        row.out.l5, row.out.l6, row.out.l7, row.carry
    );
}

fn fe_reduce512(lo: Fe256, hi: Fe256) -> Fe256 {
    // Fold hi * 2^256 ≡ hi * 977 + (hi << 32) (mod p)
    let m977 = mul_row(REDUCE_K0, hi, lo);
    var r = m977.out;
    var r8 = m977.carry;

    let s1 = add_carry(r.l1, hi.l0, 0u);
    let s2 = add_carry(r.l2, hi.l1, s1.y);
    let s3 = add_carry(r.l3, hi.l2, s2.y);
    let s4 = add_carry(r.l4, hi.l3, s3.y);
    let s5 = add_carry(r.l5, hi.l4, s4.y);
    let s6 = add_carry(r.l6, hi.l5, s5.y);
    let s7 = add_carry(r.l7, hi.l6, s6.y);
    let s8 = add_carry(r8, hi.l7, s7.y);

    r = Fe256(r.l0, s1.x, s2.x, s3.x, s4.x, s5.x, s6.x, s7.x);
    r8 = s8.x;
    let r9 = s8.y;

    // Fold (r8, r9) * 2^256 ≡ r8 * (2^32 + 977) + r9 * (2^64 + 977 * 2^32) (mod p)
    let p_top = mul32_to_64(r8, REDUCE_K0);
    let f0 = add_carry(r.l0, p_top.x, 0u);
    let f1a = add_carry(r.l1, p_top.y + r9 * REDUCE_K0, f0.y);
    let f1b = add_carry(f1a.x, r8, 0u);
    let f2 = add_carry(r.l2, r9, f1a.y + f1b.y);
    let f3 = add_carry(r.l3, 0u, f2.y);
    let f4 = add_carry(r.l4, 0u, f3.y);
    let f5 = add_carry(r.l5, 0u, f4.y);
    let f6 = add_carry(r.l6, 0u, f5.y);
    let f7 = add_carry(r.l7, 0u, f6.y);

    var out = Fe256(f0.x, f1b.x, f2.x, f3.x, f4.x, f5.x, f6.x, f7.x);
    if (f7.y != 0u) {
        let c0 = add_carry(out.l0, REDUCE_K0, 0u);
        let c1 = add_carry(out.l1, 1u, c0.y);
        let c2 = add_carry(out.l2, 0u, c1.y);
        let c3 = add_carry(out.l3, 0u, c2.y);
        let c4 = add_carry(out.l4, 0u, c3.y);
        let c5 = add_carry(out.l5, 0u, c4.y);
        let c6 = add_carry(out.l6, 0u, c5.y);
        let c7 = add_carry(out.l7, 0u, c6.y);
        out = Fe256(c0.x, c1.x, c2.x, c3.x, c4.x, c5.x, c6.x, c7.x);
    }

    if (fe_gte_p(out)) {
        out = fe_sub_p_raw(out);
    }
    return out;
}

fn fe_mul(a: Fe256, b: Fe256) -> Fe256 {
    let r0 = mul_row(a.l0, b, fe_zero());
    let r1 = mul_row(a.l1, b, shift_row_acc(r0));
    let r2 = mul_row(a.l2, b, shift_row_acc(r1));
    let r3 = mul_row(a.l3, b, shift_row_acc(r2));
    let r4 = mul_row(a.l4, b, shift_row_acc(r3));
    let r5 = mul_row(a.l5, b, shift_row_acc(r4));
    let r6 = mul_row(a.l6, b, shift_row_acc(r5));
    let r7 = mul_row(a.l7, b, shift_row_acc(r6));

    let lo = Fe256(r0.out.l0, r1.out.l0, r2.out.l0, r3.out.l0, r4.out.l0, r5.out.l0, r6.out.l0, r7.out.l0);
    let hi = shift_row_acc(r7);
    return fe_reduce512(lo, hi);
}

fn fe_sqr(a: Fe256) -> Fe256 {
    return fe_mul(a, a);
}

// 8-bit windowed Fermat inverse a^(p-2) mod p:
// Top 27 bytes of p - 2 are all 0xFF, followed by tail 0xFE_FFFFFC2D (40 bits).
// Cuts fe_mul count from ~505 to ~295 while keeping HLSL/FXC call sites compact.
fn fe_inv(a: Fe256) -> Fe256 {
    let a2 = fe_mul(a, a);
    let a3 = fe_mul(a2, a);

    // a^15 = (a^3)^4 * a^3
    var t = a3;
    for (var i: u32 = 0u; i < 2u; i = i + 1u) {
        t = fe_mul(t, t);
    }
    let a15 = fe_mul(t, a3);

    // a^255 = (a^15)^16 * a^15
    t = a15;
    for (var i: u32 = 0u; i < 4u; i = i + 1u) {
        t = fe_mul(t, t);
    }
    let a255 = fe_mul(t, a15);

    // Process remaining 26 bytes of 0xFF (total 27 bytes of 0xFF)
    var res = a255;
    for (var byte_idx: u32 = 0u; byte_idx < 26u; byte_idx = byte_idx + 1u) {
        for (var s: u32 = 0u; s < 8u; s = s + 1u) {
            res = fe_mul(res, res);
        }
        res = fe_mul(res, a255);
    }

    // Remaining 40 bits: high 8 bits = 0xFE, low 32 bits = 0xFFFFFC2D
    for (var bit: u32 = 0u; bit < 40u; bit = bit + 1u) {
        res = fe_mul(res, res);
        let shift = 39u - bit;
        var bit_is_one: bool = false;
        if (shift >= 32u) {
            bit_is_one = ((0xFEu >> (shift - 32u)) & 1u) != 0u;
        } else {
            bit_is_one = ((0xFFFFFC2Du >> shift) & 1u) != 0u;
        }
        if (bit_is_one) {
            res = fe_mul(res, a);
        }
    }
    return res;
}

fn add_dist_u64_to_i128(d: Dist128, add_lo: u32, add_hi: u32) -> Dist128 {
    let s0 = add_carry(d.d0, add_lo, 0u);
    let s1 = add_carry(d.d1, add_hi, s0.y);
    let s2 = add_carry(d.d2, 0u, s1.y);
    let s3 = d.d3 + s2.y;
    return Dist128(s0.x, s1.x, s2.x, s3);
}

@compute @workgroup_size(64)
fn kangaroo_step(@builtin(global_invocation_id) gid: vec3<u32>) {
    let tid = gid.x;
    if (tid >= params.num_threads) {
        return;
    }

    let batch = min(params.batch_per_thread, MAX_BATCH);
    var jump_idx: array<u32, 16>;
    var dx_arr: array<Fe256, 16>;
    var prefix_arr: array<Fe256, 16>;

    for (var step: u32 = 0u; step < params.steps_per_dispatch; step = step + 1u) {
        var running = fe_one();
        for (var b: u32 = 0u; b < batch; b = b + 1u) {
            let k_idx = b * params.num_threads + tid;
            let px = kangaroos[k_idx].x;
            let j = px.l0 & JUMP_MASK;
            jump_idx[b] = j;
            let dx = fe_sub(jumps[j].x, px);
            dx_arr[b] = dx;
            prefix_arr[b] = running;
            if (!fe_is_zero(dx)) {
                running = fe_mul(running, dx);
            }
        }

        // Single Fermat inversion amortized across the entire batch via Montgomery's trick
        var inv_running = fe_inv(running);

        for (var rev: u32 = 0u; rev < batch; rev = rev + 1u) {
            let b = batch - 1u - rev;
            let dx = dx_arr[b];
            if (fe_is_zero(dx)) {
                continue;
            }
            let inv_dx = fe_mul(inv_running, prefix_arr[b]);
            inv_running = fe_mul(inv_running, dx);

            let k_idx = b * params.num_threads + tid;
            let j = jump_idx[b];
            let px = kangaroos[k_idx].x;
            let py = kangaroos[k_idx].y;
            let jx = jumps[j].x;
            let jy = jumps[j].y;

            let dy = fe_sub(jy, py);
            let lam = fe_mul(dy, inv_dx);
            let rx = fe_sub(fe_sub(fe_sqr(lam), px), jx);
            let ry = fe_sub(fe_mul(lam, fe_sub(px, rx)), py);

            let new_dist = add_dist_u64_to_i128(
                kangaroos[k_idx].dist,
                jumps[j].dist_lo,
                jumps[j].dist_hi
            );

            kangaroos[k_idx].x = rx;
            kangaroos[k_idx].y = ry;
            kangaroos[k_idx].dist = new_dist;

            if ((rx.l0 & params.dp_mask) == 0u) {
                let slot = atomicAdd(&dp_counter.count, 1u);
                if (slot < params.max_dps) {
                    dp_out[slot] = GpuDpRecord(
                        rx,
                        new_dist,
                        kangaroos[k_idx].herd,
                        ry.l0 & 1u,
                        0u,
                        0u
                    );
                }
            }
        }
    }
}
