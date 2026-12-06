//! Deterministic Ada Lovelace (`sm_89`) inline PTX generator for Puzzle #71 P2PKH search:
//! secp256k1 `C ± i*G` dual-key Montgomery batch addition (SafeGCD 12x62) +
//! specialized single-block 33-byte SHA-256 (`shf.r.wrap`, `lop3`) +
//! specialized single-block 32-byte RIPEMD-160 (`prmt`, `lop3`, compile-time zero-word pruning,
//! early `h0` reject skipping final 3 rounds on non-matching keys).

use std::fmt::Write;

use crate::ptx_gen::{
    K_HEX, P0_HEX, P1_HEX, emit_fe_inv_inline, emit_fe_mul, emit_fe_sqr, emit_fe_sub,
};

pub const P71_CUDA_BLOCK_SIZE: u32 = 128;
pub const P71_MAX_HALF_WINDOW: usize = 128;
pub const P71_MAX_TARGETS: usize = 16;
pub const P71_MAX_FOUND_RECORDS: usize = 32;
/// Shared memory holds `(M + 1)` affine points `[STRIDE_G, 1*G, 2*G, ..., M*G]`, 64 bytes each.
const P71_SHARED_TABLE_BYTES: usize = (P71_MAX_HALF_WINDOW + 1) * 64;
/// Shared memory holds up to `P71_MAX_TARGETS` target HASH160s (5 x u32 = 20 bytes each).
const P71_SHARED_TARGETS_BYTES: usize = P71_MAX_TARGETS * 20;

const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const RMD160_IV: [u32; 5] = [
    0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0,
];

const RMD160_RL: [usize; 80] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8,
    3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12,
    1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2,
    4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13,
];

const RMD160_RR: [usize; 80] = [
    5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12,
    6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2,
    15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13,
    8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14,
    12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11,
];

const RMD160_SL: [u32; 80] = [
    11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8,
    7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12,
    11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5,
    11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12,
    9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6,
];

const RMD160_SR: [u32; 80] = [
    8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6,
    9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11,
    9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5,
    15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8,
    8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11,
];

const RMD160_KL: [u32; 5] = [0x00000000, 0x5a827999, 0x6ed9eba1, 0x8f1bbcdc, 0xa953fd4e];
const RMD160_KR: [u32; 5] = [0x50a28be6, 0x5c4dd124, 0x6d703ef3, 0x7a6d76e9, 0x00000000];

/// LOP3 truth-table bytes for RIPEMD-160 boolean functions (PTX convention: a=0xF0, b=0xCC, c=0xAA).
const RMD160_LOP3_LUT: [u8; 5] = [
    0x96, // f0: x ^ y ^ z
    0xCA, // f1: (x & y) | (~x & z)
    0x59, // f2: (x | ~y) ^ z
    0xE4, // f3: (x & z) | (y & ~z)
    0x2D, // f4: x ^ (y | ~z)
];

#[derive(Clone, Copy, PartialEq, Eq)]
enum WordVal {
    Zero,
    Const(u32),
    Reg,
}

#[inline]
fn sha_sigma0_const(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}

#[inline]
fn sha_sigma1_const(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}

/// Emits specialized single-block SHA-256 over a 33-byte compressed pubkey `(prefix || x_be)`
/// and byte-swaps the 8 output words into little-endian `%rx0..%rx7` ready for RIPEMD-160.
fn emit_sha256_compressed_to_rmd_words(
    out: &mut String,
    id: &str,
    x: [&str; 4],
    y0: &str,
    rmd_x: [&str; 8],
) {
    let w: [String; 16] = std::array::from_fn(|i| format!("%sw{i}_{id}"));
    let mut state: [String; 8] = std::array::from_fn(|i| format!("%ss{i}_{id}"));
    let mut w_state = [WordVal::Reg; 16];
    for slot in w_state.iter_mut().take(15).skip(9) {
        *slot = WordVal::Zero;
    }
    w_state[15] = WordVal::Const(264);

    let _ = writeln!(
        out,
        "    {{
      .reg .u32 %x0l_{id}, %x0h_{id}, %x1l_{id}, %x1h_{id}, %x2l_{id}, %x2h_{id}, %x3l_{id}, %x3h_{id};
      .reg .u32 %y0l_{id}, %y0h_{id}, %pref_{id}, %t1_{id}, %t2_{id}, %r1_{id}, %r2_{id}, %r3_{id};",
        id = id
    );
    for i in 0..16 {
        let _ = writeln!(out, "      .reg .u32 {};", w[i]);
    }
    for i in 0..8 {
        let _ = writeln!(out, "      .reg .u32 {};", state[i]);
    }

    // Unpack 4 x u64 limbs into 8 x u32 halves and shift right by 8 bits using Ada funnel shift.
    let _ = writeln!(
        out,
        "      mov.b64 {{%x0l_{id}, %x0h_{id}}}, {x0};
      mov.b64 {{%x1l_{id}, %x1h_{id}}}, {x1};
      mov.b64 {{%x2l_{id}, %x2h_{id}}}, {x2};
      mov.b64 {{%x3l_{id}, %x3h_{id}}}, {x3};
      mov.b64 {{%y0l_{id}, %y0h_{id}}}, {y0};
      and.b32 %pref_{id}, %y0l_{id}, 1;
      add.u32 %pref_{id}, %pref_{id}, 2;
      shf.r.wrap.b32 {w0}, %x3h_{id}, %pref_{id}, 8;
      shf.r.wrap.b32 {w1}, %x3l_{id}, %x3h_{id}, 8;
      shf.r.wrap.b32 {w2}, %x2h_{id}, %x3l_{id}, 8;
      shf.r.wrap.b32 {w3}, %x2l_{id}, %x2h_{id}, 8;
      shf.r.wrap.b32 {w4}, %x1h_{id}, %x2l_{id}, 8;
      shf.r.wrap.b32 {w5}, %x1l_{id}, %x1h_{id}, 8;
      shf.r.wrap.b32 {w6}, %x0h_{id}, %x1l_{id}, 8;
      shf.r.wrap.b32 {w7}, %x0l_{id}, %x0h_{id}, 8;
      shl.b32 {w8}, %x0l_{id}, 24;
      or.b32  {w8}, {w8}, 0x00800000;",
        id = id,
        x0 = x[0],
        x1 = x[1],
        x2 = x[2],
        x3 = x[3],
        y0 = y0,
        w0 = w[0],
        w1 = w[1],
        w2 = w[2],
        w3 = w[3],
        w4 = w[4],
        w5 = w[5],
        w6 = w[6],
        w7 = w[7],
        w8 = w[8],
    );

    for (i, &iv) in SHA256_IV.iter().enumerate() {
        let _ = writeln!(out, "      mov.u32 {}, 0x{iv:08x};", state[i]);
    }

    for t in 0..64 {
        let slot = t & 15;
        if t >= 16 {
            let s15 = (t + 1) & 15;
            let s7 = (t + 9) & 15;
            let s2 = (t + 14) & 15;

            let mut const_sum: u32 = 0;
            let mut has_reg = false;

            match w_state[slot] {
                WordVal::Zero => {}
                WordVal::Const(c) => const_sum = const_sum.wrapping_add(c),
                WordVal::Reg => has_reg = true,
            }

            // sigma0(w[t-15])
            match w_state[s15] {
                WordVal::Zero => {}
                WordVal::Const(c) => const_sum = const_sum.wrapping_add(sha_sigma0_const(c)),
                WordVal::Reg => {
                    let _ = writeln!(
                        out,
                        "      shf.r.wrap.b32 %r1_{id}, {ws}, {ws}, 7;
      shf.r.wrap.b32 %r2_{id}, {ws}, {ws}, 18;
      shr.b32        %r3_{id}, {ws}, 3;
      lop3.b32       %r1_{id}, %r1_{id}, %r2_{id}, %r3_{id}, 0x96;",
                        id = id,
                        ws = w[s15]
                    );
                    if has_reg {
                        let _ = writeln!(out, "      add.u32 {}, {}, %r1_{id};", w[slot], w[slot]);
                    } else {
                        let _ = writeln!(out, "      mov.u32 {}, %r1_{id};", w[slot]);
                        has_reg = true;
                    }
                }
            }

            // w[t-7]
            match w_state[s7] {
                WordVal::Zero => {}
                WordVal::Const(c) => const_sum = const_sum.wrapping_add(c),
                WordVal::Reg => {
                    if has_reg {
                        let _ = writeln!(out, "      add.u32 {}, {}, {};", w[slot], w[slot], w[s7]);
                    } else {
                        let _ = writeln!(out, "      mov.u32 {}, {};", w[slot], w[s7]);
                        has_reg = true;
                    }
                }
            }

            // sigma1(w[t-2])
            match w_state[s2] {
                WordVal::Zero => {}
                WordVal::Const(c) => const_sum = const_sum.wrapping_add(sha_sigma1_const(c)),
                WordVal::Reg => {
                    let _ = writeln!(
                        out,
                        "      shf.r.wrap.b32 %r1_{id}, {ws}, {ws}, 17;
      shf.r.wrap.b32 %r2_{id}, {ws}, {ws}, 19;
      shr.b32        %r3_{id}, {ws}, 10;
      lop3.b32       %r1_{id}, %r1_{id}, %r2_{id}, %r3_{id}, 0x96;",
                        id = id,
                        ws = w[s2]
                    );
                    if has_reg {
                        let _ = writeln!(out, "      add.u32 {}, {}, %r1_{id};", w[slot], w[slot]);
                    } else {
                        let _ = writeln!(out, "      mov.u32 {}, %r1_{id};", w[slot]);
                        has_reg = true;
                    }
                }
            }

            if has_reg {
                if const_sum != 0 {
                    let _ = writeln!(out, "      add.u32 {}, {}, 0x{const_sum:08x};", w[slot], w[slot]);
                }
                w_state[slot] = WordVal::Reg;
            } else if const_sum != 0 {
                w_state[slot] = WordVal::Const(const_sum);
            } else {
                w_state[slot] = WordVal::Zero;
            }
        }

        let [a, b, c, d, e, f, g, h] = [
            state[0].as_str(),
            state[1].as_str(),
            state[2].as_str(),
            state[3].as_str(),
            state[4].as_str(),
            state[5].as_str(),
            state[6].as_str(),
            state[7].as_str(),
        ];

        let k_folded = match w_state[slot] {
            WordVal::Zero => SHA256_K[t],
            WordVal::Const(val) => SHA256_K[t].wrapping_add(val),
            WordVal::Reg => SHA256_K[t],
        };

        // Sigma1(e) + Ch(e, f, g) + h + K[t] (+ W[t])
        let _ = writeln!(
            out,
            "      shf.r.wrap.b32 %r1_{id}, {e}, {e}, 6;
      shf.r.wrap.b32 %r2_{id}, {e}, {e}, 11;
      shf.r.wrap.b32 %r3_{id}, {e}, {e}, 25;
      lop3.b32       %t1_{id}, %r1_{id}, %r2_{id}, %r3_{id}, 0x96;
      lop3.b32       %r1_{id}, {e}, {f}, {g}, 0xCA;
      add.u32        %t1_{id}, %t1_{id}, %r1_{id};
      add.u32        %t1_{id}, %t1_{id}, {h};
      add.u32        %t1_{id}, %t1_{id}, 0x{k_folded:08x};",
            id = id,
            e = e,
            f = f,
            g = g,
            h = h,
            k_folded = k_folded,
        );
        if w_state[slot] == WordVal::Reg {
            let _ = writeln!(out, "      add.u32 %t1_{id}, %t1_{id}, {};", w[slot]);
        }

        // Sigma0(a) + Maj(a, b, c)
        let _ = writeln!(
            out,
            "      shf.r.wrap.b32 %r1_{id}, {a}, {a}, 2;
      shf.r.wrap.b32 %r2_{id}, {a}, {a}, 13;
      shf.r.wrap.b32 %r3_{id}, {a}, {a}, 22;
      lop3.b32       %t2_{id}, %r1_{id}, %r2_{id}, %r3_{id}, 0x96;
      lop3.b32       %r1_{id}, {a}, {b}, {c}, 0xE8;
      add.u32        %t2_{id}, %t2_{id}, %r1_{id};
      add.u32        {d}, {d}, %t1_{id};
      add.u32        {h}, %t1_{id}, %t2_{id};",
            id = id,
            a = a,
            b = b,
            c = c,
            d = d,
            h = h,
        );

        // Compile-time register rotation: (a,b,c,d,e,f,g,h) <- (h_new, a, b, c, d_new, e, f, g)
        state.rotate_right(1);
    }

    // Add SHA-256 IV and byte-swap each word into little-endian RIPEMD-160 X[0..7].
    for i in 0..8 {
        let _ = writeln!(
            out,
            "      add.u32 {s}, {s}, 0x{iv:08x};
      prmt.b32 {rx}, {s}, 0, 0x0123;",
            s = state[i],
            iv = SHA256_IV[i],
            rx = rmd_x[i],
        );
    }
    let _ = writeln!(out, "    }}");
}

/// Emits one RIPEMD-160 lane step in-place over 5 rotating registers `[a, b, c, d, e]`,
/// folding constant padding words (`X[8]=0x80`, `X[14]=0x100`) and skipping zero words (`X[9..13, 15]`).
fn emit_rmd_step(
    out: &mut String,
    tmp: &str,
    lane: &mut [String; 5],
    rmd_x: [&str; 8],
    word_idx: usize,
    lut: u8,
    k_const: u32,
    rot: u32,
) {
    let folded_k = match word_idx {
        8 => k_const.wrapping_add(0x0000_0080),
        14 => k_const.wrapping_add(0x0000_0100),
        _ => k_const,
    };

    let _ = writeln!(
        out,
        "      lop3.b32 {tmp}, {b}, {c}, {d}, 0x{lut:02x};
      add.u32  {a}, {a}, {tmp};",
        tmp = tmp,
        a = lane[0],
        b = lane[1],
        c = lane[2],
        d = lane[3],
        lut = lut,
    );
    if word_idx < 8 {
        let _ = writeln!(out, "      add.u32  {}, {}, {};", lane[0], lane[0], rmd_x[word_idx]);
    }
    if folded_k != 0 {
        let _ = writeln!(out, "      add.u32  {}, {}, 0x{folded_k:08x};", lane[0], lane[0]);
    }
    let _ = writeln!(
        out,
        "      shf.l.wrap.b32 {a}, {a}, {a}, {rot};
      add.u32        {a}, {a}, {e};
      shf.l.wrap.b32 {c}, {c}, {c}, 10;",
        a = lane[0],
        c = lane[2],
        e = lane[4],
        rot = rot,
    );
    // Compile-time rotation: (al, bl, cl, dl, el) <- (el, tl, bl, rotl(cl,10), dl)
    lane.rotate_right(1);
}

/// Emits full RIPEMD-160 over 8 little-endian input words `rmd_x[0..8]` (32-byte SHA-256 digest),
/// writing all 5 little-endian digest words into `out_h[0..5]`.
fn emit_rmd160_full(out: &mut String, id: &str, rmd_x: [&str; 8], out_h: [&str; 5]) {
    let mut left: [String; 5] = std::array::from_fn(|i| format!("%rl{i}_{id}"));
    let mut right: [String; 5] = std::array::from_fn(|i| format!("%rr{i}_{id}"));
    let tmp = format!("%rtmp_{id}");

    let _ = writeln!(out, "    {{ .reg .u32 {tmp};");
    for i in 0..5 {
        let _ = writeln!(out, "      .reg .u32 {}, {};", left[i], right[i]);
    }
    for (i, &iv) in RMD160_IV.iter().enumerate() {
        let _ = writeln!(out, "      mov.u32 {}, 0x{iv:08x}; mov.u32 {}, 0x{iv:08x};", left[i], right[i]);
    }

    for j in 0..80 {
        let grp = j / 16;
        emit_rmd_step(
            out,
            &tmp,
            &mut left,
            rmd_x,
            RMD160_RL[j],
            RMD160_LOP3_LUT[grp],
            RMD160_KL[grp],
            RMD160_SL[j],
        );
        emit_rmd_step(
            out,
            &tmp,
            &mut right,
            rmd_x,
            RMD160_RR[j],
            RMD160_LOP3_LUT[4 - grp],
            RMD160_KR[grp],
            RMD160_SR[j],
        );
    }

    // Final combination:
    // h0 = IV[1] + cl + dr, h1 = IV[2] + dl + er, h2 = IV[3] + el + ar,
    // h3 = IV[4] + al + br, h4 = IV[0] + bl + cr
    let _ = writeln!(
        out,
        "      add.u32 {h0}, {cl}, {dr}; add.u32 {h0}, {h0}, 0x{iv1:08x};
      add.u32 {h1}, {dl}, {er}; add.u32 {h1}, {h1}, 0x{iv2:08x};
      add.u32 {h2}, {el}, {ar}; add.u32 {h2}, {h2}, 0x{iv3:08x};
      add.u32 {h3}, {al}, {br}; add.u32 {h3}, {h3}, 0x{iv4:08x};
      add.u32 {h4}, {bl}, {cr}; add.u32 {h4}, {h4}, 0x{iv0:08x};
    }}",
        h0 = out_h[0],
        h1 = out_h[1],
        h2 = out_h[2],
        h3 = out_h[3],
        h4 = out_h[4],
        al = left[0],
        bl = left[1],
        cl = left[2],
        dl = left[3],
        el = left[4],
        ar = right[0],
        br = right[1],
        cr = right[2],
        dr = right[3],
        er = right[4],
        iv0 = RMD160_IV[0],
        iv1 = RMD160_IV[1],
        iv2 = RMD160_IV[2],
        iv3 = RMD160_IV[3],
        iv4 = RMD160_IV[4],
    );
}

/// Emits fast multi-target RIPEMD-160 with 2-stage 64-bit register bloom filter + early `h0` reject:
/// skips left round 79 and right rounds 78..79 before filtering `h0` against `bloom_a`/`bloom_b` and
/// `sh_targets[0..num_targets]`. Only if a full 160-bit match occurs does it jump to `on_match_label`
/// with the matching index in `%hit_tidx`.
fn emit_rmd160_multi_target_match(
    out: &mut String,
    id: &str,
    rmd_x: [&str; 8],
    sh_targets_base: &str,
    num_targets: &str,
    bloom_a: &str,
    bloom_b: &str,
    hit_tidx: &str,
    on_match_label: &str,
    on_miss_label: &str,
) {
    let mut left: [String; 5] = std::array::from_fn(|i| format!("%fl{i}_{id}"));
    let mut right: [String; 5] = std::array::from_fn(|i| format!("%fr{i}_{id}"));
    let tmp = format!("%ftmp_{id}");

    let _ = writeln!(
        out,
        "    {{ .reg .u32 {tmp}, %fh0_{id}, %fh1_{id}, %fh2_{id}, %fh3_{id}, %fh4_{id};
      .reg .u32 %bsh_{id}, %ti_{id}, %st0_{id}, %st1_{id}, %st2_{id}, %st3_{id}, %st4_{id};
      .reg .u64 %bv_{id}, %toff_{id}, %tptr_{id};
      .reg .pred %pm_{id}, %pm1_{id}, %pm2_{id}, %pm3_{id}, %pm4_{id}, %ptl_{id};"
    );
    for i in 0..5 {
        let _ = writeln!(out, "      .reg .u32 {}, {};", left[i], right[i]);
    }
    for (i, &iv) in RMD160_IV.iter().enumerate() {
        let _ = writeln!(out, "      mov.u32 {}, 0x{iv:08x}; mov.u32 {}, 0x{iv:08x};", left[i], right[i]);
    }

    // Run left rounds 0..78 and right rounds 0..77: after this, left[1] == cl_80 and rotl(right[1], 10) == dr_80!
    for j in 0..78 {
        let grp = j / 16;
        emit_rmd_step(
            out,
            &tmp,
            &mut left,
            rmd_x,
            RMD160_RL[j],
            RMD160_LOP3_LUT[grp],
            RMD160_KL[grp],
            RMD160_SL[j],
        );
        emit_rmd_step(
            out,
            &tmp,
            &mut right,
            rmd_x,
            RMD160_RR[j],
            RMD160_LOP3_LUT[4 - grp],
            RMD160_KR[grp],
            RMD160_SR[j],
        );
    }
    emit_rmd_step(
        out,
        &tmp,
        &mut left,
        rmd_x,
        RMD160_RL[78],
        RMD160_LOP3_LUT[4],
        RMD160_KL[4],
        RMD160_SL[78],
    );

    // Stage 1: Fast h0 + 2-stage 64-bit register bloom filter (5 instructions total!)
    let _ = writeln!(
        out,
        "      shf.l.wrap.b32 {tmp}, {br78}, {br78}, 10;
      add.u32        %fh0_{id}, {bl79}, {tmp};
      add.u32        %fh0_{id}, %fh0_{id}, 0x{iv1:08x};

      and.b32        %bsh_{id}, %fh0_{id}, 63;
      shr.b64        %bv_{id}, {ba}, %bsh_{id};
      and.b64        %bv_{id}, %bv_{id}, 1;
      setp.eq.u64    %pm_{id}, %bv_{id}, 0;
      @%pm_{id} bra  {miss};

      bfe.u32        %bsh_{id}, %fh0_{id}, 6, 6;
      shr.b64        %bv_{id}, {bb}, %bsh_{id};
      and.b64        %bv_{id}, %bv_{id}, 1;
      setp.eq.u64    %pm_{id}, %bv_{id}, 0;
      @%pm_{id} bra  {miss};

      // Stage 2: Exact h0 scan against sh_targets[0..num_targets] before finishing last 3 rounds
      mov.u32        %ti_{id}, 0;
    MT_H0_LOOP_{id}:
      setp.lt.u32    %ptl_{id}, %ti_{id}, {nt};
      @!%ptl_{id} bra {miss};
      mul.wide.u32   %toff_{id}, %ti_{id}, 20;
      add.u64        %tptr_{id}, {sh_t}, %toff_{id};
      ld.shared.u32  %st0_{id}, [%tptr_{id} + 0];
      setp.eq.u32    %pm_{id}, %fh0_{id}, %st0_{id};
      @%pm_{id} bra  MT_FINISH_{id};
      add.u32        %ti_{id}, %ti_{id}, 1;
      bra            MT_H0_LOOP_{id};

    MT_FINISH_{id}:",
        tmp = tmp,
        br78 = right[1],
        bl79 = left[1],
        iv1 = RMD160_IV[1],
        ba = bloom_a,
        bb = bloom_b,
        nt = num_targets,
        sh_t = sh_targets_base,
        miss = on_miss_label,
    );

    // Stage 3 (1 in 2^32 / K keys): finish left[79] and right[78..79], then check all 5 words
    emit_rmd_step(
        out,
        &tmp,
        &mut left,
        rmd_x,
        RMD160_RL[79],
        RMD160_LOP3_LUT[4],
        RMD160_KL[4],
        RMD160_SL[79],
    );
    for j in 78..80 {
        emit_rmd_step(
            out,
            &tmp,
            &mut right,
            rmd_x,
            RMD160_RR[j],
            RMD160_LOP3_LUT[0],
            RMD160_KR[4],
            RMD160_SR[j],
        );
    }

    let _ = writeln!(
        out,
        "      add.u32 %fh1_{id}, {dl}, {er}; add.u32 %fh1_{id}, %fh1_{id}, 0x{iv2:08x};
      add.u32 %fh2_{id}, {el}, {ar}; add.u32 %fh2_{id}, %fh2_{id}, 0x{iv3:08x};
      add.u32 %fh3_{id}, {al}, {br}; add.u32 %fh3_{id}, %fh3_{id}, 0x{iv4:08x};
      add.u32 %fh4_{id}, {bl}, {cr}; add.u32 %fh4_{id}, %fh4_{id}, 0x{iv0:08x};

    MT_FULL_LOOP_{id}:
      setp.lt.u32    %ptl_{id}, %ti_{id}, {nt};
      @!%ptl_{id} bra {miss};
      mul.wide.u32   %toff_{id}, %ti_{id}, 20;
      add.u64        %tptr_{id}, {sh_t}, %toff_{id};
      ld.shared.u32  %st0_{id}, [%tptr_{id} + 0];
      ld.shared.u32  %st1_{id}, [%tptr_{id} + 4];
      ld.shared.u32  %st2_{id}, [%tptr_{id} + 8];
      ld.shared.u32  %st3_{id}, [%tptr_{id} + 12];
      ld.shared.u32  %st4_{id}, [%tptr_{id} + 16];
      setp.eq.u32    %pm_{id},  %fh0_{id}, %st0_{id};
      setp.eq.u32    %pm1_{id}, %fh1_{id}, %st1_{id};
      setp.eq.u32    %pm2_{id}, %fh2_{id}, %st2_{id};
      setp.eq.u32    %pm3_{id}, %fh3_{id}, %st3_{id};
      setp.eq.u32    %pm4_{id}, %fh4_{id}, %st4_{id};
      and.pred       %pm_{id},  %pm_{id},  %pm1_{id};
      and.pred       %pm2_{id}, %pm2_{id}, %pm3_{id};
      and.pred       %pm_{id},  %pm_{id},  %pm2_{id};
      and.pred       %pm_{id},  %pm_{id},  %pm4_{id};
      mov.u32        {ht}, %ti_{id};
      @%pm_{id} bra  {hit};
      add.u32        %ti_{id}, %ti_{id}, 1;
      bra            MT_FULL_LOOP_{id};
    }}",
        id = id,
        al = left[0],
        bl = left[1],
        dl = left[3],
        el = left[4],
        ar = right[0],
        br = right[1],
        cr = right[2],
        er = right[4],
        iv0 = RMD160_IV[0],
        iv2 = RMD160_IV[2],
        iv3 = RMD160_IV[3],
        iv4 = RMD160_IV[4],
        nt = num_targets,
        sh_t = sh_targets_base,
        ht = hit_tidx,
        hit = on_match_label,
        miss = on_miss_label,
    );
}

/// Generates complete Ada Lovelace (`sm_89`) PTX module containing:
/// 1. `p71_test_hash160`: bit-exact 20-byte HASH160 verification kernel.
/// 2. `p71_search_kernel`: zero-global-center `C ± i*G` SafeGCD + SHA-256 + RIPEMD-160 scanner.
pub fn generate_p71_ptx() -> String {
    generate_p71_ptx_with_max_regs(None)
}

pub fn generate_p71_ptx_with_max_regs(max_regs: Option<u32>) -> String {
    let mut out = String::with_capacity(96 * 1024);
    let maxnreg_directive = match max_regs {
        Some(r) => format!(".maxnreg {r}\n"),
        None => String::new(),
    };

    let _ = writeln!(
        out,
        ".version 8.0
.target sm_89
.address_size 64

// ============================================================================
// Kernel 1: Bit-exact compressed-pubkey HASH160 verification kernel
// ============================================================================
.visible .entry p71_test_hash160(
    .param .u64 p_x_in,
    .param .u64 p_y0_in,
    .param .u64 p_h160_out,
    .param .u32 p_count
)
{{
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %gid, %count;
    .reg .pred %p_in;
    .reg .u64 %b_x, %b_y0, %b_out, %off32, %off8, %off20, %addr;
    .reg .u64 %x0, %x1, %x2, %x3, %y0;
    .reg .u32 %rx0, %rx1, %rx2, %rx3, %rx4, %rx5, %rx6, %rx7;
    .reg .u32 %h0, %h1, %h2, %h3, %h4;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;
    ld.param.u32 %count, [p_count];
    setp.lt.u32 %p_in, %gid, %count;
    @!%p_in bra TEST_EXIT;

    ld.param.u64 %b_x, [p_x_in];
    ld.param.u64 %b_y0, [p_y0_in];
    ld.param.u64 %b_out, [p_h160_out];

    mul.wide.u32 %off32, %gid, 32;
    add.u64 %addr, %b_x, %off32;
    ld.global.u64 %x0, [%addr + 0];
    ld.global.u64 %x1, [%addr + 8];
    ld.global.u64 %x2, [%addr + 16];
    ld.global.u64 %x3, [%addr + 24];

    mul.wide.u32 %off8, %gid, 8;
    add.u64 %addr, %b_y0, %off8;
    ld.global.u64 %y0, [%addr];"
    );

    emit_sha256_compressed_to_rmd_words(
        &mut out,
        "tst",
        ["%x0", "%x1", "%x2", "%x3"],
        "%y0",
        ["%rx0", "%rx1", "%rx2", "%rx3", "%rx4", "%rx5", "%rx6", "%rx7"],
    );
    emit_rmd160_full(
        &mut out,
        "tst",
        ["%rx0", "%rx1", "%rx2", "%rx3", "%rx4", "%rx5", "%rx6", "%rx7"],
        ["%h0", "%h1", "%h2", "%h3", "%h4"],
    );

    let _ = writeln!(
        out,
        "    mul.wide.u32 %off20, %gid, 20;
    add.u64 %addr, %b_out, %off20;
    st.global.u32 [%addr + 0],  %h0;
    st.global.u32 [%addr + 4],  %h1;
    st.global.u32 [%addr + 8],  %h2;
    st.global.u32 [%addr + 12], %h3;
    st.global.u32 [%addr + 16], %h4;
TEST_EXIT:
    ret;
}}

// ============================================================================
// Kernel 2: SOTA Puzzle #71 P2PKH Search (C +/- i*G dual-key + SafeGCD 12x62)
// Shared table g_table[0..M]:
//   g_table[0] = (2*M + 1) * G  (contiguous window stride)
//   g_table[i] = i * G          for i = 1..M
// Each step scans exact contiguous block [k_base - M, k_base + M] (2*M + 1 keys)
// and updates C <- C + (2*M + 1)*G in registers using the same batch inverse.
// ============================================================================
.visible .entry p71_search_kernel(
    .param .u64 p_g_table,
    .param .u64 p_cx_lo,
    .param .u64 p_cx_hi,
    .param .u64 p_cy_lo,
    .param .u64 p_cy_hi,
    .param .u64 p_pref_lo,
    .param .u64 p_pref_hi,
    .param .u64 p_targets,
    .param .u64 p_found_count,
    .param .u64 p_found_out,
    .param .u32 p_num_threads,
    .param .u32 p_half_window,
    .param .u32 p_steps,
    .param .u32 p_num_targets,
    .param .u64 p_bloom_a,
    .param .u64 p_bloom_b
)
{maxnreg}{{
    .shared .align 16 .b8 sh_g[{sh_bytes}];
    .shared .align 4  .b8 sh_targets[{sh_tbytes}];

    .reg .u64 %zero, %p0, %p1, %k_const, %bloom_a, %bloom_b;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %gid, %num_threads, %half_win, %steps, %num_targets;
    .reg .u32 %table_entries, %load_idx, %step, %i, %s_mode, %hit_tidx, %slot_idx, %tw;
    .reg .s32 %signed_off;
    .reg .pred %p_active, %p_ld, %p_step, %p_p1, %p_p2, %p_s2, %p_s0, %p_slot;

    .reg .u64 %b_gtab, %b_cx_lo, %b_cx_hi, %b_cy_lo, %b_cy_hi;
    .reg .u64 %b_pref_lo, %b_pref_hi, %b_targets, %b_flag, %b_fout;
    .reg .u64 %sh_base, %sh_tbase, %g_addr, %s_addr, %c_off, %gid64, %p_idx, %p_off, %a_lo, %a_hi;
    .reg .u64 %tmp0, %tmp1;

    // Persistent center point C = (cx, cy) held in registers for all steps!
    .reg .u64 %cx0, %cx1, %cx2, %cx3;
    .reg .u64 %cy0, %cy1, %cy2, %cy3;
    // Batch inversion state
    .reg .u64 %acc0, %acc1, %acc2, %acc3;
    .reg .u64 %inv0, %inv1, %inv2, %inv3;
    .reg .u64 %pr0, %pr1, %pr2, %pr3;
    .reg .u64 %dx0, %dx1, %dx2, %dx3;
    .reg .u64 %invdx0, %invdx1, %invdx2, %invdx3;
    // Current jump J = (jx, jy) and sign-adjusted sy
    .reg .u64 %jx0, %jx1, %jx2, %jx3;
    .reg .u64 %jy0, %jy1, %jy2, %jy3;
    .reg .u64 %sy0, %sy1, %sy2, %sy3;
    // EC add temporaries and active point (px, py) to hash
    .reg .u64 %dy0, %dy1, %dy2, %dy3;
    .reg .u64 %lam0, %lam1, %lam2, %lam3;
    .reg .u64 %l20, %l21, %l22, %l23;
    .reg .u64 %px0, %px1, %px2, %px3;
    .reg .u64 %py0, %py1, %py2, %py3;
    .reg .u32 %rx0, %rx1, %rx2, %rx3, %rx4, %rx5, %rx6, %rx7;

    mov.u64 %zero, 0;
    mov.u64 %p0, {P0_HEX};
    mov.u64 %p1, {P1_HEX};
    mov.u64 %k_const, {K_HEX};

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;

    ld.param.u64 %b_gtab, [p_g_table];
    ld.param.u64 %b_targets, [p_targets];
    ld.param.u32 %half_win, [p_half_window];
    ld.param.u32 %num_targets, [p_num_targets];
    add.u32 %table_entries, %half_win, 1;

    // Cooperative load of (M + 1) affine generator multiples into __shared__ memory (64 B each).
    mov.u64 %sh_base, sh_g;
    mov.u32 %load_idx, %r_tid;
LD_SH_LOOP:
    setp.lt.u32 %p_ld, %load_idx, %table_entries;
    @!%p_ld bra LD_SH_DONE;
    mul.wide.u32 %p_off, %load_idx, 64;
    add.u64 %g_addr, %b_gtab, %p_off;
    add.u64 %s_addr, %sh_base, %p_off;
    ld.global.v2.u64 {{%tmp0, %tmp1}}, [%g_addr + 0];
    st.shared.v2.u64 [%s_addr + 0], {{%tmp0, %tmp1}};
    ld.global.v2.u64 {{%tmp0, %tmp1}}, [%g_addr + 16];
    st.shared.v2.u64 [%s_addr + 16], {{%tmp0, %tmp1}};
    ld.global.v2.u64 {{%tmp0, %tmp1}}, [%g_addr + 32];
    st.shared.v2.u64 [%s_addr + 32], {{%tmp0, %tmp1}};
    ld.global.v2.u64 {{%tmp0, %tmp1}}, [%g_addr + 48];
    st.shared.v2.u64 [%s_addr + 48], {{%tmp0, %tmp1}};
    add.u32 %load_idx, %load_idx, %r_ntid;
    bra LD_SH_LOOP;
LD_SH_DONE:

    // Cooperative load of target HASH160 table (num_targets * 5 u32 words) into __shared__.
    mov.u64 %sh_tbase, sh_targets;
    mul.lo.u32 %table_entries, %num_targets, 5;
    mov.u32 %load_idx, %r_tid;
LD_TGT_LOOP:
    setp.lt.u32 %p_ld, %load_idx, %table_entries;
    @!%p_ld bra LD_TGT_DONE;
    mul.wide.u32 %p_off, %load_idx, 4;
    add.u64 %g_addr, %b_targets, %p_off;
    add.u64 %s_addr, %sh_tbase, %p_off;
    ld.global.u32 %tw, [%g_addr];
    st.shared.u32 [%s_addr], %tw;
    add.u32 %load_idx, %load_idx, %r_ntid;
    bra LD_TGT_LOOP;
LD_TGT_DONE:
    bar.sync 0;

    ld.param.u32 %num_threads, [p_num_threads];
    setp.lt.u32 %p_active, %gid, %num_threads;
    @!%p_active bra P71_EXIT;

    ld.param.u64 %b_cx_lo, [p_cx_lo];
    ld.param.u64 %b_cx_hi, [p_cx_hi];
    ld.param.u64 %b_cy_lo, [p_cy_lo];
    ld.param.u64 %b_cy_hi, [p_cy_hi];
    ld.param.u64 %b_pref_lo, [p_pref_lo];
    ld.param.u64 %b_pref_hi, [p_pref_hi];
    ld.param.u64 %b_flag, [p_found_count];
    ld.param.u64 %b_fout, [p_found_out];
    ld.param.u32 %steps, [p_steps];
    ld.param.u64 %bloom_a, [p_bloom_a];
    ld.param.u64 %bloom_b, [p_bloom_b];

    // Load thread center point C ONCE from coalesced SoA global memory.
    cvt.u64.u32 %gid64, %gid;
    mul.wide.u32 %c_off, %gid, 16;
    add.u64 %a_lo, %b_cx_lo, %c_off;
    add.u64 %a_hi, %b_cx_hi, %c_off;
    ld.global.v2.u64 {{%cx0, %cx1}}, [%a_lo];
    ld.global.v2.u64 {{%cx2, %cx3}}, [%a_hi];
    add.u64 %a_lo, %b_cy_lo, %c_off;
    add.u64 %a_hi, %b_cy_hi, %c_off;
    ld.global.v2.u64 {{%cy0, %cy1}}, [%a_lo];
    ld.global.v2.u64 {{%cy2, %cy3}}, [%a_hi];

    mov.u32 %step, 0;
STEP_LOOP:
    setp.lt.u32 %p_step, %step, %steps;
    @!%p_step bra STEP_DONE;

    // ------------------------------------------------------------------------
    // Pass 1: Prefix products over i = 0..M (i=0 is STRIDE_G, i=1..M are i*G)
    // ------------------------------------------------------------------------
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%sh_base + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%sh_base + 16];",
        sh_bytes = P71_SHARED_TABLE_BYTES,
        sh_tbytes = P71_SHARED_TARGETS_BYTES,
        maxnreg = maxnreg_directive,
        P0_HEX = P0_HEX,
        P1_HEX = P1_HEX,
        K_HEX = K_HEX,
    );

    emit_fe_sub(
        &mut out,
        "p1_0",
        ["%acc0", "%acc1", "%acc2", "%acc3"],
        ["%jx0", "%jx1", "%jx2", "%jx3"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
    );

    let _ = writeln!(
        out,
        "    // Store pref[0] coalesced: index = 0 * num_threads + gid = gid
    add.u64 %a_lo, %b_pref_lo, %c_off;
    add.u64 %a_hi, %b_pref_hi, %c_off;
    st.global.v2.u64 [%a_lo], {{%acc0, %acc1}};
    st.global.v2.u64 [%a_hi], {{%acc2, %acc3}};

    mov.u32 %i, 1;
P1_LOOP:
    setp.le.u32 %p_p1, %i, %half_win;
    @!%p_p1 bra P1_DONE;

    mul.wide.u32 %p_off, %i, 64;
    add.u64 %s_addr, %sh_base, %p_off;
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%s_addr + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%s_addr + 16];"
    );

    emit_fe_sub(
        &mut out,
        "p1_dx",
        ["%dx0", "%dx1", "%dx2", "%dx3"],
        ["%jx0", "%jx1", "%jx2", "%jx3"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
    );
    emit_fe_mul(
        &mut out,
        "p1_acc",
        ["%acc0", "%acc1", "%acc2", "%acc3"],
        ["%acc0", "%acc1", "%acc2", "%acc3"],
        ["%dx0", "%dx1", "%dx2", "%dx3"],
    );

    let _ = writeln!(
        out,
        "    // Store pref[i] coalesced: slot = i * num_threads + gid
    mad.wide.u32 %p_idx, %i, %num_threads, %gid64;
    shl.b64 %p_off, %p_idx, 4;
    add.u64 %a_lo, %b_pref_lo, %p_off;
    add.u64 %a_hi, %b_pref_hi, %p_off;
    st.global.v2.u64 [%a_lo], {{%acc0, %acc1}};
    st.global.v2.u64 [%a_hi], {{%acc2, %acc3}};

    add.u32 %i, %i, 1;
    bra P1_LOOP;
P1_DONE:"
    );

    // Single SafeGCD 12x62 inversion amortizes across (2*M + 1) keys + stride update!
    emit_fe_inv_inline(
        &mut out,
        "batch",
        ["%inv0", "%inv1", "%inv2", "%inv3"],
        ["%acc0", "%acc1", "%acc2", "%acc3"],
    );

    // Hash center key C (offset = 0) using the single shared HASH160 block (s_mode = 2).
    let _ = writeln!(
        out,
        "    mov.u64 %px0, %cx0; mov.u64 %px1, %cx1; mov.u64 %px2, %cx2; mov.u64 %px3, %cx3;
    mov.u64 %py0, %cy0;
    mov.s32 %signed_off, 0;
    mov.u32 %s_mode, 2;
    bra HASH160_ENTRY;

PASS2_START:
    mov.u32 %i, %half_win;
PASS2_LOOP:
    // Load prev = pref[i - 1]
    sub.u32 %load_idx, %i, 1;
    mad.wide.u32 %p_idx, %load_idx, %num_threads, %gid64;
    shl.b64 %p_off, %p_idx, 4;
    add.u64 %a_lo, %b_pref_lo, %p_off;
    add.u64 %a_hi, %b_pref_hi, %p_off;
    ld.global.v2.u64 {{%pr0, %pr1}}, [%a_lo];
    ld.global.v2.u64 {{%pr2, %pr3}}, [%a_hi];

    // Load J_i = (jx, jy) from __shared__
    mul.wide.u32 %p_off, %i, 64;
    add.u64 %s_addr, %sh_base, %p_off;
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%s_addr + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%s_addr + 16];
    ld.shared.v2.u64 {{%jy0, %jy1}}, [%s_addr + 32];
    ld.shared.v2.u64 {{%jy2, %jy3}}, [%s_addr + 48];"
    );

    emit_fe_mul(
        &mut out,
        "p2_invdx",
        ["%invdx0", "%invdx1", "%invdx2", "%invdx3"],
        ["%inv0", "%inv1", "%inv2", "%inv3"],
        ["%pr0", "%pr1", "%pr2", "%pr3"],
    );
    emit_fe_sub(
        &mut out,
        "p2_dx",
        ["%dx0", "%dx1", "%dx2", "%dx3"],
        ["%jx0", "%jx1", "%jx2", "%jx3"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
    );
    emit_fe_mul(
        &mut out,
        "p2_upd",
        ["%inv0", "%inv1", "%inv2", "%inv3"],
        ["%inv0", "%inv1", "%inv2", "%inv3"],
        ["%dx0", "%dx1", "%dx2", "%dx3"],
    );

    // First half of dual pair: C + i*G (s_mode = 0, sy = +J_y, offset = +i)
    let _ = writeln!(
        out,
        "    mov.u64 %sy0, %jy0; mov.u64 %sy1, %jy1; mov.u64 %sy2, %jy2; mov.u64 %sy3, %jy3;
    mov.b32 %signed_off, %i;
    mov.u32 %s_mode, 0;
    bra EC_ADD_PAIR;

PAIR_NEG:
    // Second half of dual pair: C - i*G (s_mode = 1, sy = p - J_y, offset = -i)
    // J_y != 0 for all generator multiples i*G, so p - J_y is canonical in (0, p).
    sub.cc.u64  %sy0, %p0, %jy0;
    subc.cc.u64 %sy1, %p1, %jy1;
    subc.cc.u64 %sy2, %p1, %jy2;
    subc.u64    %sy3, %p1, %jy3;
    neg.s32 %signed_off, %signed_off;
    mov.u32 %s_mode, 1;

EC_ADD_PAIR:"
    );

    emit_fe_sub(
        &mut out,
        "pair_dy",
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%sy0", "%sy1", "%sy2", "%sy3"],
        ["%cy0", "%cy1", "%cy2", "%cy3"],
    );
    emit_fe_mul(
        &mut out,
        "pair_lam",
        ["%lam0", "%lam1", "%lam2", "%lam3"],
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%invdx0", "%invdx1", "%invdx2", "%invdx3"],
    );
    emit_fe_sqr(
        &mut out,
        "pair_l2",
        ["%l20", "%l21", "%l22", "%l23"],
        ["%lam0", "%lam1", "%lam2", "%lam3"],
    );
    emit_fe_sub(
        &mut out,
        "pair_x1",
        ["%px0", "%px1", "%px2", "%px3"],
        ["%l20", "%l21", "%l22", "%l23"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
    );
    emit_fe_sub(
        &mut out,
        "pair_x2",
        ["%px0", "%px1", "%px2", "%px3"],
        ["%px0", "%px1", "%px2", "%px3"],
        ["%jx0", "%jx1", "%jx2", "%jx3"],
    );
    emit_fe_sub(
        &mut out,
        "pair_cxpx",
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
        ["%px0", "%px1", "%px2", "%px3"],
    );
    emit_fe_mul(
        &mut out,
        "pair_y1",
        ["%py0", "%py1", "%py2", "%py3"],
        ["%lam0", "%lam1", "%lam2", "%lam3"],
        ["%dy0", "%dy1", "%dy2", "%dy3"],
    );
    emit_fe_sub(
        &mut out,
        "pair_y2",
        ["%py0", "%py1", "%py2", "%py3"],
        ["%py0", "%py1", "%py2", "%py3"],
        ["%cy0", "%cy1", "%cy2", "%cy3"],
    );

    // Single shared inline HASH160 block (L1 I-cache friendly)
    let _ = writeln!(out, "HASH160_ENTRY:");
    emit_sha256_compressed_to_rmd_words(
        &mut out,
        "srch",
        ["%px0", "%px1", "%px2", "%px3"],
        "%py0",
        ["%rx0", "%rx1", "%rx2", "%rx3", "%rx4", "%rx5", "%rx6", "%rx7"],
    );
    emit_rmd160_multi_target_match(
        &mut out,
        "srch",
        ["%rx0", "%rx1", "%rx2", "%rx3", "%rx4", "%rx5", "%rx6", "%rx7"],
        "%sh_tbase",
        "%num_targets",
        "%bloom_a",
        "%bloom_b",
        "%hit_tidx",
        "HASH_FOUND_HIT",
        "HASH_DONE",
    );

    let _ = writeln!(
        out,
        "    bra HASH_DONE;

HASH_FOUND_HIT:
    atom.global.add.u32 %slot_idx, [%b_flag], 1;
    setp.lt.u32 %p_slot, %slot_idx, {max_found};
    @!%p_slot bra HASH_DONE;
    mul.wide.u32 %p_off, %slot_idx, 16;
    add.u64 %a_lo, %b_fout, %p_off;
    st.global.u32 [%a_lo + 0], %gid;
    st.global.u32 [%a_lo + 4], %step;
    st.global.s32 [%a_lo + 8], %signed_off;
    st.global.u32 [%a_lo + 12], %hit_tidx;",
        max_found = P71_MAX_FOUND_RECORDS,
    );

    let _ = writeln!(
        out,
        "HASH_DONE:
    setp.eq.u32 %p_s2, %s_mode, 2;
    @%p_s2 bra PASS2_START;
    setp.eq.u32 %p_s0, %s_mode, 0;
    @%p_s0 bra PAIR_NEG;

    sub.u32 %i, %i, 1;
    setp.ge.u32 %p_p2, %i, 1;
    @%p_p2 bra PASS2_LOOP;

    // ------------------------------------------------------------------------
    // Advance center in-place: C <- C + STRIDE_G using remaining %inv0..%inv3!
    // ------------------------------------------------------------------------
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%sh_base + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%sh_base + 16];
    ld.shared.v2.u64 {{%jy0, %jy1}}, [%sh_base + 32];
    ld.shared.v2.u64 {{%jy2, %jy3}}, [%sh_base + 48];"
    );

    emit_fe_sub(
        &mut out,
        "adv_dy",
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%jy0", "%jy1", "%jy2", "%jy3"],
        ["%cy0", "%cy1", "%cy2", "%cy3"],
    );
    emit_fe_mul(
        &mut out,
        "adv_lam",
        ["%lam0", "%lam1", "%lam2", "%lam3"],
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%inv0", "%inv1", "%inv2", "%inv3"],
    );
    emit_fe_sqr(
        &mut out,
        "adv_l2",
        ["%l20", "%l21", "%l22", "%l23"],
        ["%lam0", "%lam1", "%lam2", "%lam3"],
    );
    emit_fe_sub(
        &mut out,
        "adv_x1",
        ["%px0", "%px1", "%px2", "%px3"],
        ["%l20", "%l21", "%l22", "%l23"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
    );
    emit_fe_sub(
        &mut out,
        "adv_x2",
        ["%px0", "%px1", "%px2", "%px3"],
        ["%px0", "%px1", "%px2", "%px3"],
        ["%jx0", "%jx1", "%jx2", "%jx3"],
    );
    emit_fe_sub(
        &mut out,
        "adv_cxpx",
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
        ["%px0", "%px1", "%px2", "%px3"],
    );
    emit_fe_mul(
        &mut out,
        "adv_y1",
        ["%py0", "%py1", "%py2", "%py3"],
        ["%lam0", "%lam1", "%lam2", "%lam3"],
        ["%dy0", "%dy1", "%dy2", "%dy3"],
    );
    emit_fe_sub(
        &mut out,
        "adv_y2",
        ["%cy0", "%cy1", "%cy2", "%cy3"],
        ["%py0", "%py1", "%py2", "%py3"],
        ["%cy0", "%cy1", "%cy2", "%cy3"],
    );

    let _ = writeln!(
        out,
        "    mov.u64 %cx0, %px0; mov.u64 %cx1, %px1; mov.u64 %cx2, %px2; mov.u64 %cx3, %px3;
    add.u32 %step, %step, 1;
    bra STEP_LOOP;

STEP_DONE:
    // Persist updated center C back to coalesced SoA global memory ONCE at kernel exit.
    add.u64 %a_lo, %b_cx_lo, %c_off;
    add.u64 %a_hi, %b_cx_hi, %c_off;
    st.global.v2.u64 [%a_lo], {{%cx0, %cx1}};
    st.global.v2.u64 [%a_hi], {{%cx2, %cx3}};
    add.u64 %a_lo, %b_cy_lo, %c_off;
    add.u64 %a_hi, %b_cy_hi, %c_off;
    st.global.v2.u64 [%a_lo], {{%cy0, %cy1}};
    st.global.v2.u64 [%a_hi], {{%cy2, %cy3}};

P71_EXIT:
    ret;
}}

// ============================================================================
// Kernel 3A: Split Pass 1 - Prefix Products + SafeGCD 12x62 (zero hash regs)
// ============================================================================
.visible .entry p71_pass1_safegcd(
    .param .u64 p_g_table,
    .param .u64 p_cx_lo,
    .param .u64 p_cx_hi,
    .param .u64 p_pref_lo,
    .param .u64 p_pref_hi,
    .param .u64 p_inv_lo,
    .param .u64 p_inv_hi,
    .param .u32 p_num_threads,
    .param .u32 p_half_window
)
{{
    .shared .align 16 .b8 sh_gx[{sh_gx_bytes}];

    .reg .u64 %zero, %p0, %p1, %k_const;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %gid, %num_threads, %half_win, %table_entries, %load_idx, %i;
    .reg .pred %p_active, %p_ld, %p_p1;
    .reg .u64 %b_gtab, %b_cx_lo, %b_cx_hi, %b_pref_lo, %b_pref_hi, %b_inv_lo, %b_inv_hi;
    .reg .u64 %sh_base, %g_addr, %s_addr, %c_off, %gid64, %p_idx, %p_off, %a_lo, %a_hi;
    .reg .u64 %tmp0, %tmp1;
    .reg .u64 %cx0, %cx1, %cx2, %cx3;
    .reg .u64 %jx0, %jx1, %jx2, %jx3;
    .reg .u64 %dx0, %dx1, %dx2, %dx3;
    .reg .u64 %acc0, %acc1, %acc2, %acc3;
    .reg .u64 %inv0, %inv1, %inv2, %inv3;

    mov.u64 %zero, 0;
    mov.u64 %p0, {P0_HEX};
    mov.u64 %p1, {P1_HEX};
    mov.u64 %k_const, {K_HEX};

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;

    ld.param.u64 %b_gtab, [p_g_table];
    ld.param.u32 %half_win, [p_half_window];
    add.u32 %table_entries, %half_win, 1;

    mov.u64 %sh_base, sh_gx;
    mov.u32 %load_idx, %r_tid;
S1_LD_LOOP:
    setp.lt.u32 %p_ld, %load_idx, %table_entries;
    @!%p_ld bra S1_LD_DONE;
    mul.wide.u32 %p_off, %load_idx, 64;
    add.u64 %g_addr, %b_gtab, %p_off;
    mul.wide.u32 %p_off, %load_idx, 32;
    add.u64 %s_addr, %sh_base, %p_off;
    ld.global.v2.u64 {{%tmp0, %tmp1}}, [%g_addr + 0];
    st.shared.v2.u64 [%s_addr + 0], {{%tmp0, %tmp1}};
    ld.global.v2.u64 {{%tmp0, %tmp1}}, [%g_addr + 16];
    st.shared.v2.u64 [%s_addr + 16], {{%tmp0, %tmp1}};
    add.u32 %load_idx, %load_idx, %r_ntid;
    bra S1_LD_LOOP;
S1_LD_DONE:
    bar.sync 0;

    ld.param.u32 %num_threads, [p_num_threads];
    setp.lt.u32 %p_active, %gid, %num_threads;
    @!%p_active bra S1_EXIT;

    ld.param.u64 %b_cx_lo, [p_cx_lo];
    ld.param.u64 %b_cx_hi, [p_cx_hi];
    ld.param.u64 %b_pref_lo, [p_pref_lo];
    ld.param.u64 %b_pref_hi, [p_pref_hi];
    ld.param.u64 %b_inv_lo, [p_inv_lo];
    ld.param.u64 %b_inv_hi, [p_inv_hi];

    cvt.u64.u32 %gid64, %gid;
    mul.wide.u32 %c_off, %gid, 16;
    add.u64 %a_lo, %b_cx_lo, %c_off;
    add.u64 %a_hi, %b_cx_hi, %c_off;
    ld.global.v2.u64 {{%cx0, %cx1}}, [%a_lo];
    ld.global.v2.u64 {{%cx2, %cx3}}, [%a_hi];

    ld.shared.v2.u64 {{%jx0, %jx1}}, [%sh_base + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%sh_base + 16];",
        sh_gx_bytes = (P71_MAX_HALF_WINDOW + 1) * 32,
        P0_HEX = P0_HEX,
        P1_HEX = P1_HEX,
        K_HEX = K_HEX,
    );

    emit_fe_sub(
        &mut out,
        "s1_0",
        ["%acc0", "%acc1", "%acc2", "%acc3"],
        ["%jx0", "%jx1", "%jx2", "%jx3"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
    );

    let _ = writeln!(
        out,
        "    add.u64 %a_lo, %b_pref_lo, %c_off;
    add.u64 %a_hi, %b_pref_hi, %c_off;
    st.global.v2.u64 [%a_lo], {{%acc0, %acc1}};
    st.global.v2.u64 [%a_hi], {{%acc2, %acc3}};

    mov.u32 %i, 1;
S1_LOOP:
    setp.le.u32 %p_p1, %i, %half_win;
    @!%p_p1 bra S1_INV;
    mul.wide.u32 %p_off, %i, 32;
    add.u64 %s_addr, %sh_base, %p_off;
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%s_addr + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%s_addr + 16];"
    );

    emit_fe_sub(
        &mut out,
        "s1_dx",
        ["%dx0", "%dx1", "%dx2", "%dx3"],
        ["%jx0", "%jx1", "%jx2", "%jx3"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
    );
    emit_fe_mul(
        &mut out,
        "s1_acc",
        ["%acc0", "%acc1", "%acc2", "%acc3"],
        ["%acc0", "%acc1", "%acc2", "%acc3"],
        ["%dx0", "%dx1", "%dx2", "%dx3"],
    );

    let _ = writeln!(
        out,
        "    mad.wide.u32 %p_idx, %i, %num_threads, %gid64;
    shl.b64 %p_off, %p_idx, 4;
    add.u64 %a_lo, %b_pref_lo, %p_off;
    add.u64 %a_hi, %b_pref_hi, %p_off;
    st.global.v2.u64 [%a_lo], {{%acc0, %acc1}};
    st.global.v2.u64 [%a_hi], {{%acc2, %acc3}};
    add.u32 %i, %i, 1;
    bra S1_LOOP;
S1_INV:"
    );

    emit_fe_inv_inline(
        &mut out,
        "s1_sgcd",
        ["%inv0", "%inv1", "%inv2", "%inv3"],
        ["%acc0", "%acc1", "%acc2", "%acc3"],
    );

    let _ = writeln!(
        out,
        "    add.u64 %a_lo, %b_inv_lo, %c_off;
    add.u64 %a_hi, %b_inv_hi, %c_off;
    st.global.v2.u64 [%a_lo], {{%inv0, %inv1}};
    st.global.v2.u64 [%a_hi], {{%inv2, %inv3}};
S1_EXIT:
    ret;
}}

// ============================================================================
// Kernel 3B: Split Pass 2 - Unwind + Dual C +/- i*G + SHA-256 + RIPEMD-160 + Bloom
// Zero SafeGCD registers -> drops from 178 regs to <=112 regs (4-5 blocks/SM!)
// ============================================================================
.visible .entry p71_pass2_hash(
    .param .u64 p_g_table,
    .param .u64 p_cx_lo,
    .param .u64 p_cx_hi,
    .param .u64 p_cy_lo,
    .param .u64 p_cy_hi,
    .param .u64 p_pref_lo,
    .param .u64 p_pref_hi,
    .param .u64 p_inv_lo,
    .param .u64 p_inv_hi,
    .param .u64 p_targets,
    .param .u64 p_found_count,
    .param .u64 p_found_out,
    .param .u32 p_num_threads,
    .param .u32 p_half_window,
    .param .u32 p_step_idx,
    .param .u32 p_num_targets,
    .param .u64 p_bloom_a,
    .param .u64 p_bloom_b
)
{{
    .shared .align 16 .b8 sh_g[{sh_bytes}];
    .shared .align 4  .b8 sh_targets[{sh_tbytes}];

    .reg .u64 %zero, %p0, %p1, %k_const, %bloom_a, %bloom_b;
    .reg .u32 %r_tid, %r_ctaid, %r_ntid, %gid, %num_threads, %half_win, %step, %num_targets;
    .reg .u32 %table_entries, %load_idx, %i, %s_mode, %hit_tidx, %slot_idx, %tw;
    .reg .s32 %signed_off;
    .reg .pred %p_active, %p_ld, %p_p2, %p_s2, %p_s0, %p_slot;

    .reg .u64 %b_gtab, %b_cx_lo, %b_cx_hi, %b_cy_lo, %b_cy_hi;
    .reg .u64 %b_pref_lo, %b_pref_hi, %b_inv_lo, %b_inv_hi, %b_targets, %b_flag, %b_fout;
    .reg .u64 %sh_base, %sh_tbase, %g_addr, %s_addr, %c_off, %gid64, %p_idx, %p_off, %a_lo, %a_hi;
    .reg .u64 %tmp0, %tmp1;

    .reg .u64 %cx0, %cx1, %cx2, %cx3;
    .reg .u64 %cy0, %cy1, %cy2, %cy3;
    .reg .u64 %inv0, %inv1, %inv2, %inv3;
    .reg .u64 %pr0, %pr1, %pr2, %pr3;
    .reg .u64 %dx0, %dx1, %dx2, %dx3;
    .reg .u64 %invdx0, %invdx1, %invdx2, %invdx3;
    .reg .u64 %jx0, %jx1, %jx2, %jx3;
    .reg .u64 %jy0, %jy1, %jy2, %jy3;
    .reg .u64 %sy0, %sy1, %sy2, %sy3;
    .reg .u64 %dy0, %dy1, %dy2, %dy3;
    .reg .u64 %lam0, %lam1, %lam2, %lam3;
    .reg .u64 %l20, %l21, %l22, %l23;
    .reg .u64 %px0, %px1, %px2, %px3;
    .reg .u64 %py0, %py1, %py2, %py3;
    .reg .u32 %rx0, %rx1, %rx2, %rx3, %rx4, %rx5, %rx6, %rx7;

    mov.u64 %zero, 0;
    mov.u64 %p0, {P0_HEX};
    mov.u64 %p1, {P1_HEX};
    mov.u64 %k_const, {K_HEX};

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mov.u32 %r_ntid, %ntid.x;
    mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;

    ld.param.u64 %b_gtab, [p_g_table];
    ld.param.u64 %b_targets, [p_targets];
    ld.param.u32 %half_win, [p_half_window];
    ld.param.u32 %num_targets, [p_num_targets];
    add.u32 %table_entries, %half_win, 1;

    mov.u64 %sh_base, sh_g;
    mov.u32 %load_idx, %r_tid;
S2_LD_G:
    setp.lt.u32 %p_ld, %load_idx, %table_entries;
    @!%p_ld bra S2_LD_G_DONE;
    mul.wide.u32 %p_off, %load_idx, 64;
    add.u64 %g_addr, %b_gtab, %p_off;
    add.u64 %s_addr, %sh_base, %p_off;
    ld.global.v2.u64 {{%tmp0, %tmp1}}, [%g_addr + 0];
    st.shared.v2.u64 [%s_addr + 0], {{%tmp0, %tmp1}};
    ld.global.v2.u64 {{%tmp0, %tmp1}}, [%g_addr + 16];
    st.shared.v2.u64 [%s_addr + 16], {{%tmp0, %tmp1}};
    ld.global.v2.u64 {{%tmp0, %tmp1}}, [%g_addr + 32];
    st.shared.v2.u64 [%s_addr + 32], {{%tmp0, %tmp1}};
    ld.global.v2.u64 {{%tmp0, %tmp1}}, [%g_addr + 48];
    st.shared.v2.u64 [%s_addr + 48], {{%tmp0, %tmp1}};
    add.u32 %load_idx, %load_idx, %r_ntid;
    bra S2_LD_G;
S2_LD_G_DONE:

    mov.u64 %sh_tbase, sh_targets;
    mul.lo.u32 %table_entries, %num_targets, 5;
    mov.u32 %load_idx, %r_tid;
S2_LD_T:
    setp.lt.u32 %p_ld, %load_idx, %table_entries;
    @!%p_ld bra S2_LD_T_DONE;
    mul.wide.u32 %p_off, %load_idx, 4;
    add.u64 %g_addr, %b_targets, %p_off;
    add.u64 %s_addr, %sh_tbase, %p_off;
    ld.global.u32 %tw, [%g_addr];
    st.shared.u32 [%s_addr], %tw;
    add.u32 %load_idx, %load_idx, %r_ntid;
    bra S2_LD_T;
S2_LD_T_DONE:
    bar.sync 0;

    ld.param.u32 %num_threads, [p_num_threads];
    setp.lt.u32 %p_active, %gid, %num_threads;
    @!%p_active bra S2_EXIT;

    ld.param.u64 %b_cx_lo, [p_cx_lo];
    ld.param.u64 %b_cx_hi, [p_cx_hi];
    ld.param.u64 %b_cy_lo, [p_cy_lo];
    ld.param.u64 %b_cy_hi, [p_cy_hi];
    ld.param.u64 %b_pref_lo, [p_pref_lo];
    ld.param.u64 %b_pref_hi, [p_pref_hi];
    ld.param.u64 %b_inv_lo, [p_inv_lo];
    ld.param.u64 %b_inv_hi, [p_inv_hi];
    ld.param.u64 %b_flag, [p_found_count];
    ld.param.u64 %b_fout, [p_found_out];
    ld.param.u32 %step, [p_step_idx];
    ld.param.u64 %bloom_a, [p_bloom_a];
    ld.param.u64 %bloom_b, [p_bloom_b];

    cvt.u64.u32 %gid64, %gid;
    mul.wide.u32 %c_off, %gid, 16;
    add.u64 %a_lo, %b_cx_lo, %c_off;
    add.u64 %a_hi, %b_cx_hi, %c_off;
    ld.global.v2.u64 {{%cx0, %cx1}}, [%a_lo];
    ld.global.v2.u64 {{%cx2, %cx3}}, [%a_hi];
    add.u64 %a_lo, %b_cy_lo, %c_off;
    add.u64 %a_hi, %b_cy_hi, %c_off;
    ld.global.v2.u64 {{%cy0, %cy1}}, [%a_lo];
    ld.global.v2.u64 {{%cy2, %cy3}}, [%a_hi];
    add.u64 %a_lo, %b_inv_lo, %c_off;
    add.u64 %a_hi, %b_inv_hi, %c_off;
    ld.global.v2.u64 {{%inv0, %inv1}}, [%a_lo];
    ld.global.v2.u64 {{%inv2, %inv3}}, [%a_hi];

    // Center key C (offset = 0)
    mov.u64 %px0, %cx0; mov.u64 %px1, %cx1; mov.u64 %px2, %cx2; mov.u64 %px3, %cx3;
    mov.u64 %py0, %cy0;
    mov.s32 %signed_off, 0;
    mov.u32 %s_mode, 2;
    bra S2_HASH_ENTRY;

S2_PASS2_START:
    mov.u32 %i, %half_win;
S2_PASS2_LOOP:
    sub.u32 %load_idx, %i, 1;
    mad.wide.u32 %p_idx, %load_idx, %num_threads, %gid64;
    shl.b64 %p_off, %p_idx, 4;
    add.u64 %a_lo, %b_pref_lo, %p_off;
    add.u64 %a_hi, %b_pref_hi, %p_off;
    ld.global.v2.u64 {{%pr0, %pr1}}, [%a_lo];
    ld.global.v2.u64 {{%pr2, %pr3}}, [%a_hi];

    mul.wide.u32 %p_off, %i, 64;
    add.u64 %s_addr, %sh_base, %p_off;
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%s_addr + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%s_addr + 16];
    ld.shared.v2.u64 {{%jy0, %jy1}}, [%s_addr + 32];
    ld.shared.v2.u64 {{%jy2, %jy3}}, [%s_addr + 48];",
        sh_bytes = P71_SHARED_TABLE_BYTES,
        sh_tbytes = P71_SHARED_TARGETS_BYTES,
        P0_HEX = P0_HEX,
        P1_HEX = P1_HEX,
        K_HEX = K_HEX,
    );

    emit_fe_mul(
        &mut out,
        "s2_invdx",
        ["%invdx0", "%invdx1", "%invdx2", "%invdx3"],
        ["%inv0", "%inv1", "%inv2", "%inv3"],
        ["%pr0", "%pr1", "%pr2", "%pr3"],
    );
    emit_fe_sub(
        &mut out,
        "s2_dx",
        ["%dx0", "%dx1", "%dx2", "%dx3"],
        ["%jx0", "%jx1", "%jx2", "%jx3"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
    );
    emit_fe_mul(
        &mut out,
        "s2_upd",
        ["%inv0", "%inv1", "%inv2", "%inv3"],
        ["%inv0", "%inv1", "%inv2", "%inv3"],
        ["%dx0", "%dx1", "%dx2", "%dx3"],
    );

    let _ = writeln!(
        out,
        "    mov.u64 %sy0, %jy0; mov.u64 %sy1, %jy1; mov.u64 %sy2, %jy2; mov.u64 %sy3, %jy3;
    mov.b32 %signed_off, %i;
    mov.u32 %s_mode, 0;
    bra S2_EC_ADD;

S2_PAIR_NEG:
    sub.cc.u64  %sy0, %p0, %jy0;
    subc.cc.u64 %sy1, %p1, %jy1;
    subc.cc.u64 %sy2, %p1, %jy2;
    subc.u64    %sy3, %p1, %jy3;
    neg.s32 %signed_off, %signed_off;
    mov.u32 %s_mode, 1;

S2_EC_ADD:"
    );

    emit_fe_sub(
        &mut out,
        "s2_dy",
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%sy0", "%sy1", "%sy2", "%sy3"],
        ["%cy0", "%cy1", "%cy2", "%cy3"],
    );
    emit_fe_mul(
        &mut out,
        "s2_lam",
        ["%lam0", "%lam1", "%lam2", "%lam3"],
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%invdx0", "%invdx1", "%invdx2", "%invdx3"],
    );
    emit_fe_sqr(
        &mut out,
        "s2_l2",
        ["%l20", "%l21", "%l22", "%l23"],
        ["%lam0", "%lam1", "%lam2", "%lam3"],
    );
    emit_fe_sub(
        &mut out,
        "s2_x1",
        ["%px0", "%px1", "%px2", "%px3"],
        ["%l20", "%l21", "%l22", "%l23"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
    );
    emit_fe_sub(
        &mut out,
        "s2_x2",
        ["%px0", "%px1", "%px2", "%px3"],
        ["%px0", "%px1", "%px2", "%px3"],
        ["%jx0", "%jx1", "%jx2", "%jx3"],
    );
    emit_fe_sub(
        &mut out,
        "s2_cxpx",
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
        ["%px0", "%px1", "%px2", "%px3"],
    );
    emit_fe_mul(
        &mut out,
        "s2_y1",
        ["%py0", "%py1", "%py2", "%py3"],
        ["%lam0", "%lam1", "%lam2", "%lam3"],
        ["%dy0", "%dy1", "%dy2", "%dy3"],
    );
    emit_fe_sub(
        &mut out,
        "s2_y2",
        ["%py0", "%py1", "%py2", "%py3"],
        ["%py0", "%py1", "%py2", "%py3"],
        ["%cy0", "%cy1", "%cy2", "%cy3"],
    );

    let _ = writeln!(out, "S2_HASH_ENTRY:");
    emit_sha256_compressed_to_rmd_words(
        &mut out,
        "s2h",
        ["%px0", "%px1", "%px2", "%px3"],
        "%py0",
        ["%rx0", "%rx1", "%rx2", "%rx3", "%rx4", "%rx5", "%rx6", "%rx7"],
    );
    emit_rmd160_multi_target_match(
        &mut out,
        "s2h",
        ["%rx0", "%rx1", "%rx2", "%rx3", "%rx4", "%rx5", "%rx6", "%rx7"],
        "%sh_tbase",
        "%num_targets",
        "%bloom_a",
        "%bloom_b",
        "%hit_tidx",
        "S2_FOUND_HIT",
        "S2_HASH_DONE",
    );

    let _ = writeln!(
        out,
        "    bra S2_HASH_DONE;

S2_FOUND_HIT:
    atom.global.add.u32 %slot_idx, [%b_flag], 1;
    setp.lt.u32 %p_slot, %slot_idx, {max_found};
    @!%p_slot bra S2_HASH_DONE;
    mul.wide.u32 %p_off, %slot_idx, 16;
    add.u64 %a_lo, %b_fout, %p_off;
    st.global.u32 [%a_lo + 0], %gid;
    st.global.u32 [%a_lo + 4], %step;
    st.global.s32 [%a_lo + 8], %signed_off;
    st.global.u32 [%a_lo + 12], %hit_tidx;

S2_HASH_DONE:
    setp.eq.u32 %p_s2, %s_mode, 2;
    @%p_s2 bra S2_PASS2_START;
    setp.eq.u32 %p_s0, %s_mode, 0;
    @%p_s0 bra S2_PAIR_NEG;

    sub.u32 %i, %i, 1;
    setp.ge.u32 %p_p2, %i, 1;
    @%p_p2 bra S2_PASS2_LOOP;

    // Advance C <- C + STRIDE_G in-place and write back to L2
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%sh_base + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%sh_base + 16];
    ld.shared.v2.u64 {{%jy0, %jy1}}, [%sh_base + 32];
    ld.shared.v2.u64 {{%jy2, %jy3}}, [%sh_base + 48];",
        max_found = P71_MAX_FOUND_RECORDS,
    );

    emit_fe_sub(
        &mut out,
        "s2_adv_dy",
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%jy0", "%jy1", "%jy2", "%jy3"],
        ["%cy0", "%cy1", "%cy2", "%cy3"],
    );
    emit_fe_mul(
        &mut out,
        "s2_adv_lam",
        ["%lam0", "%lam1", "%lam2", "%lam3"],
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%inv0", "%inv1", "%inv2", "%inv3"],
    );
    emit_fe_sqr(
        &mut out,
        "s2_adv_l2",
        ["%l20", "%l21", "%l22", "%l23"],
        ["%lam0", "%lam1", "%lam2", "%lam3"],
    );
    emit_fe_sub(
        &mut out,
        "s2_adv_x1",
        ["%px0", "%px1", "%px2", "%px3"],
        ["%l20", "%l21", "%l22", "%l23"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
    );
    emit_fe_sub(
        &mut out,
        "s2_adv_x2",
        ["%px0", "%px1", "%px2", "%px3"],
        ["%px0", "%px1", "%px2", "%px3"],
        ["%jx0", "%jx1", "%jx2", "%jx3"],
    );
    emit_fe_sub(
        &mut out,
        "s2_adv_cxpx",
        ["%dy0", "%dy1", "%dy2", "%dy3"],
        ["%cx0", "%cx1", "%cx2", "%cx3"],
        ["%px0", "%px1", "%px2", "%px3"],
    );
    emit_fe_mul(
        &mut out,
        "s2_adv_y1",
        ["%py0", "%py1", "%py2", "%py3"],
        ["%lam0", "%lam1", "%lam2", "%lam3"],
        ["%dy0", "%dy1", "%dy2", "%dy3"],
    );
    emit_fe_sub(
        &mut out,
        "s2_adv_y2",
        ["%cy0", "%cy1", "%cy2", "%cy3"],
        ["%py0", "%py1", "%py2", "%py3"],
        ["%cy0", "%cy1", "%cy2", "%cy3"],
    );

    let _ = writeln!(
        out,
        "    add.u64 %a_lo, %b_cx_lo, %c_off;
    add.u64 %a_hi, %b_cx_hi, %c_off;
    st.global.v2.u64 [%a_lo], {{%px0, %px1}};
    st.global.v2.u64 [%a_hi], {{%px2, %px3}};
    add.u64 %a_lo, %b_cy_lo, %c_off;
    add.u64 %a_hi, %b_cy_hi, %c_off;
    st.global.v2.u64 [%a_lo], {{%cy0, %cy1}};
    st.global.v2.u64 [%a_hi], {{%cy2, %cy3}};
S2_EXIT:
    ret;
}}"
    );

    out
}
