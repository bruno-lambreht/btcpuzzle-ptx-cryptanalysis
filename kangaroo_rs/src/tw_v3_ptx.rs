//! Deterministic Ada Lovelace (`sm_89`) inline PTX generator for the `btcpuzzle.info`
//! `tw-v3` negation-map Shared Kangaroo protocol:
//! - Canonical `even-y` equivalence classes with history-free look-ahead 2-cycle avoidance (`undoes`)
//! - Exact 160-bit signed distances (`SDist`: `[d0, d1, d2_u32]`) covering `maxDistanceBits <= 158`
//! - Dynamic shared memory jump table (`512` jumps = 40 KB, up to `1024` jumps = 80 KB on `sm_89`)
//! - 120-byte L2-resident hot state (`x`, `y`, `pref`, `d_lo`, `d2_u32`, `meta_hot_u32`);
//!   `checks`, `anchor`, and `last_audit` stay in cold buffers untouched on 99.6% of steps
//! - Cold parameter pointers loaded on-demand via `ld.param` to keep hot registers <= 128 (0 spills)
//! - Warp-uniform early-exit SafeGCD batch inversion (`k in {9,10,11,12}`).

use std::fmt::Write;

use crate::ptx_gen::{
    K_HEX, P0_HEX, P1_HEX, emit_fe_inv_inline, emit_fe_mul, emit_fe_sqr, emit_fe_sub,
};

pub const TW_V3_CUDA_BLOCK_SIZE: u32 = 128;
pub const TW_V3_JUMP_ENTRY_BYTES: usize = 80;

/// Generates standalone `sm_89` PTX for the bit-exact `tw_v3_step_kernel`.
pub fn generate_tw_v3_ptx() -> String {
    let mut out = String::with_capacity(48 * 1024);
    let _ = writeln!(
        out,
        ".version 8.0
.target sm_89
.address_size 64

.extern .shared .align 16 .b8 smem_jumps[];

.visible .entry tw_v3_step_kernel(
    .param .u64 p_jumps,
    .param .u64 p_x_lo,
    .param .u64 p_x_hi,
    .param .u64 p_y_lo,
    .param .u64 p_y_hi,
    .param .u64 p_d_lo,
    .param .u64 p_d_hi,
    .param .u64 p_meta,
    .param .u64 p_checks,
    .param .u64 p_anchor_lo,
    .param .u64 p_anchor_hi,
    .param .u64 p_audit_lo,
    .param .u64 p_audit_hi,
    .param .u64 p_pref_lo,
    .param .u64 p_pref_hi,
    .param .u64 p_dp_out,
    .param .u64 p_dp_counter,
    .param .u64 p_exh_out,
    .param .u64 p_exh_counter,
    .param .u64 p_adds_out,
    .param .u32 p_num_threads,
    .param .u32 p_batch_per_thread,
    .param .u32 p_steps_per_dispatch,
    .param .u32 p_jump_mask,
    .param .u32 p_check_shift,
    .param .u32 p_audit_shift,
    .param .u32 p_dp_shift,
    .param .u32 p_quiet_limit,
    .param .u32 p_max_dps,
    .param .u32 p_max_exh,
    .param .u64 p_dist_lim0,
    .param .u64 p_dist_lim1,
    .param .u64 p_dist_lim2
)
{{
    .reg .u32 %r_tid, %r_ntid, %r_ctaid, %gid;
    .reg .u32 %num_threads, %batch, %steps, %jump_mask, %jump_count, %copy_idx, %smem_off32;
    .reg .u32 %check_shift, %audit_shift, %quiet_limit;
    .reg .u32 %step, %b, %rev, %k_idx, %j_idx, %next_j_raw;
    .reg .u32 %meta32, %quiet, %ahead, %d_neg, %neg_e, %frozen, %d2_u32, %tmp32, %slot;
    .reg .u64 %jumps_base, %x_lo_base, %x_hi_base, %y_lo_base, %y_hi_base;
    .reg .u64 %d_lo_base, %d_hi_base, %meta_base, %pref_lo_base, %pref_hi_base;
    .reg .u64 %smem_base, %j_gptr, %j_sptr, %ptr16, %ptr4, %off16, %off8, %off4, %off64;
    .reg .u64 %local_adds, %d0, %d1, %d2, %d2_signed;
    .reg .u64 %run0, %run1, %run2, %run3;
    .reg .u64 %inv0, %inv1, %inv2, %inv3;
    .reg .u64 %px0, %px1, %px2, %px3, %py0, %py1, %py2, %py3;
    .reg .u64 %jx0, %jx1, %jx2, %jx3, %jy0, %jy1, %jy2, %jy3;
    .reg .u64 %dx0, %dx1, %dx2, %dx3, %dy0, %dy1, %dy2, %dy3;
    .reg .u64 %pr0, %pr1, %pr2, %pr3, %idx0, %idx1, %idx2, %idx3;
    .reg .u64 %lam0, %lam1, %lam2, %lam3, %rx0, %rx1, %rx2, %rx3, %ry0, %ry1, %ry2, %ry3;
    .reg .u64 %t0, %t1, %t2, %t3;
    .reg .u64 %jd_lo, %jd_hi, %zero, %k_const, %p0, %p1, %dx_or, %top_bits, %tmp64;
    .reg .pred %p_ok, %p_copy, %p_step, %p_b, %p_frozen, %p_dx_nz, %p_odd, %p_undo, %p_over;
    .reg .pred %p_chk, %p_aud, %p_slot, %p_quiet_over, %p_dist_over, %p_retire;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;

    ld.param.u64 %jumps_base, [p_jumps];
    ld.param.u32 %jump_mask, [p_jump_mask];
    add.u32 %jump_count, %jump_mask, 1;
    mov.u64 %smem_base, smem_jumps;

    // Cooperative block load of jump table (80 bytes/entry) into dynamic shared memory.
    mov.u32 %copy_idx, %r_tid;
TW_LOAD_JUMPS:
    setp.lt.u32 %p_copy, %copy_idx, %jump_count;
    @!%p_copy bra TW_LOAD_JUMPS_DONE;

    mul.wide.u32 %off64, %copy_idx, 80;
    add.u64 %j_gptr, %jumps_base, %off64;
    mul.lo.u32 %smem_off32, %copy_idx, 80;
    cvt.u64.u32 %off64, %smem_off32;
    add.u64 %j_sptr, %smem_base, %off64;

    ld.global.v2.u64 {{%jx0, %jx1}}, [%j_gptr + 0];
    ld.global.v2.u64 {{%jx2, %jx3}}, [%j_gptr + 16];
    ld.global.v2.u64 {{%jy0, %jy1}}, [%j_gptr + 32];
    ld.global.v2.u64 {{%jy2, %jy3}}, [%j_gptr + 48];
    ld.global.v2.u64 {{%jd_lo, %jd_hi}}, [%j_gptr + 64];

    st.shared.v2.u64 [%j_sptr + 0], {{%jx0, %jx1}};
    st.shared.v2.u64 [%j_sptr + 16], {{%jx2, %jx3}};
    st.shared.v2.u64 [%j_sptr + 32], {{%jy0, %jy1}};
    st.shared.v2.u64 [%j_sptr + 48], {{%jy2, %jy3}};
    st.shared.v2.u64 [%j_sptr + 64], {{%jd_lo, %jd_hi}};

    add.u32 %copy_idx, %copy_idx, %r_ntid;
    bra TW_LOAD_JUMPS;

TW_LOAD_JUMPS_DONE:
    bar.sync 0;

    ld.param.u32 %num_threads, [p_num_threads];
    setp.lt.u32 %p_ok, %gid, %num_threads;
    @!%p_ok bra TW_EXIT;

    ld.param.u64 %x_lo_base, [p_x_lo];
    ld.param.u64 %x_hi_base, [p_x_hi];
    ld.param.u64 %y_lo_base, [p_y_lo];
    ld.param.u64 %y_hi_base, [p_y_hi];
    ld.param.u64 %d_lo_base, [p_d_lo];
    ld.param.u64 %d_hi_base, [p_d_hi];
    ld.param.u64 %meta_base, [p_meta];
    ld.param.u64 %pref_lo_base, [p_pref_lo];
    ld.param.u64 %pref_hi_base, [p_pref_hi];

    ld.param.u32 %batch, [p_batch_per_thread];
    ld.param.u32 %steps, [p_steps_per_dispatch];
    ld.param.u32 %check_shift, [p_check_shift];
    ld.param.u32 %audit_shift, [p_audit_shift];
    ld.param.u32 %quiet_limit, [p_quiet_limit];

    mov.u64 %zero, 0;
    mov.u64 %k_const, {K_HEX};
    mov.u64 %p0, {P0_HEX};
    mov.u64 %p1, {P1_HEX};
    mov.u64 %local_adds, 0;

    mov.u32 %step, 0;
TW_STEP_LOOP:
    setp.lt.u32 %p_step, %step, %steps;
    @!%p_step bra TW_FLUSH_ADDS;

    mov.u64 %run0, 1;
    mov.u64 %run1, 0;
    mov.u64 %run2, 0;
    mov.u64 %run3, 0;

    mov.u32 %b, 0;
TW_PASS1_LOOP:
    setp.lt.u32 %p_b, %b, %batch;
    @!%p_b bra TW_PASS1_DONE;

    mad.lo.u32 %k_idx, %b, %num_threads, %gid;
    mul.wide.u32 %off16, %k_idx, 16;
    mul.wide.u32 %off4, %k_idx, 4;

    add.u64 %ptr16, %pref_lo_base, %off16;
    st.global.v2.u64 [%ptr16], {{%run0, %run1}};
    add.u64 %ptr16, %pref_hi_base, %off16;
    st.global.v2.u64 [%ptr16], {{%run2, %run3}};

    // Hot meta_u32 layout: bits 0..10 = ahead, bit 11 = frozen, bit 12 = d_neg, bit 13 = neg_e, bits 14..31 = quiet
    add.u64 %ptr4, %meta_base, %off4;
    ld.global.u32 %meta32, [%ptr4];
    and.b32 %tmp32, %meta32, 0x800;
    setp.ne.u32 %p_frozen, %tmp32, 0;
    @%p_frozen bra TW_PASS1_NEXT;

    add.u64 %ptr16, %x_lo_base, %off16;
    ld.global.v2.u64 {{%px0, %px1}}, [%ptr16];
    add.u64 %ptr16, %x_hi_base, %off16;
    ld.global.v2.u64 {{%px2, %px3}}, [%ptr16];

    and.b32 %ahead, %meta32, 0x7FF;
    cvt.u32.u64 %j_idx, %px0;
    add.u32 %j_idx, %j_idx, %ahead;
    and.b32 %j_idx, %j_idx, %jump_mask;

    mul.lo.u32 %smem_off32, %j_idx, 80;
    cvt.u64.u32 %off64, %smem_off32;
    add.u64 %j_sptr, %smem_base, %off64;
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%j_sptr + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%j_sptr + 16];"
    );

    let px = ["%px0", "%px1", "%px2", "%px3"];
    let py = ["%py0", "%py1", "%py2", "%py3"];
    let jx = ["%jx0", "%jx1", "%jx2", "%jx3"];
    let jy = ["%jy0", "%jy1", "%jy2", "%jy3"];
    let dx = ["%dx0", "%dx1", "%dx2", "%dx3"];
    let dy = ["%dy0", "%dy1", "%dy2", "%dy3"];
    let pr = ["%pr0", "%pr1", "%pr2", "%pr3"];
    let run = ["%run0", "%run1", "%run2", "%run3"];
    let inv = ["%inv0", "%inv1", "%inv2", "%inv3"];
    let idx = ["%idx0", "%idx1", "%idx2", "%idx3"];
    let lam = ["%lam0", "%lam1", "%lam2", "%lam3"];
    let rx = ["%rx0", "%rx1", "%rx2", "%rx3"];
    let ry = ["%ry0", "%ry1", "%ry2", "%ry3"];
    let tt = ["%t0", "%t1", "%t2", "%t3"];

    emit_fe_sub(&mut out, "tw1dx", dx, jx, px);
    let _ = writeln!(
        out,
        "    or.b64 %dx_or, %dx0, %dx1;
    or.b64 %dx_or, %dx_or, %dx2;
    or.b64 %dx_or, %dx_or, %dx3;
    setp.ne.u64 %p_dx_nz, %dx_or, 0;
    @!%p_dx_nz bra TW_PASS1_NEXT;"
    );
    emit_fe_mul(&mut out, "tw1mul", run, run, dx);

    let _ = writeln!(
        out,
        "TW_PASS1_NEXT:
    add.u32 %b, %b, 1;
    bra TW_PASS1_LOOP;

TW_PASS1_DONE:"
    );
    emit_fe_inv_inline(&mut out, "twinv", inv, run);

    let _ = writeln!(
        out,
        "    mov.u32 %rev, 0;
TW_PASS2_LOOP:
    setp.lt.u32 %p_b, %rev, %batch;
    @!%p_b bra TW_PASS2_DONE;

    sub.u32 %b, %batch, 1;
    sub.u32 %b, %b, %rev;
    mad.lo.u32 %k_idx, %b, %num_threads, %gid;
    mul.wide.u32 %off16, %k_idx, 16;
    mul.wide.u32 %off4, %k_idx, 4;

    add.u64 %ptr4, %meta_base, %off4;
    ld.global.u32 %meta32, [%ptr4];
    and.b32 %tmp32, %meta32, 0x800;
    setp.ne.u32 %p_frozen, %tmp32, 0;
    @%p_frozen bra TW_PASS2_NEXT;

    add.u64 %ptr16, %x_lo_base, %off16;
    ld.global.v2.u64 {{%px0, %px1}}, [%ptr16];
    add.u64 %ptr16, %x_hi_base, %off16;
    ld.global.v2.u64 {{%px2, %px3}}, [%ptr16];
    add.u64 %ptr16, %y_lo_base, %off16;
    ld.global.v2.u64 {{%py0, %py1}}, [%ptr16];
    add.u64 %ptr16, %y_hi_base, %off16;
    ld.global.v2.u64 {{%py2, %py3}}, [%ptr16];

    and.b32 %ahead, %meta32, 0x7FF;
    cvt.u32.u64 %j_idx, %px0;
    add.u32 %j_idx, %j_idx, %ahead;
    and.b32 %j_idx, %j_idx, %jump_mask;

    mul.lo.u32 %smem_off32, %j_idx, 80;
    cvt.u64.u32 %off64, %smem_off32;
    add.u64 %j_sptr, %smem_base, %off64;
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%j_sptr + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%j_sptr + 16];"
    );

    emit_fe_sub(&mut out, "tw2dx", dx, jx, px);
    let _ = writeln!(
        out,
        "    or.b64 %dx_or, %dx0, %dx1;
    or.b64 %dx_or, %dx_or, %dx2;
    or.b64 %dx_or, %dx_or, %dx3;
    setp.ne.u64 %p_dx_nz, %dx_or, 0;
    @%p_dx_nz bra TW_DO_ADD;

    // Exceptional point (P == +/-J): freeze kangaroo and report exhausted.
    or.b32 %meta32, %meta32, 0x800;
    st.global.u32 [%ptr4], %meta32;
    {{
        .reg .u64 %ec_ptr, %eb_ptr;
        .reg .u32 %m_exh;
        ld.param.u64 %ec_ptr, [p_exh_counter];
        ld.param.u32 %m_exh, [p_max_exh];
        atom.global.add.u32 %slot, [%ec_ptr], 1;
        setp.lt.u32 %p_slot, %slot, %m_exh;
        @!%p_slot bra TW_PASS2_NEXT;
        ld.param.u64 %eb_ptr, [p_exh_out];
        mul.wide.u32 %off64, %slot, 4;
        add.u64 %eb_ptr, %eb_ptr, %off64;
        st.global.u32 [%eb_ptr], %k_idx;
    }}
    bra TW_PASS2_NEXT;

TW_DO_ADD:
    add.u64 %local_adds, %local_adds, 1;

    add.u64 %ptr16, %pref_lo_base, %off16;
    ld.global.v2.u64 {{%pr0, %pr1}}, [%ptr16];
    add.u64 %ptr16, %pref_hi_base, %off16;
    ld.global.v2.u64 {{%pr2, %pr3}}, [%ptr16];"
    );

    emit_fe_mul(&mut out, "tw2idx", idx, inv, pr);
    emit_fe_mul(&mut out, "tw2inv", inv, inv, dx);

    let _ = writeln!(
        out,
        "    ld.shared.v2.u64 {{%jy0, %jy1}}, [%j_sptr + 32];
    ld.shared.v2.u64 {{%jy2, %jy3}}, [%j_sptr + 48];
    ld.shared.v2.u64 {{%jd_lo, %jd_hi}}, [%j_sptr + 64];"
    );

    emit_fe_sub(&mut out, "tw2dy", dy, jy, py);
    emit_fe_mul(&mut out, "tw2lam", lam, dy, idx);
    emit_fe_sqr(&mut out, "tw2l2", tt, lam);
    emit_fe_sub(&mut out, "tw2rx1", tt, tt, px);
    emit_fe_sub(&mut out, "tw2rx2", rx, tt, jx);
    emit_fe_sub(&mut out, "tw2pxrx", tt, px, rx);
    emit_fe_mul(&mut out, "tw2ry1", tt, lam, tt);
    emit_fe_sub(&mut out, "tw2ry2", ry, tt, py);

    // Exact tw-v3 look-ahead check: undoes(t, j, m) = t.y.is_odd() && ((t.x.limbs[0] & jump_mask) == j)
    let _ = writeln!(
        out,
        "    and.b64 %tmp64, %ry0, 1;
    setp.ne.u64 %p_odd, %tmp64, 0;
    cvt.u32.u64 %next_j_raw, %rx0;
    and.b32 %next_j_raw, %next_j_raw, %jump_mask;
    setp.eq.u32 %p_undo, %next_j_raw, %j_idx;
    and.pred %p_undo, %p_undo, %p_odd;
    @!%p_undo bra TW_ACCEPT_STEP;

    // Look-ahead: point and distance stay unchanged; increment ahead and retry next jump.
    add.u32 %ahead, %ahead, 1;
    setp.ge.u32 %p_over, %ahead, %jump_count;
    and.b32 %meta32, %meta32, 0xFFFFF800;
    or.b32 %meta32, %meta32, %ahead;
    @!%p_over bra TW_STORE_UNDO_META;
    or.b32 %meta32, %meta32, 0x800;
    {{
        .reg .u64 %ec_ptr, %eb_ptr;
        .reg .u32 %m_exh;
        ld.param.u64 %ec_ptr, [p_exh_counter];
        ld.param.u32 %m_exh, [p_max_exh];
        atom.global.add.u32 %slot, [%ec_ptr], 1;
        setp.lt.u32 %p_slot, %slot, %m_exh;
        @!%p_slot bra TW_STORE_UNDO_META;
        ld.param.u64 %eb_ptr, [p_exh_out];
        mul.wide.u32 %off64, %slot, 4;
        add.u64 %eb_ptr, %eb_ptr, %off64;
        st.global.u32 [%eb_ptr], %k_idx;
    }}
TW_STORE_UNDO_META:
    st.global.u32 [%ptr4], %meta32;
    bra TW_PASS2_NEXT;

TW_ACCEPT_STEP:
    shr.b32 %d_neg, %meta32, 12;
    and.b32 %d_neg, %d_neg, 1;
    shr.b32 %neg_e, %meta32, 13;
    and.b32 %neg_e, %neg_e, 1;
    shr.b32 %quiet, %meta32, 14;

    add.u64 %ptr16, %d_lo_base, %off16;
    ld.global.v2.u64 {{%d0, %d1}}, [%ptr16];
    add.u64 %ptr4, %d_hi_base, %off4;
    ld.global.u32 %d2_u32, [%ptr4];
    cvt.u64.u32 %d2, %d2_u32;

    // Exact 160-bit signed distance update using OLD neg_e (before canon flip).
    {{
        .reg .u64 %s0, %s1, %s2, %dm0, %dm1, %dm2, %dbor, %jm0, %jm1, %jm2, %df0, %df1, %df2, %dor;
        .reg .u32 %sign_ge, %sign_diff;
        .reg .pred %p_same, %p_d_ge, %p_dm_nz;

        setp.eq.u32 %p_same, %d_neg, %neg_e;
        add.cc.u64  %s0, %d0, %jd_lo;
        addc.cc.u64 %s1, %d1, %jd_hi;
        addc.u64    %s2, %d2, 0;

        sub.cc.u64  %dm0, %d0, %jd_lo;
        subc.cc.u64 %dm1, %d1, %jd_hi;
        subc.cc.u64 %dm2, %d2, 0;
        subc.u64    %dbor, 0, 0;
        setp.eq.u64 %p_d_ge, %dbor, 0;

        sub.cc.u64  %jm0, %jd_lo, %d0;
        subc.cc.u64 %jm1, %jd_hi, %d1;
        subc.u64    %jm2, 0, %d2;

        selp.u64 %df0, %dm0, %jm0, %p_d_ge;
        selp.u64 %df1, %dm1, %jm1, %p_d_ge;
        selp.u64 %df2, %dm2, %jm2, %p_d_ge;

        or.b64 %dor, %dm0, %dm1;
        or.b64 %dor, %dor, %dm2;
        setp.ne.u64 %p_dm_nz, %dor, 0;
        selp.u32 %sign_ge, %d_neg, 0, %p_dm_nz;
        selp.u32 %sign_diff, %sign_ge, %neg_e, %p_d_ge;

        selp.u64 %d0, %s0, %df0, %p_same;
        selp.u64 %d1, %s1, %df1, %p_same;
        selp.u64 %d2, %s2, %df2, %p_same;
        selp.u32 %d_neg, %d_neg, %sign_diff, %p_same;
    }}

    // Canonicalize point: if ry is odd, negate ry mod p and flip neg_e.
    @!%p_odd bra TW_CANON_DONE;
    {{
        .reg .u64 %ny0, %ny1, %ny2, %ny3;
        sub.cc.u64  %ny0, %p0, %ry0;
        subc.cc.u64 %ny1, %p1, %ry1;
        subc.cc.u64 %ny2, %p1, %ry2;
        subc.u64    %ny3, %p1, %ry3;
        mov.u64 %ry0, %ny0;
        mov.u64 %ry1, %ny1;
        mov.u64 %ry2, %ny2;
        mov.u64 %ry3, %ny3;
    }}
    xor.b32 %neg_e, %neg_e, 1;
TW_CANON_DONE:

    add.u32 %tmp32, %ahead, 1;
    add.u32 %quiet, %quiet, %tmp32;
    min.u32 %quiet, %quiet, 262143;
    mov.u32 %frozen, 0;

    // Persist updated point and distance immediately.
    add.u64 %ptr16, %x_lo_base, %off16;
    st.global.v2.u64 [%ptr16], {{%rx0, %rx1}};
    add.u64 %ptr16, %x_hi_base, %off16;
    st.global.v2.u64 [%ptr16], {{%rx2, %rx3}};
    add.u64 %ptr16, %y_lo_base, %off16;
    st.global.v2.u64 [%ptr16], {{%ry0, %ry1}};
    add.u64 %ptr16, %y_hi_base, %off16;
    st.global.v2.u64 [%ptr16], {{%ry2, %ry3}};
    add.u64 %ptr16, %d_lo_base, %off16;
    st.global.v2.u64 [%ptr16], {{%d0, %d1}};
    cvt.u32.u64 %d2_u32, %d2;
    st.global.u32 [%ptr4], %d2_u32;

    // 1. Cycle checkpoint (1/256 steps for m=512): touches cold checks & anchor arrays ONLY on hit.
    shr.b64 %top_bits, %rx3, %check_shift;
    setp.eq.u64 %p_chk, %top_bits, 0;
    @!%p_chk bra TW_AFTER_CHECKPOINT;
    {{
        .reg .u64 %chk_ptr, %anc_lo_ptr, %anc_hi_ptr, %a0, %a1, %a_hi, %cmp0, %cmp1, %cmp2;
        .reg .u32 %checks, %c_minus1, %c_and;
        .reg .pred %p_has_chk, %p_eq_anc, %p_cyc, %p_not_max, %p_pow2;

        cvt.u64.u32 %tmp64, %d_neg;
        shl.b64 %tmp64, %tmp64, 63;
        or.b64 %d2_signed, %d2, %tmp64;

        mul.wide.u32 %off8, %k_idx, 8;
        ld.param.u64 %chk_ptr, [p_checks];
        add.u64 %chk_ptr, %chk_ptr, %off4;
        ld.global.u32 %checks, [%chk_ptr];

        ld.param.u64 %anc_lo_ptr, [p_anchor_lo];
        add.u64 %anc_lo_ptr, %anc_lo_ptr, %off16;
        ld.global.v2.u64 {{%a0, %a1}}, [%anc_lo_ptr];
        ld.param.u64 %anc_hi_ptr, [p_anchor_hi];
        add.u64 %anc_hi_ptr, %anc_hi_ptr, %off8;
        ld.global.u64 %a_hi, [%anc_hi_ptr];

        setp.gt.u32 %p_has_chk, %checks, 0;
        xor.b64 %cmp0, %d0, %a0;
        xor.b64 %cmp1, %d1, %a1;
        xor.b64 %cmp2, %d2_signed, %a_hi;
        or.b64 %cmp0, %cmp0, %cmp1;
        or.b64 %cmp0, %cmp0, %cmp2;
        setp.eq.u64 %p_eq_anc, %cmp0, 0;
        and.pred %p_cyc, %p_has_chk, %p_eq_anc;
        @%p_cyc bra TW_RETIRE_NOW;

        setp.lt.u32 %p_not_max, %checks, 0xFFFFFFFF;
        @%p_not_max add.u32 %checks, %checks, 1;
        st.global.u32 [%chk_ptr], %checks;
        sub.u32 %c_minus1, %checks, 1;
        and.b32 %c_and, %checks, %c_minus1;
        setp.eq.u32 %p_pow2, %c_and, 0;
        @!%p_pow2 bra TW_CHK_RESET_QUIET;
        st.global.v2.u64 [%anc_lo_ptr], {{%d0, %d1}};
        st.global.u64 [%anc_hi_ptr], %d2_signed;
    TW_CHK_RESET_QUIET:
        mov.u32 %quiet, 0;
    }}
TW_AFTER_CHECKPOINT:

    // 2. Audit & DP check (1/65536 steps for #140): touches cold audit & DP buffers ONLY on hit.
    shr.b64 %top_bits, %rx3, %audit_shift;
    setp.eq.u64 %p_aud, %top_bits, 0;
    @!%p_aud bra TW_AFTER_AUDIT;
    {{
        .reg .u64 %aud_lo_ptr, %aud_hi_ptr, %la0, %la1, %la_hi, %la2, %cmp0, %cmp1, %cmp2, %la_or;
        .reg .u64 %dp_cnt_ptr, %dp_ptr;
        .reg .u32 %dp_shift, %max_dps, %la_neg, %dp_flags;
        .reg .pred %p_eq_la, %p_dp, %p_la_nz, %p_emit;

        cvt.u64.u32 %tmp64, %d_neg;
        shl.b64 %tmp64, %tmp64, 63;
        or.b64 %d2_signed, %d2, %tmp64;

        mul.wide.u32 %off8, %k_idx, 8;
        ld.param.u64 %aud_lo_ptr, [p_audit_lo];
        add.u64 %aud_lo_ptr, %aud_lo_ptr, %off16;
        ld.global.v2.u64 {{%la0, %la1}}, [%aud_lo_ptr];
        ld.param.u64 %aud_hi_ptr, [p_audit_hi];
        add.u64 %aud_hi_ptr, %aud_hi_ptr, %off8;
        ld.global.u64 %la_hi, [%aud_hi_ptr];

        xor.b64 %cmp0, %d0, %la0;
        xor.b64 %cmp1, %d1, %la1;
        xor.b64 %cmp2, %d2_signed, %la_hi;
        or.b64 %cmp0, %cmp0, %cmp1;
        or.b64 %cmp0, %cmp0, %cmp2;
        setp.eq.u64 %p_eq_la, %cmp0, 0;
        @%p_eq_la bra TW_RETIRE_NOW;

        ld.param.u32 %dp_shift, [p_dp_shift];
        shr.b64 %top_bits, %rx3, %dp_shift;
        setp.eq.u64 %p_dp, %top_bits, 0;
        and.b64 %la2, %la_hi, 0x7FFFFFFFFFFFFFFF;
        or.b64 %la_or, %la0, %la1;
        or.b64 %la_or, %la_or, %la2;
        setp.ne.u64 %p_la_nz, %la_or, 0;
        and.pred %p_emit, %p_dp, %p_la_nz;
        @!%p_emit bra TW_SAVE_AUDIT;

        ld.param.u64 %dp_cnt_ptr, [p_dp_counter];
        ld.param.u32 %max_dps, [p_max_dps];
        atom.global.add.u32 %slot, [%dp_cnt_ptr], 1;
        setp.lt.u32 %p_slot, %slot, %max_dps;
        @!%p_slot bra TW_SAVE_AUDIT;

        shr.b64 %tmp64, %la_hi, 63;
        cvt.u32.u64 %la_neg, %tmp64;
        shl.b32 %dp_flags, %la_neg, 1;
        or.b32 %dp_flags, %dp_flags, %d_neg;

        ld.param.u64 %dp_ptr, [p_dp_out];
        mul.wide.u32 %off64, %slot, 96;
        add.u64 %dp_ptr, %dp_ptr, %off64;
        st.global.v2.u64 [%dp_ptr + 0], {{%rx0, %rx1}};
        st.global.v2.u64 [%dp_ptr + 16], {{%rx2, %rx3}};
        st.global.v2.u64 [%dp_ptr + 32], {{%d0, %d1}};
        st.global.u64 [%dp_ptr + 48], %d2;
        st.global.u64 [%dp_ptr + 56], %la0;
        st.global.u64 [%dp_ptr + 64], %la1;
        st.global.u64 [%dp_ptr + 72], %la2;
        st.global.u32 [%dp_ptr + 80], %k_idx;
        st.global.u32 [%dp_ptr + 84], %dp_flags;

    TW_SAVE_AUDIT:
        st.global.v2.u64 [%aud_lo_ptr], {{%d0, %d1}};
        st.global.u64 [%aud_hi_ptr], %d2_signed;
    }}
TW_AFTER_AUDIT:

    // 3. Distance bound (mag >= 2^(max_distance_bits - 1)) and quiet cycle escape.
    {{
        .reg .u64 %lim0, %lim1, %lim2, %chk_d0, %chk_d1, %chk_d2, %chk_bor;
        ld.param.u64 %lim0, [p_dist_lim0];
        ld.param.u64 %lim1, [p_dist_lim1];
        ld.param.u64 %lim2, [p_dist_lim2];
        sub.cc.u64  %chk_d0, %d0, %lim0;
        subc.cc.u64 %chk_d1, %d1, %lim1;
        subc.cc.u64 %chk_d2, %d2, %lim2;
        subc.u64    %chk_bor, 0, 0;
        setp.eq.u64 %p_dist_over, %chk_bor, 0;
    }}
    setp.gt.u32 %p_quiet_over, %quiet, %quiet_limit;
    or.pred %p_retire, %p_dist_over, %p_quiet_over;
    @!%p_retire bra TW_PACK_AND_STORE_META;

TW_RETIRE_NOW:
    mov.u32 %frozen, 1;
    {{
        .reg .u64 %ec_ptr, %eb_ptr;
        .reg .u32 %m_exh;
        ld.param.u64 %ec_ptr, [p_exh_counter];
        ld.param.u32 %m_exh, [p_max_exh];
        atom.global.add.u32 %slot, [%ec_ptr], 1;
        setp.lt.u32 %p_slot, %slot, %m_exh;
        @!%p_slot bra TW_PACK_AND_STORE_META;
        ld.param.u64 %eb_ptr, [p_exh_out];
        mul.wide.u32 %off64, %slot, 4;
        add.u64 %eb_ptr, %eb_ptr, %off64;
        st.global.u32 [%eb_ptr], %k_idx;
    }}

TW_PACK_AND_STORE_META:
    // ahead is already 0 on accepted step; pack frozen(11) | d_neg(12) | neg_e(13) | quiet(14..31).
    shl.b32 %meta32, %frozen, 11;
    shl.b32 %tmp32, %d_neg, 12;
    or.b32 %meta32, %meta32, %tmp32;
    shl.b32 %tmp32, %neg_e, 13;
    or.b32 %meta32, %meta32, %tmp32;
    shl.b32 %tmp32, %quiet, 14;
    or.b32 %meta32, %meta32, %tmp32;

    add.u64 %ptr4, %meta_base, %off4;
    st.global.u32 [%ptr4], %meta32;

TW_PASS2_NEXT:
    add.u32 %rev, %rev, 1;
    bra TW_PASS2_LOOP;

TW_PASS2_DONE:
    add.u32 %step, %step, 1;
    bra TW_STEP_LOOP;

TW_FLUSH_ADDS:
    {{
        .reg .u64 %aptr;
        ld.param.u64 %aptr, [p_adds_out];
        atom.global.add.u64 %tmp64, [%aptr], %local_adds;
    }}
TW_EXIT:
    ret;
}}

// Single-DMA scatter kernel for batched kangaroo reseeding (96 bytes/record):
// +0..32: x[4], +32..64: y[4], +64..80: d_lo[2], +80: d_hi(u32), +84: meta(u32), +88: k_idx(u32), +92: pad(u32)
.visible .entry tw_v3_scatter_reseed(
    .param .u64 p_records,
    .param .u32 p_count,
    .param .u64 p_x_lo,
    .param .u64 p_x_hi,
    .param .u64 p_y_lo,
    .param .u64 p_y_hi,
    .param .u64 p_d_lo,
    .param .u64 p_d_hi,
    .param .u64 p_meta,
    .param .u64 p_checks,
    .param .u64 p_anchor_lo,
    .param .u64 p_anchor_hi,
    .param .u64 p_audit_lo,
    .param .u64 p_audit_hi
)
{{
    .reg .u32 %r_tid, %r_ntid, %r_ctaid, %gid, %count, %k_idx, %d_hi, %meta32, %z32;
    .reg .u64 %rec_ptr, %off96, %off16, %off8, %off4, %dst, %a, %b, %z64;
    .reg .pred %p_ok;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;
    ld.param.u32 %count, [p_count];
    setp.lt.u32 %p_ok, %gid, %count;
    @!%p_ok bra TW_SCATTER_DONE;

    ld.param.u64 %rec_ptr, [p_records];
    mul.wide.u32 %off96, %gid, 96;
    add.u64 %rec_ptr, %rec_ptr, %off96;

    ld.global.u32 %k_idx, [%rec_ptr + 88];
    mul.wide.u32 %off16, %k_idx, 16;
    mul.wide.u32 %off8, %k_idx, 8;
    mul.wide.u32 %off4, %k_idx, 4;

    mov.u32 %z32, 0;
    mov.u64 %z64, 0;

    ld.global.v2.u64 {{%a, %b}}, [%rec_ptr + 0];
    ld.param.u64 %dst, [p_x_lo]; add.u64 %dst, %dst, %off16;
    st.global.v2.u64 [%dst], {{%a, %b}};

    ld.global.v2.u64 {{%a, %b}}, [%rec_ptr + 16];
    ld.param.u64 %dst, [p_x_hi]; add.u64 %dst, %dst, %off16;
    st.global.v2.u64 [%dst], {{%a, %b}};

    ld.global.v2.u64 {{%a, %b}}, [%rec_ptr + 32];
    ld.param.u64 %dst, [p_y_lo]; add.u64 %dst, %dst, %off16;
    st.global.v2.u64 [%dst], {{%a, %b}};

    ld.global.v2.u64 {{%a, %b}}, [%rec_ptr + 48];
    ld.param.u64 %dst, [p_y_hi]; add.u64 %dst, %dst, %off16;
    st.global.v2.u64 [%dst], {{%a, %b}};

    ld.global.v2.u64 {{%a, %b}}, [%rec_ptr + 64];
    ld.param.u64 %dst, [p_d_lo]; add.u64 %dst, %dst, %off16;
    st.global.v2.u64 [%dst], {{%a, %b}};

    ld.global.u32 %d_hi, [%rec_ptr + 80];
    ld.param.u64 %dst, [p_d_hi]; add.u64 %dst, %dst, %off4;
    st.global.u32 [%dst], %d_hi;

    ld.global.u32 %meta32, [%rec_ptr + 84];
    ld.param.u64 %dst, [p_meta]; add.u64 %dst, %dst, %off4;
    st.global.u32 [%dst], %meta32;

    ld.param.u64 %dst, [p_checks]; add.u64 %dst, %dst, %off4;
    st.global.u32 [%dst], %z32;

    ld.param.u64 %dst, [p_anchor_lo]; add.u64 %dst, %dst, %off16;
    st.global.v2.u64 [%dst], {{%z64, %z64}};
    ld.param.u64 %dst, [p_anchor_hi]; add.u64 %dst, %dst, %off8;
    st.global.u64 [%dst], %z64;

    ld.param.u64 %dst, [p_audit_lo]; add.u64 %dst, %dst, %off16;
    st.global.v2.u64 [%dst], {{%z64, %z64}};
    ld.param.u64 %dst, [p_audit_hi]; add.u64 %dst, %dst, %off8;
    st.global.u64 [%dst], %z64;

TW_SCATTER_DONE:
    ret;
}}
"
    );

    out
}
