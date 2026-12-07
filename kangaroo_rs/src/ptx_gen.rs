//! Deterministic Ada Lovelace (`sm_89`) inline PTX generator for secp256k1 Kangaroo.
//! Eliminates all PTX multi-return `.func` CALL.REL.NOINC + IMAD.MOV.U32 register-shuffle overhead
//! by emitting `fe_sub`, `fe_mul`, and 10-mul symmetric `fe_sqr` 100% inline directly into the kernel.

use std::fmt::Write;

pub(crate) const P0_HEX: &str = "0xFFFFFFFEFFFFFC2F";
pub(crate) const P1_HEX: &str = "0xFFFFFFFFFFFFFFFF";
pub(crate) const K_HEX: &str = "0x00000001000003D1";
// 2^(-62*k) mod p for k = 9, 10, 11, 12 Bernstein-Yang SafeGCD warp early-exit
const INV_2_558_0: &str = "0x54cca9fbfb8b2617";
const INV_2_558_1: &str = "0x84f43014a31ed908";
const INV_2_558_2: &str = "0xf5127dc51882581b";
const INV_2_558_3: &str = "0xf35b888f02a4d708";

const INV_2_620_0: &str = "0x13d0c0528b6e1308";
const INV_2_620_1: &str = "0xd449f7146209606e";
const INV_2_620_2: &str = "0xcd6e223c0a935c23";
const INV_2_620_3: &str = "0x010d51154f60359f";

const INV_2_682_0: &str = "0x5127dc5124465bdc";
const INV_2_682_1: &str = "0x35b888f02a4d708f";
const INV_2_682_2: &str = "0x043544553d80d67f";
const INV_2_682_3: &str = "0x63df245f28a93220";

const INV_2_744_0: &str = "0xd6e223bfb1017899";
const INV_2_744_1: &str = "0x10d51154f60359fc";
const INV_2_744_2: &str = "0x8f7c917ca2a4c880";
const INV_2_744_3: &str = "0xf83445f105208471";

/// Emits branchless `r = (a - b) mod p` inline using 10 PTX instructions (zero CALL/MOV).
pub(crate) fn emit_fe_sub(out: &mut String, id: &str, r: [&str; 4], a: [&str; 4], b: [&str; 4]) {
    let _ = writeln!(
        out,
        "    {{ .reg .u64 %brw_{id}, %mk_{id};
      sub.cc.u64  {r0}, {a0}, {b0};
      subc.cc.u64 {r1}, {a1}, {b1};
      subc.cc.u64 {r2}, {a2}, {b2};
      subc.cc.u64 {r3}, {a3}, {b3};
      subc.u64    %brw_{id}, %zero, %zero;
      and.b64     %mk_{id}, %brw_{id}, %k_const;
      sub.cc.u64  {r0}, {r0}, %mk_{id};
      subc.cc.u64 {r1}, {r1}, %zero;
      subc.cc.u64 {r2}, {r2}, %zero;
      subc.u64    {r3}, {r3}, %zero;
    }}",
        id = id,
        r0 = r[0],
        r1 = r[1],
        r2 = r[2],
        r3 = r[3],
        a0 = a[0],
        a1 = a[1],
        a2 = a[2],
        a3 = a[3],
        b0 = b[0],
        b1 = b[1],
        b2 = b[2],
        b3 = b[3],
    );
}

/// Emits inline 512->256 secp256k1 modular reduction from `%t0..%t7` into `r[0..4]`.
fn emit_reduce512(out: &mut String, id: &str, r: [&str; 4], t: [&str; 8]) {
    let _ = writeln!(
        out,
        "      .reg .u64 %ch_{id}, %pl_{id}, %ph_{id}, %rc2_{id}, %c2k_{id};
      .reg .u64 %s0_{id}, %s1_{id}, %s2_{id}, %s3_{id}, %brw_{id};
      .reg .pred %ge_{id};
      mad.lo.cc.u64   {r0}, {t4}, %k_const, {t0};
      madc.lo.cc.u64  {r1}, {t5}, %k_const, {t1};
      madc.lo.cc.u64  {r2}, {t6}, %k_const, {t2};
      madc.lo.cc.u64  {r3}, {t7}, %k_const, {t3};
      addc.u64        %ch_{id}, %zero, %zero;
      mad.hi.cc.u64   {r1}, {t4}, %k_const, {r1};
      madc.hi.cc.u64  {r2}, {t5}, %k_const, {r2};
      madc.hi.cc.u64  {r3}, {t6}, %k_const, {r3};
      madc.hi.u64     %ch_{id}, {t7}, %k_const, %ch_{id};
      mul.lo.u64      %pl_{id}, %ch_{id}, %k_const;
      mul.hi.u64      %ph_{id}, %ch_{id}, %k_const;
      add.cc.u64      {r0}, {r0}, %pl_{id};
      addc.cc.u64     {r1}, {r1}, %ph_{id};
      addc.cc.u64     {r2}, {r2}, %zero;
      addc.cc.u64     {r3}, {r3}, %zero;
      addc.u64        %rc2_{id}, %zero, %zero;
      mul.lo.u64      %c2k_{id}, %rc2_{id}, %k_const;
      add.cc.u64      {r0}, {r0}, %c2k_{id};
      addc.cc.u64     {r1}, {r1}, %zero;
      addc.cc.u64     {r2}, {r2}, %zero;
      addc.u64        {r3}, {r3}, %zero;
      sub.cc.u64      %s0_{id}, {r0}, %p0;
      subc.cc.u64     %s1_{id}, {r1}, %p1;
      subc.cc.u64     %s2_{id}, {r2}, %p1;
      subc.cc.u64     %s3_{id}, {r3}, %p1;
      subc.u64        %brw_{id}, %zero, %zero;
      setp.eq.u64     %ge_{id}, %brw_{id}, 0;
      selp.u64        {r0}, %s0_{id}, {r0}, %ge_{id};
      selp.u64        {r1}, %s1_{id}, {r1}, %ge_{id};
      selp.u64        {r2}, %s2_{id}, {r2}, %ge_{id};
      selp.u64        {r3}, %s3_{id}, {r3}, %ge_{id};",
        id = id,
        r0 = r[0],
        r1 = r[1],
        r2 = r[2],
        r3 = r[3],
        t0 = t[0],
        t1 = t[1],
        t2 = t[2],
        t3 = t[3],
        t4 = t[4],
        t5 = t[5],
        t6 = t[6],
        t7 = t[7],
    );
}

/// Emits 100% inline 256x256 -> 256 mod p multiplication (safe when `r` aliases `a` or `b`).
pub(crate) fn emit_fe_mul(out: &mut String, id: &str, r: [&str; 4], a: [&str; 4], b: [&str; 4]) {
    let t = [
        format!("%t0_{id}"),
        format!("%t1_{id}"),
        format!("%t2_{id}"),
        format!("%t3_{id}"),
        format!("%t4_{id}"),
        format!("%t5_{id}"),
        format!("%t6_{id}"),
        format!("%t7_{id}"),
    ];
    let _ = writeln!(
        out,
        "    {{ .reg .u64 {t0}, {t1}, {t2}, {t3}, {t4}, {t5}, {t6}, {t7};
      mul.lo.u64      {t0}, {a0}, {b0};
      mul.hi.u64      {t1}, {a0}, {b0};
      mad.lo.cc.u64   {t1}, {a0}, {b1}, {t1};
      madc.hi.u64     {t2}, {a0}, {b1}, %zero;
      mad.lo.cc.u64   {t2}, {a0}, {b2}, {t2};
      madc.hi.u64     {t3}, {a0}, {b2}, %zero;
      mad.lo.cc.u64   {t3}, {a0}, {b3}, {t3};
      madc.hi.u64     {t4}, {a0}, {b3}, %zero;

      mad.lo.cc.u64   {t1}, {a1}, {b0}, {t1};
      madc.lo.cc.u64  {t2}, {a1}, {b1}, {t2};
      madc.lo.cc.u64  {t3}, {a1}, {b2}, {t3};
      madc.lo.cc.u64  {t4}, {a1}, {b3}, {t4};
      addc.u64        {t5}, %zero, %zero;
      mad.hi.cc.u64   {t2}, {a1}, {b0}, {t2};
      madc.hi.cc.u64  {t3}, {a1}, {b1}, {t3};
      madc.hi.cc.u64  {t4}, {a1}, {b2}, {t4};
      madc.hi.u64     {t5}, {a1}, {b3}, {t5};

      mad.lo.cc.u64   {t2}, {a2}, {b0}, {t2};
      madc.lo.cc.u64  {t3}, {a2}, {b1}, {t3};
      madc.lo.cc.u64  {t4}, {a2}, {b2}, {t4};
      madc.lo.cc.u64  {t5}, {a2}, {b3}, {t5};
      addc.u64        {t6}, %zero, %zero;
      mad.hi.cc.u64   {t3}, {a2}, {b0}, {t3};
      madc.hi.cc.u64  {t4}, {a2}, {b1}, {t4};
      madc.hi.cc.u64  {t5}, {a2}, {b2}, {t5};
      madc.hi.u64     {t6}, {a2}, {b3}, {t6};

      mad.lo.cc.u64   {t3}, {a3}, {b0}, {t3};
      madc.lo.cc.u64  {t4}, {a3}, {b1}, {t4};
      madc.lo.cc.u64  {t5}, {a3}, {b2}, {t5};
      madc.lo.cc.u64  {t6}, {a3}, {b3}, {t6};
      addc.u64        {t7}, %zero, %zero;
      mad.hi.cc.u64   {t4}, {a3}, {b0}, {t4};
      madc.hi.cc.u64  {t5}, {a3}, {b1}, {t5};
      madc.hi.cc.u64  {t6}, {a3}, {b2}, {t6};
      madc.hi.u64     {t7}, {a3}, {b3}, {t7};",
        t0 = t[0],
        t1 = t[1],
        t2 = t[2],
        t3 = t[3],
        t4 = t[4],
        t5 = t[5],
        t6 = t[6],
        t7 = t[7],
        a0 = a[0],
        a1 = a[1],
        a2 = a[2],
        a3 = a[3],
        b0 = b[0],
        b1 = b[1],
        b2 = b[2],
        b3 = b[3],
    );
    let t_refs = [
        t[0].as_str(),
        t[1].as_str(),
        t[2].as_str(),
        t[3].as_str(),
        t[4].as_str(),
        t[5].as_str(),
        t[6].as_str(),
        t[7].as_str(),
    ];
    emit_reduce512(out, id, r, t_refs);
    let _ = writeln!(out, "    }}");
}

/// Emits 100% inline 10-mul symmetric squaring (safe when `r` aliases `a`).
pub(crate) fn emit_fe_sqr(out: &mut String, id: &str, r: [&str; 4], a: [&str; 4]) {
    let t = [
        format!("%t0_{id}"),
        format!("%t1_{id}"),
        format!("%t2_{id}"),
        format!("%t3_{id}"),
        format!("%t4_{id}"),
        format!("%t5_{id}"),
        format!("%t6_{id}"),
        format!("%t7_{id}"),
    ];
    let _ = writeln!(
        out,
        "    {{ .reg .u64 %c1_{id}, %c2_{id}, %c3_{id}, %c4_{id}, %c5_{id}, %c6_{id}, %c7_{id};
      .reg .u64 {t0}, {t1}, {t2}, {t3}, {t4}, {t5}, {t6}, {t7};
      mul.lo.u64      %c1_{id}, {a0}, {a1};
      mul.hi.u64      %c2_{id}, {a0}, {a1};
      mad.lo.cc.u64   %c2_{id}, {a0}, {a2}, %c2_{id};
      madc.hi.u64     %c3_{id}, {a0}, {a2}, %zero;
      mad.lo.cc.u64   %c3_{id}, {a0}, {a3}, %c3_{id};
      madc.hi.u64     %c4_{id}, {a0}, {a3}, %zero;

      mad.lo.cc.u64   %c3_{id}, {a1}, {a2}, %c3_{id};
      madc.lo.cc.u64  %c4_{id}, {a1}, {a3}, %c4_{id};
      addc.u64        %c5_{id}, %zero, %zero;
      mad.hi.cc.u64   %c4_{id}, {a1}, {a2}, %c4_{id};
      madc.hi.u64     %c5_{id}, {a1}, {a3}, %c5_{id};

      mad.lo.cc.u64   %c5_{id}, {a2}, {a3}, %c5_{id};
      madc.hi.u64     %c6_{id}, {a2}, {a3}, %zero;

      add.cc.u64      %c1_{id}, %c1_{id}, %c1_{id};
      addc.cc.u64     %c2_{id}, %c2_{id}, %c2_{id};
      addc.cc.u64     %c3_{id}, %c3_{id}, %c3_{id};
      addc.cc.u64     %c4_{id}, %c4_{id}, %c4_{id};
      addc.cc.u64     %c5_{id}, %c5_{id}, %c5_{id};
      addc.cc.u64     %c6_{id}, %c6_{id}, %c6_{id};
      addc.u64        %c7_{id}, %zero, %zero;

      mul.lo.u64      {t0}, {a0}, {a0};
      mad.hi.cc.u64   {t1}, {a0}, {a0}, %c1_{id};
      madc.lo.cc.u64  {t2}, {a1}, {a1}, %c2_{id};
      madc.hi.cc.u64  {t3}, {a1}, {a1}, %c3_{id};
      madc.lo.cc.u64  {t4}, {a2}, {a2}, %c4_{id};
      madc.hi.cc.u64  {t5}, {a2}, {a2}, %c5_{id};
      madc.lo.cc.u64  {t6}, {a3}, {a3}, %c6_{id};
      madc.hi.u64     {t7}, {a3}, {a3}, %c7_{id};",
        id = id,
        t0 = t[0],
        t1 = t[1],
        t2 = t[2],
        t3 = t[3],
        t4 = t[4],
        t5 = t[5],
        t6 = t[6],
        t7 = t[7],
        a0 = a[0],
        a1 = a[1],
        a2 = a[2],
        a3 = a[3],
    );
    let t_refs = [
        t[0].as_str(),
        t[1].as_str(),
        t[2].as_str(),
        t[3].as_str(),
        t[4].as_str(),
        t[5].as_str(),
        t[6].as_str(),
        t[7].as_str(),
    ];
    emit_reduce512(out, id, r, t_refs);
    let _ = writeln!(out, "    }}");
}

/// Emits inline signed 5-limb linear combination: out[0..5] = (u * f[0..5] + v * g[0..5]) >> 62
fn emit_lin_comb_shift62(
    out: &mut String,
    id: &str,
    dst: [&str; 5],
    u_reg: &str,
    f: [&str; 5],
    v_reg: &str,
    g: [&str; 5],
) {
    let _ = writeln!(
        out,
        "      {{
        .reg .u64 %ua_{id}, %va_{id};
        .reg .u64 %fa0_{id}, %fa1_{id}, %fa2_{id}, %fa3_{id}, %fa4_{id};
        .reg .u64 %ga0_{id}, %ga1_{id}, %ga2_{id}, %ga3_{id}, %ga4_{id};
        .reg .u64 %nf0_{id}, %nf1_{id}, %nf2_{id}, %nf3_{id}, %nf4_{id};
        .reg .u64 %ng0_{id}, %ng1_{id}, %ng2_{id}, %ng3_{id}, %ng4_{id};
        .reg .u64 %p0_{id}, %p1_{id}, %p2_{id}, %p3_{id}, %p4_{id}, %p5_{id};
        .reg .u64 %q0_{id}, %q1_{id}, %q2_{id}, %q3_{id}, %q4_{id}, %q5_{id};
        .reg .u64 %np0_{id}, %np1_{id}, %np2_{id}, %np3_{id}, %np4_{id}, %np5_{id};
        .reg .u64 %nq0_{id}, %nq1_{id}, %nq2_{id}, %nq3_{id}, %nq4_{id}, %nq5_{id};
        .reg .u64 %s0_{id}, %s1_{id}, %s2_{id}, %s3_{id}, %s4_{id}, %s5_{id};
        .reg .u64 %sh1_{id}, %sh2_{id};
        .reg .pred %un_{id}, %vn_{id}, %fn_{id}, %gn_{id}, %p1n_{id}, %p2n_{id};

        setp.lt.s64 %un_{id}, {u}, 0;
        abs.s64 %ua_{id}, {u};
        setp.lt.s64 %fn_{id}, {f4}, 0;
        sub.cc.u64  %nf0_{id}, %zero, {f0};
        subc.cc.u64 %nf1_{id}, %zero, {f1};
        subc.cc.u64 %nf2_{id}, %zero, {f2};
        subc.cc.u64 %nf3_{id}, %zero, {f3};
        subc.u64    %nf4_{id}, %zero, {f4};
        selp.u64 %fa0_{id}, %nf0_{id}, {f0}, %fn_{id};
        selp.u64 %fa1_{id}, %nf1_{id}, {f1}, %fn_{id};
        selp.u64 %fa2_{id}, %nf2_{id}, {f2}, %fn_{id};
        selp.u64 %fa3_{id}, %nf3_{id}, {f3}, %fn_{id};
        selp.u64 %fa4_{id}, %nf4_{id}, {f4}, %fn_{id};
        xor.pred %p1n_{id}, %un_{id}, %fn_{id};

        setp.lt.s64 %vn_{id}, {v}, 0;
        abs.s64 %va_{id}, {v};
        setp.lt.s64 %gn_{id}, {g4}, 0;
        sub.cc.u64  %ng0_{id}, %zero, {g0};
        subc.cc.u64 %ng1_{id}, %zero, {g1};
        subc.cc.u64 %ng2_{id}, %zero, {g2};
        subc.cc.u64 %ng3_{id}, %zero, {g3};
        subc.u64    %ng4_{id}, %zero, {g4};
        selp.u64 %ga0_{id}, %ng0_{id}, {g0}, %gn_{id};
        selp.u64 %ga1_{id}, %ng1_{id}, {g1}, %gn_{id};
        selp.u64 %ga2_{id}, %ng2_{id}, {g2}, %gn_{id};
        selp.u64 %ga3_{id}, %ng3_{id}, {g3}, %gn_{id};
        selp.u64 %ga4_{id}, %ng4_{id}, {g4}, %gn_{id};
        xor.pred %p2n_{id}, %vn_{id}, %gn_{id};

        // p = |u| * |f| (6 limbs)
        mul.lo.u64    %p0_{id}, %ua_{id}, %fa0_{id};
        mul.hi.u64    %p1_{id}, %ua_{id}, %fa0_{id};
        mad.lo.cc.u64 %p1_{id}, %ua_{id}, %fa1_{id}, %p1_{id};
        madc.hi.u64   %p2_{id}, %ua_{id}, %fa1_{id}, %zero;
        mad.lo.cc.u64 %p2_{id}, %ua_{id}, %fa2_{id}, %p2_{id};
        madc.hi.u64   %p3_{id}, %ua_{id}, %fa2_{id}, %zero;
        mad.lo.cc.u64 %p3_{id}, %ua_{id}, %fa3_{id}, %p3_{id};
        madc.hi.u64   %p4_{id}, %ua_{id}, %fa3_{id}, %zero;
        mad.lo.cc.u64 %p4_{id}, %ua_{id}, %fa4_{id}, %p4_{id};
        madc.hi.u64   %p5_{id}, %ua_{id}, %fa4_{id}, %zero;

        // q = |v| * |g| (6 limbs)
        mul.lo.u64    %q0_{id}, %va_{id}, %ga0_{id};
        mul.hi.u64    %q1_{id}, %va_{id}, %ga0_{id};
        mad.lo.cc.u64 %q1_{id}, %va_{id}, %ga1_{id}, %q1_{id};
        madc.hi.u64   %q2_{id}, %va_{id}, %ga1_{id}, %zero;
        mad.lo.cc.u64 %q2_{id}, %va_{id}, %ga2_{id}, %q2_{id};
        madc.hi.u64   %q3_{id}, %va_{id}, %ga2_{id}, %zero;
        mad.lo.cc.u64 %q3_{id}, %va_{id}, %ga3_{id}, %q3_{id};
        madc.hi.u64   %q4_{id}, %va_{id}, %ga3_{id}, %zero;
        mad.lo.cc.u64 %q4_{id}, %va_{id}, %ga4_{id}, %q4_{id};
        madc.hi.u64   %q5_{id}, %va_{id}, %ga4_{id}, %zero;

        // Apply signs via 6-limb two's complement
        sub.cc.u64  %np0_{id}, %zero, %p0_{id};
        subc.cc.u64 %np1_{id}, %zero, %p1_{id};
        subc.cc.u64 %np2_{id}, %zero, %p2_{id};
        subc.cc.u64 %np3_{id}, %zero, %p3_{id};
        subc.cc.u64 %np4_{id}, %zero, %p4_{id};
        subc.u64    %np5_{id}, %zero, %p5_{id};
        selp.u64 %p0_{id}, %np0_{id}, %p0_{id}, %p1n_{id};
        selp.u64 %p1_{id}, %np1_{id}, %p1_{id}, %p1n_{id};
        selp.u64 %p2_{id}, %np2_{id}, %p2_{id}, %p1n_{id};
        selp.u64 %p3_{id}, %np3_{id}, %p3_{id}, %p1n_{id};
        selp.u64 %p4_{id}, %np4_{id}, %p4_{id}, %p1n_{id};
        selp.u64 %p5_{id}, %np5_{id}, %p5_{id}, %p1n_{id};

        sub.cc.u64  %nq0_{id}, %zero, %q0_{id};
        subc.cc.u64 %nq1_{id}, %zero, %q1_{id};
        subc.cc.u64 %nq2_{id}, %zero, %q2_{id};
        subc.cc.u64 %nq3_{id}, %zero, %q3_{id};
        subc.cc.u64 %nq4_{id}, %zero, %q4_{id};
        subc.u64    %nq5_{id}, %zero, %q5_{id};
        selp.u64 %q0_{id}, %nq0_{id}, %q0_{id}, %p2n_{id};
        selp.u64 %q1_{id}, %nq1_{id}, %q1_{id}, %p2n_{id};
        selp.u64 %q2_{id}, %nq2_{id}, %q2_{id}, %p2n_{id};
        selp.u64 %q3_{id}, %nq3_{id}, %q3_{id}, %p2n_{id};
        selp.u64 %q4_{id}, %nq4_{id}, %q4_{id}, %p2n_{id};
        selp.u64 %q5_{id}, %nq5_{id}, %q5_{id}, %p2n_{id};

        add.cc.u64  %s0_{id}, %p0_{id}, %q0_{id};
        addc.cc.u64 %s1_{id}, %p1_{id}, %q1_{id};
        addc.cc.u64 %s2_{id}, %p2_{id}, %q2_{id};
        addc.cc.u64 %s3_{id}, %p3_{id}, %q3_{id};
        addc.cc.u64 %s4_{id}, %p4_{id}, %q4_{id};
        addc.u64    %s5_{id}, %p5_{id}, %q5_{id};

        // Arithmetic right shift by 62 bits -> 5 signed limbs
        shr.b64 %sh1_{id}, %s0_{id}, 62; shl.b64 %sh2_{id}, %s1_{id}, 2; or.b64 {d0}, %sh1_{id}, %sh2_{id};
        shr.b64 %sh1_{id}, %s1_{id}, 62; shl.b64 %sh2_{id}, %s2_{id}, 2; or.b64 {d1}, %sh1_{id}, %sh2_{id};
        shr.b64 %sh1_{id}, %s2_{id}, 62; shl.b64 %sh2_{id}, %s3_{id}, 2; or.b64 {d2}, %sh1_{id}, %sh2_{id};
        shr.b64 %sh1_{id}, %s3_{id}, 62; shl.b64 %sh2_{id}, %s4_{id}, 2; or.b64 {d3}, %sh1_{id}, %sh2_{id};
        shr.b64 %sh1_{id}, %s4_{id}, 62; shl.b64 %sh2_{id}, %s5_{id}, 2; or.b64 {d4}, %sh1_{id}, %sh2_{id};
      }}",
        id = id,
        u = u_reg,
        v = v_reg,
        f0 = f[0],
        f1 = f[1],
        f2 = f[2],
        f3 = f[3],
        f4 = f[4],
        g0 = g[0],
        g1 = g[1],
        g2 = g[2],
        g3 = g[3],
        g4 = g[4],
        d0 = dst[0],
        d1 = dst[1],
        d2 = dst[2],
        d3 = dst[3],
        d4 = dst[4],
    );
}

/// Emits inline modular linear combination: dst[0..4] = (u * d[0..4] + v * e[0..4]) mod p
fn emit_lin_comb_mod_p(
    out: &mut String,
    id: &str,
    dst: [&str; 4],
    u_reg: &str,
    d: [&str; 4],
    v_reg: &str,
    e: [&str; 4],
) {
    let _ = writeln!(
        out,
        "      {{
        .reg .u64 %ua_{id}, %va_{id};
        .reg .u64 %da0_{id}, %da1_{id}, %da2_{id}, %da3_{id};
        .reg .u64 %ea0_{id}, %ea1_{id}, %ea2_{id}, %ea3_{id};
        .reg .u64 %nd0_{id}, %nd1_{id}, %nd2_{id}, %nd3_{id};
        .reg .u64 %ne0_{id}, %ne1_{id}, %ne2_{id}, %ne3_{id};
        .reg .u64 %t0_{id}, %t1_{id}, %t2_{id}, %t3_{id}, %t4_{id};
        .reg .u64 %pl_{id}, %ph_{id}, %c2_{id}, %c2k_{id};
        .reg .u64 %s0_{id}, %s1_{id}, %s2_{id}, %s3_{id}, %brw_{id}, %or_{id};
        .reg .pred %un_{id}, %vn_{id}, %dnz_{id}, %enz_{id}, %fd_{id}, %fe_{id}, %ge_{id};

        // If u < 0 and d != 0, replace (u, d) with (|u|, p - d)
        setp.lt.s64 %un_{id}, {u}, 0;
        abs.s64 %ua_{id}, {u};
        or.b64 %or_{id}, {d0}, {d1}; or.b64 %or_{id}, %or_{id}, {d2}; or.b64 %or_{id}, %or_{id}, {d3};
        setp.ne.u64 %dnz_{id}, %or_{id}, 0;
        and.pred %fd_{id}, %un_{id}, %dnz_{id};
        sub.cc.u64  %nd0_{id}, %p0, {d0};
        subc.cc.u64 %nd1_{id}, %p1, {d1};
        subc.cc.u64 %nd2_{id}, %p1, {d2};
        subc.u64    %nd3_{id}, %p1, {d3};
        selp.u64 %da0_{id}, %nd0_{id}, {d0}, %fd_{id};
        selp.u64 %da1_{id}, %nd1_{id}, {d1}, %fd_{id};
        selp.u64 %da2_{id}, %nd2_{id}, {d2}, %fd_{id};
        selp.u64 %da3_{id}, %nd3_{id}, {d3}, %fd_{id};

        // If v < 0 and e != 0, replace (v, e) with (|v|, p - e)
        setp.lt.s64 %vn_{id}, {v}, 0;
        abs.s64 %va_{id}, {v};
        or.b64 %or_{id}, {e0}, {e1}; or.b64 %or_{id}, %or_{id}, {e2}; or.b64 %or_{id}, %or_{id}, {e3};
        setp.ne.u64 %enz_{id}, %or_{id}, 0;
        and.pred %fe_{id}, %vn_{id}, %enz_{id};
        sub.cc.u64  %ne0_{id}, %p0, {e0};
        subc.cc.u64 %ne1_{id}, %p1, {e1};
        subc.cc.u64 %ne2_{id}, %p1, {e2};
        subc.u64    %ne3_{id}, %p1, {e3};
        selp.u64 %ea0_{id}, %ne0_{id}, {e0}, %fe_{id};
        selp.u64 %ea1_{id}, %ne1_{id}, {e1}, %fe_{id};
        selp.u64 %ea2_{id}, %ne2_{id}, {e2}, %fe_{id};
        selp.u64 %ea3_{id}, %ne3_{id}, {e3}, %fe_{id};

        // Unsigned 5-limb sum: |u|*da + |v|*ea < 2^319
        mul.lo.u64    %t0_{id}, %ua_{id}, %da0_{id};
        mul.hi.u64    %t1_{id}, %ua_{id}, %da0_{id};
        mad.lo.cc.u64 %t1_{id}, %ua_{id}, %da1_{id}, %t1_{id};
        madc.hi.u64   %t2_{id}, %ua_{id}, %da1_{id}, %zero;
        mad.lo.cc.u64 %t2_{id}, %ua_{id}, %da2_{id}, %t2_{id};
        madc.hi.u64   %t3_{id}, %ua_{id}, %da2_{id}, %zero;
        mad.lo.cc.u64 %t3_{id}, %ua_{id}, %da3_{id}, %t3_{id};
        madc.hi.u64   %t4_{id}, %ua_{id}, %da3_{id}, %zero;

        mad.lo.cc.u64  %t0_{id}, %va_{id}, %ea0_{id}, %t0_{id};
        madc.lo.cc.u64 %t1_{id}, %va_{id}, %ea1_{id}, %t1_{id};
        madc.lo.cc.u64 %t2_{id}, %va_{id}, %ea2_{id}, %t2_{id};
        madc.lo.cc.u64 %t3_{id}, %va_{id}, %ea3_{id}, %t3_{id};
        addc.u64       %t4_{id}, %t4_{id}, %zero;
        mad.hi.cc.u64  %t1_{id}, %va_{id}, %ea0_{id}, %t1_{id};
        madc.hi.cc.u64 %t2_{id}, %va_{id}, %ea1_{id}, %t2_{id};
        madc.hi.cc.u64 %t3_{id}, %va_{id}, %ea2_{id}, %t3_{id};
        madc.hi.u64    %t4_{id}, %va_{id}, %ea3_{id}, %t4_{id};

        // Reduce 320->256 mod p: t[0..3] + t4 * K
        mul.lo.u64  %pl_{id}, %t4_{id}, %k_const;
        mul.hi.u64  %ph_{id}, %t4_{id}, %k_const;
        add.cc.u64  {r0}, %t0_{id}, %pl_{id};
        addc.cc.u64 {r1}, %t1_{id}, %ph_{id};
        addc.cc.u64 {r2}, %t2_{id}, %zero;
        addc.cc.u64 {r3}, %t3_{id}, %zero;
        addc.u64    %c2_{id}, %zero, %zero;

        mul.lo.u64  %c2k_{id}, %c2_{id}, %k_const;
        add.cc.u64  {r0}, {r0}, %c2k_{id};
        addc.cc.u64 {r1}, {r1}, %zero;
        addc.cc.u64 {r2}, {r2}, %zero;
        addc.u64    {r3}, {r3}, %zero;

        sub.cc.u64  %s0_{id}, {r0}, %p0;
        subc.cc.u64 %s1_{id}, {r1}, %p1;
        subc.cc.u64 %s2_{id}, {r2}, %p1;
        subc.cc.u64 %s3_{id}, {r3}, %p1;
        subc.u64    %brw_{id}, %zero, %zero;
        setp.eq.u64 %ge_{id}, %brw_{id}, 0;
        selp.u64    {r0}, %s0_{id}, {r0}, %ge_{id};
        selp.u64    {r1}, %s1_{id}, {r1}, %ge_{id};
        selp.u64    {r2}, %s2_{id}, {r2}, %ge_{id};
        selp.u64    {r3}, %s3_{id}, {r3}, %ge_{id};
      }}",
        id = id,
        u = u_reg,
        v = v_reg,
        d0 = d[0],
        d1 = d[1],
        d2 = d[2],
        d3 = d[3],
        e0 = e[0],
        e1 = e[1],
        e2 = e[2],
        e3 = e[3],
        r0 = dst[0],
        r1 = dst[1],
        r2 = dst[2],
        r3 = dst[3],
    );
}

/// Emits 100% inline constant-time Bernstein-Yang SafeGCD modular inverse (12 x 62 = 744 divsteps).
/// Uses ~11.6x fewer multiplies than Fermat a^(p-2), enabling L2-resident batch=8..16 on RTX 4070.
pub(crate) fn emit_fe_inv_inline(out: &mut String, id: &str, dst: [&str; 4], a: [&str; 4]) {
    let f = [
        format!("%sf0_{id}"),
        format!("%sf1_{id}"),
        format!("%sf2_{id}"),
        format!("%sf3_{id}"),
        format!("%sf4_{id}"),
    ];
    let g = [
        format!("%sg0_{id}"),
        format!("%sg1_{id}"),
        format!("%sg2_{id}"),
        format!("%sg3_{id}"),
        format!("%sg4_{id}"),
    ];
    let nf = [
        format!("%snf0_{id}"),
        format!("%snf1_{id}"),
        format!("%snf2_{id}"),
        format!("%snf3_{id}"),
        format!("%snf4_{id}"),
    ];
    let ng = [
        format!("%sng0_{id}"),
        format!("%sng1_{id}"),
        format!("%sng2_{id}"),
        format!("%sng3_{id}"),
        format!("%sng4_{id}"),
    ];
    let d = [
        format!("%sd0_{id}"),
        format!("%sd1_{id}"),
        format!("%sd2_{id}"),
        format!("%sd3_{id}"),
    ];
    let e = [
        format!("%se0_{id}"),
        format!("%se1_{id}"),
        format!("%se2_{id}"),
        format!("%se3_{id}"),
    ];
    let nd = [
        format!("%snd0_{id}"),
        format!("%snd1_{id}"),
        format!("%snd2_{id}"),
        format!("%snd3_{id}"),
    ];
    let ne = [
        format!("%sne0_{id}"),
        format!("%sne1_{id}"),
        format!("%sne2_{id}"),
        format!("%sne3_{id}"),
    ];
    let invc = [
        format!("%ic0_{id}"),
        format!("%ic1_{id}"),
        format!("%ic2_{id}"),
        format!("%ic3_{id}"),
    ];

    fn arr5(v: &[String; 5]) -> [&str; 5] {
        [v[0].as_str(), v[1].as_str(), v[2].as_str(), v[3].as_str(), v[4].as_str()]
    }
    fn arr4(v: &[String; 4]) -> [&str; 4] {
        [v[0].as_str(), v[1].as_str(), v[2].as_str(), v[3].as_str()]
    }

    let _ = writeln!(
        out,
        "    {{
      .reg .s64 %eta_{id}, %su_{id}, %sv_{id}, %sq_{id}, %sr_{id};
      .reg .s64 %neta_{id}, %nu_{id}, %nv_{id}, %nq_{id}, %nr_{id}, %negu_{id}, %negv_{id}, %qa_{id}, %ra_{id};
      .reg .u64 %lf_{id}, %lg_{id}, %nlf_{id}, %nlg_{id}, %negf_{id}, %gadd_{id}, %godd_{id};
      .reg .u32 %outer_{id}, %inner_{id}, %amask_{id};
      .reg .pred %po_{id}, %pi_{id}, %pen_{id}, %pgo_{id}, %psw_{id}, %pfneg_{id}, %pdnz_{id}, %pnegd_{id};
      .reg .pred %pchk_{id}, %pgz_{id}, %pall_{id}, %pk9_{id}, %pk10_{id}, %pk11_{id};
      .reg .u64 %dor_{id}, %gor_{id}, %dn0_{id}, %dn1_{id}, %dn2_{id}, %dn3_{id};",
        id = id,
    );
    for v in [&f, &g, &nf, &ng] {
        let _ = writeln!(out, "      .reg .u64 {}, {}, {}, {}, {};", v[0], v[1], v[2], v[3], v[4]);
    }
    for v in [&d, &e, &nd, &ne, &invc] {
        let _ = writeln!(out, "      .reg .u64 {}, {}, {}, {};", v[0], v[1], v[2], v[3]);
    }

    let _ = writeln!(
        out,
        "      mov.s64 %eta_{id}, -1;
      mov.u64 {f0}, %p0; mov.u64 {f1}, %p1; mov.u64 {f2}, %p1; mov.u64 {f3}, %p1; mov.u64 {f4}, 0;
      mov.u64 {g0}, {a0}; mov.u64 {g1}, {a1}; mov.u64 {g2}, {a2}; mov.u64 {g3}, {a3}; mov.u64 {g4}, 0;
      mov.u64 {d0}, 0; mov.u64 {d1}, 0; mov.u64 {d2}, 0; mov.u64 {d3}, 0;
      mov.u64 {e0}, 1; mov.u64 {e1}, 0; mov.u64 {e2}, 0; mov.u64 {e3}, 0;

      mov.u32 %outer_{id}, 0;
    SGCD_OUTER_{id}:
      setp.lt.u32 %po_{id}, %outer_{id}, 11;
      @!%po_{id} bra SGCD_LAST_{id};

      mov.s64 %su_{id}, 1; mov.s64 %sv_{id}, 0;
      mov.s64 %sq_{id}, 0; mov.s64 %sr_{id}, 1;
      mov.u64 %lf_{id}, {f0};
      mov.u64 %lg_{id}, {g0};

      mov.u32 %inner_{id}, 0;
    SGCD_INNER_{id}:
      setp.lt.u32 %pi_{id}, %inner_{id}, 62;
      @!%pi_{id} bra SGCD_UPDATE_{id};

      and.b64 %godd_{id}, %lg_{id}, 1;
      setp.lt.s64 %pen_{id}, %eta_{id}, 0;
      setp.ne.u64 %pgo_{id}, %godd_{id}, 0;
      and.pred %psw_{id}, %pen_{id}, %pgo_{id};

      neg.s64 %neta_{id}, %eta_{id};
      sub.u64 %negf_{id}, %zero, %lf_{id};
      neg.s64 %negu_{id}, %su_{id};
      neg.s64 %negv_{id}, %sv_{id};
      selp.s64 %eta_{id}, %neta_{id}, %eta_{id}, %psw_{id};
      selp.u64 %nlf_{id}, %lg_{id}, %lf_{id}, %psw_{id};
      selp.u64 %nlg_{id}, %negf_{id}, %lg_{id}, %psw_{id};
      selp.s64 %nu_{id}, %sq_{id}, %su_{id}, %psw_{id};
      selp.s64 %nv_{id}, %sr_{id}, %sv_{id}, %psw_{id};
      selp.s64 %nq_{id}, %negu_{id}, %sq_{id}, %psw_{id};
      selp.s64 %nr_{id}, %negv_{id}, %sr_{id}, %psw_{id};

      sub.s64 %eta_{id}, %eta_{id}, 1;
      add.u64 %gadd_{id}, %nlg_{id}, %nlf_{id};
      selp.u64 %nlg_{id}, %gadd_{id}, %nlg_{id}, %pgo_{id};
      shr.b64 %lg_{id}, %nlg_{id}, 1;
      mov.u64 %lf_{id}, %nlf_{id};

      add.s64 %qa_{id}, %nq_{id}, %nu_{id};
      add.s64 %ra_{id}, %nr_{id}, %nv_{id};
      selp.s64 %sq_{id}, %qa_{id}, %nq_{id}, %pgo_{id};
      selp.s64 %sr_{id}, %ra_{id}, %nr_{id}, %pgo_{id};
      shl.b64 %su_{id}, %nu_{id}, 1;
      shl.b64 %sv_{id}, %nv_{id}, 1;

      add.u32 %inner_{id}, %inner_{id}, 1;
      bra SGCD_INNER_{id};

    SGCD_UPDATE_{id}:",
        id = id,
        f0 = f[0],
        f1 = f[1],
        f2 = f[2],
        f3 = f[3],
        f4 = f[4],
        g0 = g[0],
        g1 = g[1],
        g2 = g[2],
        g3 = g[3],
        g4 = g[4],
        a0 = a[0],
        a1 = a[1],
        a2 = a[2],
        a3 = a[3],
        d0 = d[0],
        d1 = d[1],
        d2 = d[2],
        d3 = d[3],
        e0 = e[0],
        e1 = e[1],
        e2 = e[2],
        e3 = e[3],
    );

    let su = format!("%su_{id}");
    let sv = format!("%sv_{id}");
    let sq = format!("%sq_{id}");
    let sr = format!("%sr_{id}");

    emit_lin_comb_shift62(out, &format!("uf_{id}"), arr5(&nf), &su, arr5(&f), &sv, arr5(&g));
    emit_lin_comb_shift62(out, &format!("qg_{id}"), arr5(&ng), &sq, arr5(&f), &sr, arr5(&g));
    emit_lin_comb_mod_p(out, &format!("ud_{id}"), arr4(&nd), &su, arr4(&d), &sv, arr4(&e));
    emit_lin_comb_mod_p(out, &format!("qe_{id}"), arr4(&ne), &sq, arr4(&d), &sr, arr4(&e));

    let _ = writeln!(
        out,
        "      mov.u64 {f0}, {nf0}; mov.u64 {f1}, {nf1}; mov.u64 {f2}, {nf2}; mov.u64 {f3}, {nf3}; mov.u64 {f4}, {nf4};
      mov.u64 {g0}, {ng0}; mov.u64 {g1}, {ng1}; mov.u64 {g2}, {ng2}; mov.u64 {g3}, {ng3}; mov.u64 {g4}, {ng4};
      mov.u64 {d0}, {nd0}; mov.u64 {d1}, {nd1}; mov.u64 {d2}, {nd2}; mov.u64 {d3}, {nd3};
      mov.u64 {e0}, {ne0}; mov.u64 {e1}, {ne1}; mov.u64 {e2}, {ne2}; mov.u64 {e3}, {ne3};

      add.u32 %outer_{id}, %outer_{id}, 1;
      setp.ge.u32 %pchk_{id}, %outer_{id}, 9;
      @!%pchk_{id} bra SGCD_OUTER_{id};
      or.b64 %gor_{id}, {g0}, {g1};
      or.b64 %gor_{id}, %gor_{id}, {g2};
      or.b64 %gor_{id}, %gor_{id}, {g3};
      or.b64 %gor_{id}, %gor_{id}, {g4};
      setp.eq.u64 %pgz_{id}, %gor_{id}, 0;
      activemask.b32 %amask_{id};
      vote.sync.all.pred %pall_{id}, %pgz_{id}, %amask_{id};
      @%pall_{id} bra SGCD_DONE_{id};
      bra SGCD_OUTER_{id};

    // Final 12th chunk: only need final f (sign) and d; skip ng and ne completely (-50% update work on last iter)
    SGCD_LAST_{id}:
      mov.s64 %su_{id}, 1; mov.s64 %sv_{id}, 0;
      mov.s64 %sq_{id}, 0; mov.s64 %sr_{id}, 1;
      mov.u64 %lf_{id}, {f0};
      mov.u64 %lg_{id}, {g0};
      mov.u32 %inner_{id}, 0;
    SGCD_LINNER_{id}:
      setp.lt.u32 %pi_{id}, %inner_{id}, 62;
      @!%pi_{id} bra SGCD_LUPD_{id};
      and.b64 %godd_{id}, %lg_{id}, 1;
      setp.lt.s64 %pen_{id}, %eta_{id}, 0;
      setp.ne.u64 %pgo_{id}, %godd_{id}, 0;
      and.pred %psw_{id}, %pen_{id}, %pgo_{id};
      neg.s64 %neta_{id}, %eta_{id};
      sub.u64 %negf_{id}, %zero, %lf_{id};
      neg.s64 %negu_{id}, %su_{id};
      neg.s64 %negv_{id}, %sv_{id};
      selp.s64 %eta_{id}, %neta_{id}, %eta_{id}, %psw_{id};
      selp.u64 %nlf_{id}, %lg_{id}, %lf_{id}, %psw_{id};
      selp.u64 %nlg_{id}, %negf_{id}, %lg_{id}, %psw_{id};
      selp.s64 %nu_{id}, %sq_{id}, %su_{id}, %psw_{id};
      selp.s64 %nv_{id}, %sr_{id}, %sv_{id}, %psw_{id};
      selp.s64 %nq_{id}, %negu_{id}, %sq_{id}, %psw_{id};
      selp.s64 %nr_{id}, %negv_{id}, %sr_{id}, %psw_{id};
      sub.s64 %eta_{id}, %eta_{id}, 1;
      add.u64 %gadd_{id}, %nlg_{id}, %nlf_{id};
      selp.u64 %nlg_{id}, %gadd_{id}, %nlg_{id}, %pgo_{id};
      shr.b64 %lg_{id}, %nlg_{id}, 1;
      mov.u64 %lf_{id}, %nlf_{id};
      add.s64 %qa_{id}, %nq_{id}, %nu_{id};
      add.s64 %ra_{id}, %nr_{id}, %nv_{id};
      selp.s64 %sq_{id}, %qa_{id}, %nq_{id}, %pgo_{id};
      selp.s64 %sr_{id}, %ra_{id}, %nr_{id}, %pgo_{id};
      shl.b64 %su_{id}, %nu_{id}, 1;
      shl.b64 %sv_{id}, %nv_{id}, 1;
      add.u32 %inner_{id}, %inner_{id}, 1;
      bra SGCD_LINNER_{id};
    SGCD_LUPD_{id}:",
        id = id,
        f0 = f[0],
        f1 = f[1],
        f2 = f[2],
        f3 = f[3],
        f4 = f[4],
        nf0 = nf[0],
        nf1 = nf[1],
        nf2 = nf[2],
        nf3 = nf[3],
        nf4 = nf[4],
        g0 = g[0],
        g1 = g[1],
        g2 = g[2],
        g3 = g[3],
        g4 = g[4],
        ng0 = ng[0],
        ng1 = ng[1],
        ng2 = ng[2],
        ng3 = ng[3],
        ng4 = ng[4],
        d0 = d[0],
        d1 = d[1],
        d2 = d[2],
        d3 = d[3],
        nd0 = nd[0],
        nd1 = nd[1],
        nd2 = nd[2],
        nd3 = nd[3],
        e0 = e[0],
        e1 = e[1],
        e2 = e[2],
        e3 = e[3],
        ne0 = ne[0],
        ne1 = ne[1],
        ne2 = ne[2],
        ne3 = ne[3],
    );

    emit_lin_comb_shift62(out, &format!("ufl_{id}"), arr5(&nf), &su, arr5(&f), &sv, arr5(&g));
    emit_lin_comb_mod_p(out, &format!("udl_{id}"), arr4(&nd), &su, arr4(&d), &sv, arr4(&e));

    let _ = writeln!(
        out,
        "      mov.u64 {f4}, {nf4};
      mov.u64 {d0}, {nd0}; mov.u64 {d1}, {nd1}; mov.u64 {d2}, {nd2}; mov.u64 {d3}, {nd3};
      mov.u32 %outer_{id}, 12;

    SGCD_DONE_{id}:
      // If f == -1 (f4 < 0) and d != 0, negate d mod p
      setp.lt.s64 %pfneg_{id}, {f4}, 0;
      or.b64 %dor_{id}, {d0}, {d1}; or.b64 %dor_{id}, %dor_{id}, {d2}; or.b64 %dor_{id}, %dor_{id}, {d3};
      setp.ne.u64 %pdnz_{id}, %dor_{id}, 0;
      and.pred %pnegd_{id}, %pfneg_{id}, %pdnz_{id};
      sub.cc.u64  %dn0_{id}, %p0, {d0};
      subc.cc.u64 %dn1_{id}, %p1, {d1};
      subc.cc.u64 %dn2_{id}, %p1, {d2};
      subc.u64    %dn3_{id}, %p1, {d3};
      selp.u64 {d0}, %dn0_{id}, {d0}, %pnegd_{id};
      selp.u64 {d1}, %dn1_{id}, {d1}, %pnegd_{id};
      selp.u64 {d2}, %dn2_{id}, {d2}, %pnegd_{id};
      selp.u64 {d3}, %dn3_{id}, {d3}, %pnegd_{id};

      // Select exact 2^(-62*k) mod p for k in {{9, 10, 11, 12}}
      mov.u64 {ic0}, {INV_2_744_0};
      mov.u64 {ic1}, {INV_2_744_1};
      mov.u64 {ic2}, {INV_2_744_2};
      mov.u64 {ic3}, {INV_2_744_3};
      setp.eq.u32 %pk11_{id}, %outer_{id}, 11;
      selp.u64 {ic0}, {INV_2_682_0}, {ic0}, %pk11_{id};
      selp.u64 {ic1}, {INV_2_682_1}, {ic1}, %pk11_{id};
      selp.u64 {ic2}, {INV_2_682_2}, {ic2}, %pk11_{id};
      selp.u64 {ic3}, {INV_2_682_3}, {ic3}, %pk11_{id};
      setp.eq.u32 %pk10_{id}, %outer_{id}, 10;
      selp.u64 {ic0}, {INV_2_620_0}, {ic0}, %pk10_{id};
      selp.u64 {ic1}, {INV_2_620_1}, {ic1}, %pk10_{id};
      selp.u64 {ic2}, {INV_2_620_2}, {ic2}, %pk10_{id};
      selp.u64 {ic3}, {INV_2_620_3}, {ic3}, %pk10_{id};
      setp.eq.u32 %pk9_{id}, %outer_{id}, 9;
      selp.u64 {ic0}, {INV_2_558_0}, {ic0}, %pk9_{id};
      selp.u64 {ic1}, {INV_2_558_1}, {ic1}, %pk9_{id};
      selp.u64 {ic2}, {INV_2_558_2}, {ic2}, %pk9_{id};
      selp.u64 {ic3}, {INV_2_558_3}, {ic3}, %pk9_{id};",
        id = id,
        f4 = f[4],
        nf4 = nf[4],
        d0 = d[0],
        d1 = d[1],
        d2 = d[2],
        d3 = d[3],
        nd0 = nd[0],
        nd1 = nd[1],
        nd2 = nd[2],
        nd3 = nd[3],
        ic0 = invc[0],
        ic1 = invc[1],
        ic2 = invc[2],
        ic3 = invc[3],
    );
    emit_fe_mul(out, &format!("sfin_{id}"), dst, arr4(&d), arr4(&invc));
    let _ = writeln!(out, "    }}");
}

pub fn generate_inline_ptx() -> String {
    let mut out = String::with_capacity(64 * 1024);
    let _ = writeln!(
        out,
        ".version 8.0
.target sm_89
.address_size 64

.extern .shared .align 16 .b8 smem_sota[];

.visible .entry test_fe_ops(
    .param .u64 p_a,
    .param .u64 p_b,
    .param .u64 p_out_sub,
    .param .u64 p_out_mul,
    .param .u64 p_out_sqr,
    .param .u64 p_out_inv,
    .param .u32 p_count
)
{{
    .reg .u32 %r_tid, %r_ntid, %r_ctaid, %gid, %count;
    .reg .u64 %off, %ptr_a, %ptr_b, %ptr_sub, %ptr_mul, %ptr_sqr, %ptr_inv;
    .reg .u64 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3;
    .reg .u64 %r0, %r1, %r2, %r3;
    .reg .u64 %zero, %k_const, %p0, %p1;
    .reg .pred %p_valid;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;
    ld.param.u32 %count, [p_count];
    setp.lt.u32 %p_valid, %gid, %count;
    @!%p_valid bra TEST_DONE;

    mov.u64 %zero, 0;
    mov.u64 %k_const, {K_HEX};
    mov.u64 %p0, {P0_HEX};
    mov.u64 %p1, {P1_HEX};

    mul.wide.u32 %off, %gid, 32;
    ld.param.u64 %ptr_a, [p_a];
    ld.param.u64 %ptr_b, [p_b];
    ld.param.u64 %ptr_sub, [p_out_sub];
    ld.param.u64 %ptr_mul, [p_out_mul];
    ld.param.u64 %ptr_sqr, [p_out_sqr];
    ld.param.u64 %ptr_inv, [p_out_inv];

    add.u64 %ptr_a, %ptr_a, %off;
    add.u64 %ptr_b, %ptr_b, %off;
    add.u64 %ptr_sub, %ptr_sub, %off;
    add.u64 %ptr_mul, %ptr_mul, %off;
    add.u64 %ptr_sqr, %ptr_sqr, %off;
    add.u64 %ptr_inv, %ptr_inv, %off;

    ld.global.v2.u64 {{%a0, %a1}}, [%ptr_a + 0];
    ld.global.v2.u64 {{%a2, %a3}}, [%ptr_a + 16];
    ld.global.v2.u64 {{%b0, %b1}}, [%ptr_b + 0];
    ld.global.v2.u64 {{%b2, %b3}}, [%ptr_b + 16];"
    );

    let ra = ["%a0", "%a1", "%a2", "%a3"];
    let rb = ["%b0", "%b1", "%b2", "%b3"];
    let rr = ["%r0", "%r1", "%r2", "%r3"];

    emit_fe_sub(&mut out, "tsub", rr, ra, rb);
    let _ = writeln!(
        out,
        "    st.global.v2.u64 [%ptr_sub + 0], {{%r0, %r1}};
    st.global.v2.u64 [%ptr_sub + 16], {{%r2, %r3}};"
    );

    emit_fe_mul(&mut out, "tmul", rr, ra, rb);
    let _ = writeln!(
        out,
        "    st.global.v2.u64 [%ptr_mul + 0], {{%r0, %r1}};
    st.global.v2.u64 [%ptr_mul + 16], {{%r2, %r3}};"
    );

    emit_fe_sqr(&mut out, "tsqr", rr, ra);
    let _ = writeln!(
        out,
        "    st.global.v2.u64 [%ptr_sqr + 0], {{%r0, %r1}};
    st.global.v2.u64 [%ptr_sqr + 16], {{%r2, %r3}};"
    );

    emit_fe_inv_inline(&mut out, "tinv", rr, ra);
    let _ = writeln!(
        out,
        "    st.global.v2.u64 [%ptr_inv + 0], {{%r0, %r1}};
    st.global.v2.u64 [%ptr_inv + 16], {{%r2, %r3}};
TEST_DONE:
    ret;
}}

// Pure register-only ALU roofline probe: executes `steps * 64` iterations of (5 fe_mul + 1 fe_sqr + 6 fe_sub) + 1 fe_inv
// with ZERO global memory traffic inside the loop to isolate ALU ceiling vs GDDR6X bandwidth.
.visible .entry bench_alu_ceiling(
    .param .u64 p_out,
    .param .u32 p_num_threads,
    .param .u32 p_steps,
    .param .u32 p_batch
)
{{
    .reg .u32 %r_tid, %r_ntid, %r_ctaid, %gid, %num_threads, %steps, %batch, %s, %b;
    .reg .u64 %a0, %a1, %a2, %a3, %b0, %b1, %b2, %b3, %r0, %r1, %r2, %r3;
    .reg .u64 %zero, %k_const, %p0, %p1, %out_ptr, %off;
    .reg .pred %p_ok, %p_s, %p_b;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;
    ld.param.u32 %num_threads, [p_num_threads];
    setp.lt.u32 %p_ok, %gid, %num_threads;
    @!%p_ok bra ALU_DONE;

    mov.u64 %zero, 0;
    mov.u64 %k_const, {K_HEX};
    mov.u64 %p0, {P0_HEX};
    mov.u64 %p1, {P1_HEX};

    cvt.u64.u32 %a0, %gid;
    add.u64 %a0, %a0, 0x123456789ABCDEF1;
    mov.u64 %a1, 0xFEDCBA9876543210;
    mov.u64 %a2, 0x0F1E2D3C4B5A6978;
    mov.u64 %a3, 0x1122334455667788;
    mov.u64 %b0, 0x99AABBCCDDEEFF01;
    mov.u64 %b1, 0x13579BDF2468ACE0;
    mov.u64 %b2, 0xCAFEBABEDEADBEEF;
    mov.u64 %b3, 0x0123456789ABCDEF;

    ld.param.u32 %steps, [p_steps];
    ld.param.u32 %batch, [p_batch];
    mov.u32 %s, 0;
ALU_S:
    setp.lt.u32 %p_s, %s, %steps;
    @!%p_s bra ALU_STORE;
    mov.u32 %b, 0;
ALU_B:
    setp.lt.u32 %p_b, %b, %batch;
    @!%p_b bra ALU_INV;"
    );

    emit_fe_sub(&mut out, "as1", rr, ra, rb);
    emit_fe_mul(&mut out, "am1", ra, rr, rb);
    emit_fe_mul(&mut out, "am2", rb, ra, rr);
    emit_fe_mul(&mut out, "am3", rr, ra, rb);
    emit_fe_mul(&mut out, "am4", ra, rr, rb);
    emit_fe_sqr(&mut out, "aq1", rb, ra);
    emit_fe_mul(&mut out, "am5", ra, rb, rr);
    emit_fe_sub(&mut out, "as2", rb, ra, rb);
    emit_fe_sub(&mut out, "as3", rr, rb, ra);
    emit_fe_sub(&mut out, "as4", ra, rr, rb);
    emit_fe_sub(&mut out, "as5", rb, ra, rr);
    emit_fe_sub(&mut out, "as6", ra, rb, ra);

    let _ = writeln!(
        out,
        "    add.u32 %b, %b, 1;
    bra ALU_B;
ALU_INV:"
    );
    emit_fe_inv_inline(&mut out, "ainv", ra, ra);
    let _ = writeln!(
        out,
        "    add.u32 %s, %s, 1;
    bra ALU_S;
ALU_STORE:
    ld.param.u64 %out_ptr, [p_out];
    mul.wide.u32 %off, %gid, 8;
    add.u64 %out_ptr, %out_ptr, %off;
    st.global.u64 [%out_ptr], %a0;
ALU_DONE:
    ret;
}}"
    );

    // Main 100%-inline, 100%-coalesced SoA Pollard's Kangaroo kernel (ZERO CALL.REL.NOINC!)
    let _ = writeln!(
        out,
        "
.visible .entry kangaroo_cuda_step(
    .param .u64 p_jumps,
    .param .u64 p_x_lo,
    .param .u64 p_x_hi,
    .param .u64 p_y_lo,
    .param .u64 p_y_hi,
    .param .u64 p_dist,
    .param .u64 p_meta,
    .param .u64 p_pref_lo,
    .param .u64 p_pref_hi,
    .param .u64 p_dp_out,
    .param .u64 p_dp_counter,
    .param .u32 p_num_threads,
    .param .u32 p_batch_per_thread,
    .param .u32 p_steps_per_dispatch,
    .param .u32 p_jump_mask,
    .param .u32 p_dp_mask,
    .param .u32 p_max_dps,
    .param .u32 p_sota_mode
)
{{
    .shared .align 16 .b8 smem_jumps[10240];

    .reg .u32 %r_tid, %r_ntid, %r_ctaid, %gid;
    .reg .u32 %num_threads, %batch, %steps, %jump_mask, %dp_mask, %max_dps, %sota_mode;
    .reg .u32 %jump_count, %copy_idx, %smem_off32;
    .reg .u32 %step, %b, %rev, %k_idx, %j_idx, %last_j, %last2_j, %meta_val, %herd, %dp_low, %slot, %y_odd_u32;
    .reg .u32 %tmp_u32;
    .reg .s32 %wild_sign;
    .reg .u64 %jumps_base, %x_lo_base, %x_hi_base, %y_lo_base, %y_hi_base, %dist_base, %meta_base;
    .reg .u64 %pref_lo_base, %pref_hi_base, %dp_base, %cnt_ptr;
    .reg .u64 %j_gptr, %ptr16, %ptr4, %dp_ptr, %off16, %off4, %off64;
    .reg .u64 %smem_base, %j_sptr;
    .reg .u64 %run0, %run1, %run2, %run3;
    .reg .u64 %inv0, %inv1, %inv2, %inv3;
    .reg .u64 %px0, %px1, %px2, %px3, %py0, %py1, %py2, %py3;
    .reg .u64 %jx0, %jx1, %jx2, %jx3, %jy0, %jy1, %jy2, %jy3;
    .reg .u64 %dx0, %dx1, %dx2, %dx3, %dy0, %dy1, %dy2, %dy3;
    .reg .u64 %pr0, %pr1, %pr2, %pr3, %idx0, %idx1, %idx2, %idx3;
    .reg .u64 %lam0, %lam1, %lam2, %lam3, %rx0, %rx1, %rx2, %rx3, %ry0, %ry1, %ry2, %ry3;
    .reg .u64 %t0, %t1, %t2, %t3;
    .reg .u64 %d_lo, %d_hi, %jd_lo, %jd_hi, %zero, %k_const, %p0, %p1, %ny0, %ny1, %ny2, %ny3;
    .reg .u64 %dx_or, %odd_bit;
    .reg .pred %p_ok, %p_copy, %p_step, %p_b, %p_sota, %p_same_j, %p_same_j2, %p_dx_nz, %p_odd, %p_dp, %p_slot, %p_w1, %p_w2;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;

    ld.param.u64 %jumps_base, [p_jumps];
    ld.param.u32 %jump_mask, [p_jump_mask];
    add.u32 %jump_count, %jump_mask, 1;
    mov.u64 %smem_base, smem_jumps;

    mov.u32 %copy_idx, %r_tid;
LOAD_JUMPS_LOOP:
    setp.lt.u32 %p_copy, %copy_idx, %jump_count;
    @!%p_copy bra LOAD_JUMPS_DONE;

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
    bra LOAD_JUMPS_LOOP;

LOAD_JUMPS_DONE:
    bar.sync 0;

    ld.param.u32 %num_threads, [p_num_threads];
    setp.lt.u32 %p_ok, %gid, %num_threads;
    @!%p_ok bra KERNEL_EXIT;

    ld.param.u64 %x_lo_base, [p_x_lo];
    ld.param.u64 %x_hi_base, [p_x_hi];
    ld.param.u64 %y_lo_base, [p_y_lo];
    ld.param.u64 %y_hi_base, [p_y_hi];
    ld.param.u64 %dist_base, [p_dist];
    ld.param.u64 %meta_base, [p_meta];
    ld.param.u64 %pref_lo_base, [p_pref_lo];
    ld.param.u64 %pref_hi_base, [p_pref_hi];
    ld.param.u64 %dp_base, [p_dp_out];
    ld.param.u64 %cnt_ptr, [p_dp_counter];

    ld.param.u32 %batch, [p_batch_per_thread];
    ld.param.u32 %steps, [p_steps_per_dispatch];
    ld.param.u32 %dp_mask, [p_dp_mask];
    ld.param.u32 %max_dps, [p_max_dps];
    ld.param.u32 %sota_mode, [p_sota_mode];
    setp.ne.u32 %p_sota, %sota_mode, 0;

    mov.u64 %zero, 0;
    mov.u64 %k_const, {K_HEX};
    mov.u64 %p0, {P0_HEX};
    mov.u64 %p1, {P1_HEX};

    mov.u32 %step, 0;
STEP_LOOP:
    setp.lt.u32 %p_step, %step, %steps;
    @!%p_step bra KERNEL_EXIT;

    mov.u64 %run0, 1;
    mov.u64 %run1, 0;
    mov.u64 %run2, 0;
    mov.u64 %run3, 0;

    mov.u32 %b, 0;
PASS1_LOOP:
    setp.lt.u32 %p_b, %b, %batch;
    @!%p_b bra PASS1_DONE;

    mad.lo.u32 %k_idx, %b, %num_threads, %gid;
    mul.wide.u32 %off16, %k_idx, 16;
    mul.wide.u32 %off4, %k_idx, 4;

    add.u64 %ptr16, %x_lo_base, %off16;
    ld.global.v2.u64 {{%px0, %px1}}, [%ptr16];
    add.u64 %ptr16, %x_hi_base, %off16;
    ld.global.v2.u64 {{%px2, %px3}}, [%ptr16];

    cvt.u32.u64 %j_idx, %px0;
    and.b32 %j_idx, %j_idx, %jump_mask;

    add.u64 %ptr4, %meta_base, %off4;
    ld.global.u32 %meta_val, [%ptr4];

    // meta layout: bits 0..7 = herd, bits 8..15 = last_j, bits 16..23 = last2_j, bits 24..31 = cur_j
    // Forbidding both last_j and last2_j eliminates ALL 2-cycles AND 4-cycles in SOTA equivalence walks.
    @!%p_sota bra SKIP_CYCLE_CHECK;
    shr.b32 %last_j, %meta_val, 8;
    and.b32 %last_j, %last_j, 0xFF;
    shr.b32 %last2_j, %meta_val, 16;
    and.b32 %last2_j, %last2_j, 0xFF;
    setp.eq.u32 %p_same_j, %j_idx, %last_j;
    setp.eq.u32 %p_same_j2, %j_idx, %last2_j;
    or.pred %p_same_j, %p_same_j, %p_same_j2;
    @!%p_same_j bra SKIP_CYCLE_CHECK;
    add.u32 %j_idx, %j_idx, 1;
    and.b32 %j_idx, %j_idx, %jump_mask;
    setp.eq.u32 %p_same_j, %j_idx, %last_j;
    setp.eq.u32 %p_same_j2, %j_idx, %last2_j;
    or.pred %p_same_j, %p_same_j, %p_same_j2;
    @!%p_same_j bra SKIP_CYCLE_CHECK;
    add.u32 %j_idx, %j_idx, 1;
    and.b32 %j_idx, %j_idx, %jump_mask;
SKIP_CYCLE_CHECK:

    and.b32 %meta_val, %meta_val, 0x00FFFFFF;
    shl.b32 %tmp_u32, %j_idx, 24;
    or.b32 %meta_val, %meta_val, %tmp_u32;
    st.global.u32 [%ptr4], %meta_val;

    add.u64 %ptr16, %pref_lo_base, %off16;
    st.global.v2.u64 [%ptr16], {{%run0, %run1}};
    add.u64 %ptr16, %pref_hi_base, %off16;
    st.global.v2.u64 [%ptr16], {{%run2, %run3}};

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

    emit_fe_sub(&mut out, "p1dx", dx, jx, px);
    let _ = writeln!(
        out,
        "    or.b64 %dx_or, %dx0, %dx1;
    or.b64 %dx_or, %dx_or, %dx2;
    or.b64 %dx_or, %dx_or, %dx3;
    setp.ne.u64 %p_dx_nz, %dx_or, 0;
    @!%p_dx_nz bra PASS1_NEXT;"
    );
    emit_fe_mul(&mut out, "p1mul", run, run, dx);

    let _ = writeln!(
        out,
        "PASS1_NEXT:
    add.u32 %b, %b, 1;
    bra PASS1_LOOP;

PASS1_DONE:"
    );
    emit_fe_inv_inline(&mut out, "kinv", inv, run);

    let _ = writeln!(
        out,
        "    mov.u32 %rev, 0;
PASS2_LOOP:
    setp.lt.u32 %p_b, %rev, %batch;
    @!%p_b bra PASS2_DONE;

    sub.u32 %b, %batch, 1;
    sub.u32 %b, %b, %rev;
    mad.lo.u32 %k_idx, %b, %num_threads, %gid;
    mul.wide.u32 %off16, %k_idx, 16;
    mul.wide.u32 %off4, %k_idx, 4;

    add.u64 %ptr16, %x_lo_base, %off16;
    ld.global.v2.u64 {{%px0, %px1}}, [%ptr16];
    add.u64 %ptr16, %x_hi_base, %off16;
    ld.global.v2.u64 {{%px2, %px3}}, [%ptr16];
    add.u64 %ptr16, %y_lo_base, %off16;
    ld.global.v2.u64 {{%py0, %py1}}, [%ptr16];
    add.u64 %ptr16, %y_hi_base, %off16;
    ld.global.v2.u64 {{%py2, %py3}}, [%ptr16];

    add.u64 %ptr4, %meta_base, %off4;
    ld.global.u32 %meta_val, [%ptr4];
    shr.b32 %j_idx, %meta_val, 24;
    and.b32 %j_idx, %j_idx, 0xFF;

    mul.lo.u32 %smem_off32, %j_idx, 80;
    cvt.u64.u32 %off64, %smem_off32;
    add.u64 %j_sptr, %smem_base, %off64;
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%j_sptr + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%j_sptr + 16];"
    );

    emit_fe_sub(&mut out, "p2dx", dx, jx, px);
    let _ = writeln!(
        out,
        "    or.b64 %dx_or, %dx0, %dx1;
    or.b64 %dx_or, %dx_or, %dx2;
    or.b64 %dx_or, %dx_or, %dx3;
    setp.ne.u64 %p_dx_nz, %dx_or, 0;
    @!%p_dx_nz bra PASS2_NEXT;

    add.u64 %ptr16, %pref_lo_base, %off16;
    ld.global.v2.u64 {{%pr0, %pr1}}, [%ptr16];
    add.u64 %ptr16, %pref_hi_base, %off16;
    ld.global.v2.u64 {{%pr2, %pr3}}, [%ptr16];"
    );

    emit_fe_mul(&mut out, "p2idx", idx, inv, pr);
    emit_fe_mul(&mut out, "p2inv", inv, inv, dx);

    let _ = writeln!(
        out,
        "    ld.shared.v2.u64 {{%jy0, %jy1}}, [%j_sptr + 32];
    ld.shared.v2.u64 {{%jy2, %jy3}}, [%j_sptr + 48];
    ld.shared.v2.u64 {{%jd_lo, %jd_hi}}, [%j_sptr + 64];"
    );

    emit_fe_sub(&mut out, "p2dy", dy, jy, py);
    emit_fe_mul(&mut out, "p2lam", lam, dy, idx);
    emit_fe_sqr(&mut out, "p2l2", tt, lam);
    emit_fe_sub(&mut out, "p2rx1", tt, tt, px);
    emit_fe_sub(&mut out, "p2rx2", rx, tt, jx);
    emit_fe_sub(&mut out, "p2pxrx", tt, px, rx);
    emit_fe_mul(&mut out, "p2ry1", tt, lam, tt);
    emit_fe_sub(&mut out, "p2ry2", ry, tt, py);

    let _ = writeln!(
        out,
        "    add.u64 %ptr16, %dist_base, %off16;
    ld.global.v2.u64 {{%d_lo, %d_hi}}, [%ptr16];

    add.cc.u64 %d_lo, %d_lo, %jd_lo;
    addc.u64   %d_hi, %d_hi, %jd_hi;

    and.b32 %herd, %meta_val, 0xFF;
    and.b64 %odd_bit, %ry0, 1;
    cvt.u32.u64 %y_odd_u32, %odd_bit;
    @!%p_sota bra STORE_STATE;

    setp.ne.u64 %p_odd, %odd_bit, 0;
    @!%p_odd bra SOTA_EVEN;

    sub.cc.u64  %ny0, %p0, %ry0;
    subc.cc.u64 %ny1, %p1, %ry1;
    subc.cc.u64 %ny2, %p1, %ry2;
    subc.u64    %ny3, %p1, %ry3;
    mov.u64 %ry0, %ny0;
    mov.u64 %ry1, %ny1;
    mov.u64 %ry2, %ny2;
    mov.u64 %ry3, %ny3;

    sub.cc.u64 %d_lo, %zero, %d_lo;
    subc.u64   %d_hi, %zero, %d_hi;

    setp.eq.u32 %p_w1, %herd, 1;
    setp.eq.u32 %p_w2, %herd, 2;
    selp.u32 %tmp_u32, 2, %herd, %p_w1;
    selp.u32 %herd, 1, %tmp_u32, %p_w2;
    mov.u32 %y_odd_u32, 0;

SOTA_EVEN:
    // Shift jump history on EVERY SOTA step: new_last2 = old_last, new_last = j_idx
    shr.b32 %last_j, %meta_val, 8;
    and.b32 %last_j, %last_j, 0xFF;
    shl.b32 %last2_j, %last_j, 16;
    shl.b32 %tmp_u32, %j_idx, 8;
    or.b32 %meta_val, %herd, %tmp_u32;
    or.b32 %meta_val, %meta_val, %last2_j;

SOTA_SAVE_META:
    st.global.u32 [%ptr4], %meta_val;

STORE_STATE:
    add.u64 %ptr16, %x_lo_base, %off16;
    st.global.v2.u64 [%ptr16], {{%rx0, %rx1}};
    add.u64 %ptr16, %x_hi_base, %off16;
    st.global.v2.u64 [%ptr16], {{%rx2, %rx3}};
    add.u64 %ptr16, %y_lo_base, %off16;
    st.global.v2.u64 [%ptr16], {{%ry0, %ry1}};
    add.u64 %ptr16, %y_hi_base, %off16;
    st.global.v2.u64 [%ptr16], {{%ry2, %ry3}};
    add.u64 %ptr16, %dist_base, %off16;
    st.global.v2.u64 [%ptr16], {{%d_lo, %d_hi}};

    cvt.u32.u64 %dp_low, %rx0;
    and.b32 %dp_low, %dp_low, %dp_mask;
    setp.eq.u32 %p_dp, %dp_low, 0;
    @!%p_dp bra PASS2_NEXT;

    atom.global.add.u32 %slot, [%cnt_ptr], 1;
    setp.lt.u32 %p_slot, %slot, %max_dps;
    @!%p_slot bra PASS2_NEXT;

    setp.eq.u32 %p_w1, %herd, 1;
    setp.eq.u32 %p_w2, %herd, 2;
    selp.s32 %wild_sign, 1, 0, %p_w1;
    selp.s32 %wild_sign, -1, %wild_sign, %p_w2;

    mul.wide.u32 %off64, %slot, 64;
    add.u64 %dp_ptr, %dp_base, %off64;
    st.global.v2.u64 [%dp_ptr + 0], {{%rx0, %rx1}};
    st.global.v2.u64 [%dp_ptr + 16], {{%rx2, %rx3}};
    st.global.v2.u64 [%dp_ptr + 32], {{%d_lo, %d_hi}};
    st.global.s32 [%dp_ptr + 48], %wild_sign;
    st.global.u32 [%dp_ptr + 52], %y_odd_u32;

PASS2_NEXT:
    add.u32 %rev, %rev, 1;
    bra PASS2_LOOP;

PASS2_DONE:
    add.u32 %step, %step, 1;
    bra STEP_LOOP;

KERNEL_EXIT:
    ret;
}}

// History-free SOTA v2 Kangaroo kernel:
// - Dynamic shared memory supporting 128..1024 stored jumps (up to 80 KB on sm_89)
// - Optional Virtual 2x (+/-J) jump expansion (p_sym_virtual=1): 256 stored jumps (20 KB) -> 512 effective jumps,
//   512 stored jumps (40 KB) -> 1024 effective jumps, ZERO extra fe_mul!
// - 100% stateless look-ahead 2-cycle avoidance (merged Tame & Wild trails NEVER diverge!)
// - Warp-uniform early-exit SafeGCD batch inversion.
.visible .entry kangaroo_sota_v2_step(
    .param .u64 p_jumps,
    .param .u64 p_x_lo,
    .param .u64 p_x_hi,
    .param .u64 p_y_lo,
    .param .u64 p_y_hi,
    .param .u64 p_dist,
    .param .u64 p_meta,
    .param .u64 p_pref_lo,
    .param .u64 p_pref_hi,
    .param .u64 p_dp_out,
    .param .u64 p_dp_counter,
    .param .u64 p_adds_out,
    .param .u32 p_num_threads,
    .param .u32 p_batch_per_thread,
    .param .u32 p_steps_per_dispatch,
    .param .u32 p_stored_jumps,
    .param .u32 p_eff_jump_mask,
    .param .u32 p_sym_virtual,
    .param .u32 p_dp_mask,
    .param .u32 p_max_dps
)
{{
    .reg .u32 %r_tid, %r_ntid, %r_ctaid, %gid;
    .reg .u32 %num_threads, %batch, %steps, %stored_jumps, %eff_mask, %sym_virt, %dp_mask, %max_dps;
    .reg .u32 %copy_idx, %smem_off32, %step, %b, %rev, %k_idx;
    .reg .u32 %meta_val, %herd, %ahead, %j_idx, %base_idx, %neg_jump, %rx_j, %target_j, %y_odd32, %dp_low, %slot, %tmp32;
    .reg .s32 %wild_sign;
    .reg .u64 %jumps_base, %x_lo_base, %x_hi_base, %y_lo_base, %y_hi_base, %dist_base, %meta_base;
    .reg .u64 %pref_lo_base, %pref_hi_base, %dp_base, %cnt_ptr;
    .reg .u64 %smem_base, %j_gptr, %j_sptr, %ptr16, %ptr4, %dp_ptr, %off16, %off4, %off64, %local_adds;
    .reg .u64 %run0, %run1, %run2, %run3, %inv0, %inv1, %inv2, %inv3;
    .reg .u64 %px0, %px1, %px2, %px3, %py0, %py1, %py2, %py3;
    .reg .u64 %jx0, %jx1, %jx2, %jx3, %jy0, %jy1, %jy2, %jy3;
    .reg .u64 %dx0, %dx1, %dx2, %dx3, %dy0, %dy1, %dy2, %dy3;
    .reg .u64 %pr0, %pr1, %pr2, %pr3, %idx0, %idx1, %idx2, %idx3;
    .reg .u64 %lam0, %lam1, %lam2, %lam3, %rx0, %rx1, %rx2, %rx3, %ry0, %ry1, %ry2, %ry3;
    .reg .u64 %t0, %t1, %t2, %t3, %d_lo, %d_hi, %jd_lo, %jd_hi;
    .reg .u64 %zero, %k_const, %p0, %p1, %dx_or, %odd_bit, %tmp64;
    .reg .pred %p_ok, %p_copy, %p_step, %p_b, %p_sym, %p_negj, %p_dx_nz, %p_odd, %p_undo, %p_dp, %p_slot, %p_w1, %p_w2;

    mov.u32 %r_tid, %tid.x;
    mov.u32 %r_ntid, %ntid.x;
    mov.u32 %r_ctaid, %ctaid.x;
    mad.lo.u32 %gid, %r_ctaid, %r_ntid, %r_tid;

    ld.param.u64 %jumps_base, [p_jumps];
    ld.param.u32 %stored_jumps, [p_stored_jumps];
    mov.u64 %smem_base, smem_sota;

    mov.u32 %copy_idx, %r_tid;
V2_LOAD_JUMPS:
    setp.lt.u32 %p_copy, %copy_idx, %stored_jumps;
    @!%p_copy bra V2_LOAD_JUMPS_DONE;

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
    bra V2_LOAD_JUMPS;

V2_LOAD_JUMPS_DONE:
    bar.sync 0;

    ld.param.u32 %num_threads, [p_num_threads];
    setp.lt.u32 %p_ok, %gid, %num_threads;
    @!%p_ok bra V2_EXIT;

    ld.param.u64 %x_lo_base, [p_x_lo];
    ld.param.u64 %x_hi_base, [p_x_hi];
    ld.param.u64 %y_lo_base, [p_y_lo];
    ld.param.u64 %y_hi_base, [p_y_hi];
    ld.param.u64 %dist_base, [p_dist];
    ld.param.u64 %meta_base, [p_meta];
    ld.param.u64 %pref_lo_base, [p_pref_lo];
    ld.param.u64 %pref_hi_base, [p_pref_hi];
    ld.param.u64 %dp_base, [p_dp_out];
    ld.param.u64 %cnt_ptr, [p_dp_counter];

    ld.param.u32 %batch, [p_batch_per_thread];
    ld.param.u32 %steps, [p_steps_per_dispatch];
    ld.param.u32 %eff_mask, [p_eff_jump_mask];
    ld.param.u32 %sym_virt, [p_sym_virtual];
    ld.param.u32 %dp_mask, [p_dp_mask];
    ld.param.u32 %max_dps, [p_max_dps];
    setp.ne.u32 %p_sym, %sym_virt, 0;

    mov.u64 %zero, 0;
    mov.u64 %k_const, {K_HEX};
    mov.u64 %p0, {P0_HEX};
    mov.u64 %p1, {P1_HEX};
    mov.u64 %local_adds, 0;

    mov.u32 %step, 0;
V2_STEP_LOOP:
    setp.lt.u32 %p_step, %step, %steps;
    @!%p_step bra V2_FLUSH_ADDS;

    mov.u64 %run0, 1;
    mov.u64 %run1, 0;
    mov.u64 %run2, 0;
    mov.u64 %run3, 0;

    mov.u32 %b, 0;
V2_PASS1_LOOP:
    setp.lt.u32 %p_b, %b, %batch;
    @!%p_b bra V2_PASS1_DONE;

    mad.lo.u32 %k_idx, %b, %num_threads, %gid;
    mul.wide.u32 %off16, %k_idx, 16;
    mul.wide.u32 %off4, %k_idx, 4;

    add.u64 %ptr16, %pref_lo_base, %off16;
    st.global.v2.u64 [%ptr16], {{%run0, %run1}};
    add.u64 %ptr16, %pref_hi_base, %off16;
    st.global.v2.u64 [%ptr16], {{%run2, %run3}};

    add.u64 %ptr16, %x_lo_base, %off16;
    ld.global.v2.u64 {{%px0, %px1}}, [%ptr16];
    add.u64 %ptr16, %x_hi_base, %off16;
    ld.global.v2.u64 {{%px2, %px3}}, [%ptr16];

    add.u64 %ptr4, %meta_base, %off4;
    ld.global.u32 %meta_val, [%ptr4];
    shr.b32 %ahead, %meta_val, 8;
    and.b32 %ahead, %ahead, 0xFFF;
    cvt.u32.u64 %j_idx, %px0;
    add.u32 %j_idx, %j_idx, %ahead;
    and.b32 %j_idx, %j_idx, %eff_mask;

    shr.b32 %tmp32, %j_idx, 1;
    selp.u32 %base_idx, %tmp32, %j_idx, %p_sym;

    mul.lo.u32 %smem_off32, %base_idx, 80;
    cvt.u64.u32 %off64, %smem_off32;
    add.u64 %j_sptr, %smem_base, %off64;
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%j_sptr + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%j_sptr + 16];"
    );

    emit_fe_sub(&mut out, "v21dx", dx, jx, px);
    let _ = writeln!(
        out,
        "    or.b64 %dx_or, %dx0, %dx1;
    or.b64 %dx_or, %dx_or, %dx2;
    or.b64 %dx_or, %dx_or, %dx3;
    setp.ne.u64 %p_dx_nz, %dx_or, 0;
    @!%p_dx_nz bra V2_PASS1_NEXT;"
    );
    emit_fe_mul(&mut out, "v21mul", run, run, dx);

    let _ = writeln!(
        out,
        "V2_PASS1_NEXT:
    add.u32 %b, %b, 1;
    bra V2_PASS1_LOOP;

V2_PASS1_DONE:"
    );
    emit_fe_inv_inline(&mut out, "v2inv", inv, run);

    let _ = writeln!(
        out,
        "    mov.u32 %rev, 0;
V2_PASS2_LOOP:
    setp.lt.u32 %p_b, %rev, %batch;
    @!%p_b bra V2_PASS2_DONE;

    sub.u32 %b, %batch, 1;
    sub.u32 %b, %b, %rev;
    mad.lo.u32 %k_idx, %b, %num_threads, %gid;
    mul.wide.u32 %off16, %k_idx, 16;
    mul.wide.u32 %off4, %k_idx, 4;

    add.u64 %ptr16, %x_lo_base, %off16;
    ld.global.v2.u64 {{%px0, %px1}}, [%ptr16];
    add.u64 %ptr16, %x_hi_base, %off16;
    ld.global.v2.u64 {{%px2, %px3}}, [%ptr16];
    add.u64 %ptr16, %y_lo_base, %off16;
    ld.global.v2.u64 {{%py0, %py1}}, [%ptr16];
    add.u64 %ptr16, %y_hi_base, %off16;
    ld.global.v2.u64 {{%py2, %py3}}, [%ptr16];

    add.u64 %ptr4, %meta_base, %off4;
    ld.global.u32 %meta_val, [%ptr4];
    and.b32 %herd, %meta_val, 0xFF;
    shr.b32 %ahead, %meta_val, 8;
    and.b32 %ahead, %ahead, 0xFFF;

    cvt.u32.u64 %j_idx, %px0;
    add.u32 %j_idx, %j_idx, %ahead;
    and.b32 %j_idx, %j_idx, %eff_mask;

    shr.b32 %tmp32, %j_idx, 1;
    selp.u32 %base_idx, %tmp32, %j_idx, %p_sym;
    and.b32 %tmp32, %j_idx, 1;
    selp.u32 %neg_jump, %tmp32, 0, %p_sym;
    setp.ne.u32 %p_negj, %neg_jump, 0;

    mul.lo.u32 %smem_off32, %base_idx, 80;
    cvt.u64.u32 %off64, %smem_off32;
    add.u64 %j_sptr, %smem_base, %off64;
    ld.shared.v2.u64 {{%jx0, %jx1}}, [%j_sptr + 0];
    ld.shared.v2.u64 {{%jx2, %jx3}}, [%j_sptr + 16];"
    );

    emit_fe_sub(&mut out, "v22dx", dx, jx, px);
    let _ = writeln!(
        out,
        "    or.b64 %dx_or, %dx0, %dx1;
    or.b64 %dx_or, %dx_or, %dx2;
    or.b64 %dx_or, %dx_or, %dx3;
    setp.ne.u64 %p_dx_nz, %dx_or, 0;
    @%p_dx_nz bra V2_DO_ADD;

    // P == +/-J: advance look-ahead deterministically so kangaroo never stalls.
    add.u32 %ahead, %ahead, 1;
    and.b32 %ahead, %ahead, %eff_mask;
    shl.b32 %tmp32, %ahead, 8;
    or.b32 %meta_val, %herd, %tmp32;
    st.global.u32 [%ptr4], %meta_val;
    bra V2_PASS2_NEXT;

V2_DO_ADD:
    add.u64 %local_adds, %local_adds, 1;
    add.u64 %ptr16, %pref_lo_base, %off16;
    ld.global.v2.u64 {{%pr0, %pr1}}, [%ptr16];
    add.u64 %ptr16, %pref_hi_base, %off16;
    ld.global.v2.u64 {{%pr2, %pr3}}, [%ptr16];"
    );

    emit_fe_mul(&mut out, "v22idx", idx, inv, pr);
    emit_fe_mul(&mut out, "v22inv", inv, inv, dx);

    let _ = writeln!(
        out,
        "    ld.shared.v2.u64 {{%jy0, %jy1}}, [%j_sptr + 32];
    ld.shared.v2.u64 {{%jy2, %jy3}}, [%j_sptr + 48];
    ld.shared.v2.u64 {{%jd_lo, %jd_hi}}, [%j_sptr + 64];

    // Virtual -J: negate jy mod p (zero fe_mul cost).
    @!%p_negj bra V2_JY_READY;
    {{
        .reg .u64 %nj0, %nj1, %nj2, %nj3;
        sub.cc.u64  %nj0, %p0, %jy0;
        subc.cc.u64 %nj1, %p1, %jy1;
        subc.cc.u64 %nj2, %p1, %jy2;
        subc.u64    %nj3, %p1, %jy3;
        mov.u64 %jy0, %nj0;
        mov.u64 %jy1, %nj1;
        mov.u64 %jy2, %nj2;
        mov.u64 %jy3, %nj3;
    }}
V2_JY_READY:"
    );

    emit_fe_sub(&mut out, "v22dy", dy, jy, py);
    emit_fe_mul(&mut out, "v22lam", lam, dy, idx);
    emit_fe_sqr(&mut out, "v22l2", tt, lam);
    emit_fe_sub(&mut out, "v22rx1", tt, tt, px);
    emit_fe_sub(&mut out, "v22rx2", rx, tt, jx);
    emit_fe_sub(&mut out, "v22pxrx", tt, px, rx);
    emit_fe_mul(&mut out, "v22ry1", tt, lam, tt);
    emit_fe_sub(&mut out, "v22ry2", ry, tt, py);

    // History-free 2-cycle avoidance:
    // - Direct jumps (p_sym=0): undoes iff ry is odd AND (rx0 & eff_mask) == j_idx
    // - Virtual +/-J (p_sym=1): undoes iff (rx0 & eff_mask) == (j_idx ^ (1 - (ry0 & 1)))
    let _ = writeln!(
        out,
        "    and.b64 %odd_bit, %ry0, 1;
    cvt.u32.u64 %y_odd32, %odd_bit;
    setp.ne.u32 %p_odd, %y_odd32, 0;
    cvt.u32.u64 %rx_j, %rx0;
    and.b32 %rx_j, %rx_j, %eff_mask;

    @%p_sym bra V2_UNDO_SYM;
    setp.eq.u32 %p_undo, %rx_j, %j_idx;
    and.pred %p_undo, %p_undo, %p_odd;
    bra V2_UNDO_TEST;
V2_UNDO_SYM:
    sub.u32 %tmp32, 1, %y_odd32;
    xor.b32 %target_j, %j_idx, %tmp32;
    setp.eq.u32 %p_undo, %rx_j, %target_j;
V2_UNDO_TEST:
    @!%p_undo bra V2_ACCEPT_STEP;

    add.u32 %ahead, %ahead, 1;
    and.b32 %ahead, %ahead, %eff_mask;
    shl.b32 %tmp32, %ahead, 8;
    or.b32 %meta_val, %herd, %tmp32;
    st.global.u32 [%ptr4], %meta_val;
    bra V2_PASS2_NEXT;

V2_ACCEPT_STEP:
    add.u64 %ptr16, %dist_base, %off16;
    ld.global.v2.u64 {{%d_lo, %d_hi}}, [%ptr16];

    @%p_negj bra V2_DIST_SUB;
    add.cc.u64 %d_lo, %d_lo, %jd_lo;
    addc.u64   %d_hi, %d_hi, %jd_hi;
    bra V2_DIST_DONE;
V2_DIST_SUB:
    sub.cc.u64 %d_lo, %d_lo, %jd_lo;
    subc.u64   %d_hi, %d_hi, %jd_hi;
V2_DIST_DONE:

    @!%p_odd bra V2_STORE_STATE;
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
    sub.cc.u64 %d_lo, %zero, %d_lo;
    subc.u64   %d_hi, %zero, %d_hi;
    setp.eq.u32 %p_w1, %herd, 1;
    setp.eq.u32 %p_w2, %herd, 2;
    selp.u32 %tmp32, 2, %herd, %p_w1;
    selp.u32 %herd, 1, %tmp32, %p_w2;

V2_STORE_STATE:
    st.global.u32 [%ptr4], %herd;
    add.u64 %ptr16, %x_lo_base, %off16;
    st.global.v2.u64 [%ptr16], {{%rx0, %rx1}};
    add.u64 %ptr16, %x_hi_base, %off16;
    st.global.v2.u64 [%ptr16], {{%rx2, %rx3}};
    add.u64 %ptr16, %y_lo_base, %off16;
    st.global.v2.u64 [%ptr16], {{%ry0, %ry1}};
    add.u64 %ptr16, %y_hi_base, %off16;
    st.global.v2.u64 [%ptr16], {{%ry2, %ry3}};
    add.u64 %ptr16, %dist_base, %off16;
    st.global.v2.u64 [%ptr16], {{%d_lo, %d_hi}};

    cvt.u32.u64 %dp_low, %rx0;
    and.b32 %dp_low, %dp_low, %dp_mask;
    setp.eq.u32 %p_dp, %dp_low, 0;
    @!%p_dp bra V2_PASS2_NEXT;

    atom.global.add.u32 %slot, [%cnt_ptr], 1;
    setp.lt.u32 %p_slot, %slot, %max_dps;
    @!%p_slot bra V2_PASS2_NEXT;

    setp.eq.u32 %p_w1, %herd, 1;
    setp.eq.u32 %p_w2, %herd, 2;
    selp.s32 %wild_sign, 1, 0, %p_w1;
    selp.s32 %wild_sign, -1, %wild_sign, %p_w2;

    mul.wide.u32 %off64, %slot, 64;
    add.u64 %dp_ptr, %dp_base, %off64;
    st.global.v2.u64 [%dp_ptr + 0], {{%rx0, %rx1}};
    st.global.v2.u64 [%dp_ptr + 16], {{%rx2, %rx3}};
    st.global.v2.u64 [%dp_ptr + 32], {{%d_lo, %d_hi}};
    st.global.s32 [%dp_ptr + 48], %wild_sign;
    st.global.u32 [%dp_ptr + 52], 0;

V2_PASS2_NEXT:
    add.u32 %rev, %rev, 1;
    bra V2_PASS2_LOOP;

V2_PASS2_DONE:
    add.u32 %step, %step, 1;
    bra V2_STEP_LOOP;

V2_FLUSH_ADDS:
    {{
        .reg .u64 %aptr;
        ld.param.u64 %aptr, [p_adds_out];
        atom.global.add.u64 %tmp64, [%aptr], %local_adds;
    }}
V2_EXIT:
    ret;
}}"
    );

    out
}
