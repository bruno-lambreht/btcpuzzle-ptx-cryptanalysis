/*
 * semaev_s4_140_160.gp
 * Pure algebraic Semaev summation polynomial (S_3, S_4) cryptanalysis in PARI/GP
 * strictly targeting unsolved exposed Bitcoin Puzzle pubkeys #140, #145, #150, #155, #160
 * on secp256k1, plus end-to-end S_3 index-calculus ECDLP solves on toy secp256k1-form curves.
 *
 * Output protocol: tab-delimited key=value records prefixed with "SEMAEV_GP\t"
 * for deterministic parsing by analysis/semaev_groebner_140_160.py.
 */

default(lines, 0);

/* === Named Cryptographic Constants (secp256k1) === */
SECP256K1_P = 2^256 - 2^32 - 977;
SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141;
SECP256K1_A = 0;
SECP256K1_B = 7;
SECP256K1_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798;
SECP256K1_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8;

/* Benchmark & scan parameters */
S4_TIMING_ITERS = 100;
FB_SCAN_MIN_X = 1;
FB_SCAN_MAX_X = 20000;
TOY_EXTRA_RELATIONS = 15;

/* === Utility Helpers === */

bit_length(val) = {
  if (val <= 0, return(0));
  return(logint(val, 2) + 1);
};

count_monoms(poly_expr) = {
  my(v, d, tot = 0, coeff_i);
  if (poly_expr == 0, return(0));
  if (type(poly_expr) != "t_POL", return(1));
  v = variable(poly_expr);
  d = poldegree(poly_expr, v);
  for (i = 0, d,
    coeff_i = polcoeff(poly_expr, i, v);
    if (coeff_i != 0, tot += count_monoms(coeff_i));
  );
  return(tot);
};

max_abs_coeff(poly_expr) = {
  my(v, d, best = 0, coeff_i, sub_max);
  if (poly_expr == 0, return(0));
  if (type(poly_expr) != "t_POL", return(abs(poly_expr)));
  v = variable(poly_expr);
  d = poldegree(poly_expr, v);
  for (i = 0, d,
    coeff_i = polcoeff(poly_expr, i, v);
    if (coeff_i != 0,
      sub_max = max_abs_coeff(coeff_i);
      if (sub_max > best, best = sub_max);
    );
  );
  return(best);
};

/* Serialize all (e1,e2,e3,e4:coeff) terms of a 4-variate polynomial for exact cross-engine verification */
serialize_poly4(poly_expr) = {
  my(terms = List(), c1, c2, c3, c4, d1, d2, d3, d4);
  d1 = poldegree(poly_expr, x1);
  for (e1 = 0, d1,
    c1 = polcoeff(poly_expr, e1, x1);
    if (c1 == 0, next());
    d2 = poldegree(c1, x2);
    for (e2 = 0, d2,
      c2 = polcoeff(c1, e2, x2);
      if (c2 == 0, next());
      d3 = poldegree(c2, x3);
      for (e3 = 0, d3,
        c3 = polcoeff(c2, e3, x3);
        if (c3 == 0, next());
        d4 = poldegree(c3, x4);
        for (e4 = 0, d4,
          c4 = polcoeff(c3, e4, x4);
          if (c4 != 0,
            listput(terms, Str(e1, ",", e2, ",", e3, ",", e4, ":", c4));
          );
        );
      );
    );
  );
  return(strjoin(Vec(terms), ";"));
};

decompress_secp256k1_pubkey(prefix, x_int) = {
  my(x_mod, rhs, y_cand, y_int, parity_needed);
  if (prefix != 2 && prefix != 3, return(0));
  if (x_int < 0 || x_int >= SECP256K1_P, return(0));
  x_mod = Mod(x_int, SECP256K1_P);
  rhs = x_mod^3 + Mod(SECP256K1_B, SECP256K1_P);
  /* p = 3 (mod 4) permits direct Euler square root y = rhs^((p+1)/4) mod p */
  y_cand = rhs^((SECP256K1_P + 1) \ 4);
  if (y_cand^2 != rhs, return(0));
  y_int = lift(y_cand);
  parity_needed = prefix - 2;
  if ((y_int % 2) != parity_needed, y_cand = -y_cand);
  return([x_mod, y_cand]);
};

/* === Semaev Summation Polynomials S_3 and S_4 for y^2 = x^3 + B === */

semaev_s3_expr(u1, u2, u3, b_param) = {
  return(
    (u1 - u2)^2 * u3^2
    - 2 * (u1 * u2 * (u1 + u2) + 2 * b_param) * u3
    + (u1 * u2)^2
    - 4 * b_param * (u1 + u2)
  );
};

/*
 * Section 1: Derive exact symbolic S_3(x1,x2,x3) and
 * S_4(x1,x2,x3,x4) = Res_z(S_3(x1,x2,z), S_3(x3,x4,z)) for secp256k1 (B = 7).
 */
derive_and_audit_s3_s4() = {
  my(S3, S4, t0, t1, s3_ms, s4_single_ms, s4_batch_ms, s3_totdeg, s4_totdeg,
     s3_monoms, s4_monoms, s3_maxc, s4_maxc, s3_sym_ok, s4_sym_ok,
     vars3, vars4, p_vec, perm_vars, eval_check_int, s4_terms_str);

  t0 = getwalltime();
  S3 = semaev_s3_expr(x1, x2, x3, SECP256K1_B);
  t1 = getwalltime();
  s3_ms = t1 - t0;

  t0 = getwalltime();
  S4 = polresultant(
    semaev_s3_expr(x1, x2, z, SECP256K1_B),
    semaev_s3_expr(x3, x4, z, SECP256K1_B),
    z
  );
  t1 = getwalltime();
  s4_single_ms = t1 - t0;

  /* Repeat resultant S4_TIMING_ITERS times for sub-millisecond wall-time resolution */
  t0 = getwalltime();
  for (iter = 1, S4_TIMING_ITERS,
    my(tmp_s4 = polresultant(
      semaev_s3_expr(x1, x2, z, SECP256K1_B),
      semaev_s3_expr(x3, x4, z, SECP256K1_B),
      z
    ));
  );
  t1 = getwalltime();
  s4_batch_ms = t1 - t0;

  s3_totdeg = poldegree(substvec(S3, [x1, x2, x3], [t_hom * x1, t_hom * x2, t_hom * x3]), t_hom);
  s4_totdeg = poldegree(substvec(S4, [x1, x2, x3, x4], [t_hom * x1, t_hom * x2, t_hom * x3, t_hom * x4]), t_hom);
  s3_monoms = count_monoms(S3);
  s4_monoms = count_monoms(S4);
  s3_maxc = max_abs_coeff(S3);
  s4_maxc = max_abs_coeff(S4);

  /* Verify full S_3 (6 permutations) and S_4 (24 permutations) symmetry */
  vars3 = [x1, x2, x3];
  s3_sym_ok = 1;
  for (k = 1, 6,
    p_vec = numtoperm(3, k);
    perm_vars = vector(3, i, vars3[p_vec[i]]);
    if (substvec(S3, vars3, perm_vars) != S3, s3_sym_ok = 0; break);
  );

  vars4 = [x1, x2, x3, x4];
  s4_sym_ok = 1;
  for (k = 1, 24,
    p_vec = numtoperm(4, k);
    perm_vars = vector(4, i, vars4[p_vec[i]]);
    if (substvec(S4, vars4, perm_vars) != S4, s4_sym_ok = 0; break);
  );

  eval_check_int = substvec(S4, [x1, x2, x3, x4], [11, 13, 17, 19]);
  s4_terms_str = serialize_poly4(S4);

  printf(
    "SEMAEV_GP\tSYMBOLIC_S3\tdeg_x1=%d\tdeg_x2=%d\tdeg_x3=%d\ttotal_degree=%d\tmonomial_count=%d\tcontent=%Ps\tmax_abs_coeff=%Ps\tsymmetric_all_6=%d\twall_ms=%d\n",
    poldegree(S3, x1), poldegree(S3, x2), poldegree(S3, x3),
    s3_totdeg, s3_monoms, content(S3), s3_maxc, s3_sym_ok, s3_ms
  );

  printf(
    "SEMAEV_GP\tSYMBOLIC_S4\tdeg_x1=%d\tdeg_x2=%d\tdeg_x3=%d\tdeg_x4=%d\ttotal_degree=%d\tmonomial_count=%d\tcontent=%Ps\tmax_abs_coeff=%Ps\tsymmetric_all_24=%d\tsingle_wall_ms=%d\tbatch_iters=%d\tbatch_wall_ms=%d\teval_11_13_17_19=%Ps\n",
    poldegree(S4, x1), poldegree(S4, x2), poldegree(S4, x3), poldegree(S4, x4),
    s4_totdeg, s4_monoms, content(S4), s4_maxc, s4_sym_ok,
    s4_single_ms, S4_TIMING_ITERS, s4_batch_ms, eval_check_int
  );

  printf("SEMAEV_GP\tSYMBOLIC_S4_TERMS\tterms=%s\n", s4_terms_str);

  return(S4);
};

/*
 * Section 2: Verify S_4 = 0 (mod p) on exact curve identities involving real unsolved
 * pubkeys #140, #145, #150, #155, #160 + negative controls + all C(5,4) quadruples & C(5,3) triples.
 */
eval_s4_mod_p(S4_poly, x_a, x_b, x_c, x_d) = {
  my(val_mod = substvec(
    S4_poly,
    [x1, x2, x3, x4],
    [Mod(x_a, SECP256K1_P), Mod(x_b, SECP256K1_P), Mod(x_c, SECP256K1_P), Mod(x_d, SECP256K1_P)]
  ));
  return(lift(val_mod));
};

verify_s4_on_unsolved_pubkeys(E, G, S4_poly, pub_rows) = {
  my(n_pub = #pub_rows, pts = vector(n_pub), bits_vec = vector(n_pub),
     G2, G3, Qsum, neg_sum, perturbed, val_mod, t0, t1,
     idx_140 = 0, idx_145 = 0, idx_150 = 0, idx_155 = 0, idx_160 = 0);

  for (i = 1, n_pub,
    my(b = pub_rows[i][1], pref = pub_rows[i][2], x_int = pub_rows[i][3], pt);
    pt = decompress_secp256k1_pubkey(pref, x_int);
    if (pt == 0 || !ellisoncurve(E, pt),
      error(Str("Pubkey #", b, " failed secp256k1 curve decompression/verification"));
    );
    pts[i] = pt;
    bits_vec[i] = b;
    if (b == 140, idx_140 = i);
    if (b == 145, idx_145 = i);
    if (b == 150, idx_150 = i);
    if (b == 155, idx_155 = i);
    if (b == 160, idx_160 = i);
    printf(
      "SEMAEV_GP\tUNSOLVED_PUBKEY\tbits=%d\tprefix=%d\ton_curve=1\tx_bits=%d\tx_hex=%064x\ty_hex=%064x\n",
      b, pref, bit_length(x_int), x_int, lift(pt[2])
    );
  );

  if (!idx_140 || !idx_145 || !idx_150 || !idx_155 || !idx_160,
    error("Missing one or more required unsolved pubkeys #140, #145, #150, #155, #160");
  );

  G2 = ellmul(E, G, 2);
  G3 = ellmul(E, G, 3);

  /* Positive identity 1: {Q140, Q145, Q150, -(Q140 + Q145 + Q150)} */
  Qsum = elladd(E, elladd(E, pts[idx_140], pts[idx_145]), pts[idx_150]);
  neg_sum = ellneg(E, Qsum);
  t0 = getwalltime();
  val_mod = eval_s4_mod_p(S4_poly, lift(pts[idx_140][1]), lift(pts[idx_145][1]), lift(pts[idx_150][1]), lift(neg_sum[1]));
  t1 = getwalltime();
  printf("SEMAEV_GP\tS4_IDENTITY\tlabel=Q140_Q145_Q150_negSum\texpected_zero=1\tis_zero=%d\twall_ms=%d\tresidual_hex=%x\n",
         val_mod == 0, t1 - t0, val_mod);

  /* Positive identity 2: {Q145, Q150, Q155, -(Q145 + Q150 + Q155)} */
  Qsum = elladd(E, elladd(E, pts[idx_145], pts[idx_150]), pts[idx_155]);
  neg_sum = ellneg(E, Qsum);
  t0 = getwalltime();
  val_mod = eval_s4_mod_p(S4_poly, lift(pts[idx_145][1]), lift(pts[idx_150][1]), lift(pts[idx_155][1]), lift(neg_sum[1]));
  t1 = getwalltime();
  printf("SEMAEV_GP\tS4_IDENTITY\tlabel=Q145_Q150_Q155_negSum\texpected_zero=1\tis_zero=%d\twall_ms=%d\tresidual_hex=%x\n",
         val_mod == 0, t1 - t0, val_mod);

  /* Positive identity 3: {Q150, Q155, Q160, -(Q150 + Q155 + Q160)} */
  Qsum = elladd(E, elladd(E, pts[idx_150], pts[idx_155]), pts[idx_160]);
  neg_sum = ellneg(E, Qsum);
  t0 = getwalltime();
  val_mod = eval_s4_mod_p(S4_poly, lift(pts[idx_150][1]), lift(pts[idx_155][1]), lift(pts[idx_160][1]), lift(neg_sum[1]));
  t1 = getwalltime();
  printf("SEMAEV_GP\tS4_IDENTITY\tlabel=Q150_Q155_Q160_negSum\texpected_zero=1\tis_zero=%d\twall_ms=%d\tresidual_hex=%x\n",
         val_mod == 0, t1 - t0, val_mod);

  /* Positive identity 4 (shifted): {Q140, G, 2G, -(Q140 + 3G)} */
  Qsum = elladd(E, pts[idx_140], G3);
  neg_sum = ellneg(E, Qsum);
  t0 = getwalltime();
  val_mod = eval_s4_mod_p(S4_poly, lift(pts[idx_140][1]), lift(G[1]), lift(G2[1]), lift(neg_sum[1]));
  t1 = getwalltime();
  printf("SEMAEV_GP\tS4_IDENTITY\tlabel=Q140_G_2G_negQ140p3G\texpected_zero=1\tis_zero=%d\twall_ms=%d\tresidual_hex=%x\n",
         val_mod == 0, t1 - t0, val_mod);

  /* Positive identity 5 (shifted #160): {Q160, G, 2G, -(Q160 + 3G)} */
  Qsum = elladd(E, pts[idx_160], G3);
  neg_sum = ellneg(E, Qsum);
  t0 = getwalltime();
  val_mod = eval_s4_mod_p(S4_poly, lift(pts[idx_160][1]), lift(G[1]), lift(G2[1]), lift(neg_sum[1]));
  t1 = getwalltime();
  printf("SEMAEV_GP\tS4_IDENTITY\tlabel=Q160_G_2G_negQ160p3G\texpected_zero=1\tis_zero=%d\twall_ms=%d\tresidual_hex=%x\n",
         val_mod == 0, t1 - t0, val_mod);

  /* Negative control 1 (perturbed): {Q140, Q145, Q150, -(Q140 + Q145 + Q150) + G} */
  Qsum = elladd(E, elladd(E, pts[idx_140], pts[idx_145]), pts[idx_150]);
  perturbed = elladd(E, ellneg(E, Qsum), G);
  t0 = getwalltime();
  val_mod = eval_s4_mod_p(S4_poly, lift(pts[idx_140][1]), lift(pts[idx_145][1]), lift(pts[idx_150][1]), lift(perturbed[1]));
  t1 = getwalltime();
  printf("SEMAEV_GP\tS4_IDENTITY\tlabel=NEGCTRL_Q140_Q145_Q150_perturbedG\texpected_zero=0\tis_zero=%d\twall_ms=%d\tresidual_hex=%x\n",
         val_mod == 0, t1 - t0, val_mod);

  /* Negative controls & direct 4-term linear-relation screen across all C(5,4)=5 real unsolved quadruples */
  for (i = 1, n_pub,
    for (j = i + 1, n_pub,
      for (k = j + 1, n_pub,
        for (l = k + 1, n_pub,
          t0 = getwalltime();
          val_mod = eval_s4_mod_p(S4_poly, lift(pts[i][1]), lift(pts[j][1]), lift(pts[k][1]), lift(pts[l][1]));
          t1 = getwalltime();
          printf("SEMAEV_GP\tS4_QUADRUPLE_SCREEN\ttuple=%d_%d_%d_%d\tis_zero=%d\twall_ms=%d\tresidual_bits=%d\n",
                 bits_vec[i], bits_vec[j], bits_vec[k], bits_vec[l], val_mod == 0, t1 - t0, bit_length(val_mod));
        );
      );
    );
  );

  /* Direct 3-term linear-relation screen across all C(5,3)=10 real unsolved triples via S_3 */
  for (i = 1, n_pub,
    for (j = i + 1, n_pub,
      for (k = j + 1, n_pub,
        my(xa = Mod(lift(pts[i][1]), SECP256K1_P),
           xb = Mod(lift(pts[j][1]), SECP256K1_P),
           xc = Mod(lift(pts[k][1]), SECP256K1_P),
           res3 = lift(semaev_s3_expr(xa, xb, xc, Mod(SECP256K1_B, SECP256K1_P))));
        printf("SEMAEV_GP\tS3_TRIPLE_SCREEN\ttuple=%d_%d_%d\tis_zero=%d\tresidual_bits=%d\n",
               bits_vec[i], bits_vec[j], bits_vec[k], res3 == 0, bit_length(res3));
      );
    );
  );

  return(pts);
};

/*
 * Section 3: Direct PARI/GP S_3 factor-base decomposition scan on real #140..#160.
 * For each valid x1 in [1, 20000] with (x1^3 + 7) QR mod p, solve the quadratic
 * S_3(x1, x, x(Q_b)) = 0 (mod p) via polrootsmod for exact 2-point decompositions.
 */
run_s3_factor_base_scan(E, pub_rows, pts) = {
  my(fb_list = List(), fb_vec, fb_size, t0, t1, fb_build_ms, exp_sqrt = (SECP256K1_P + 1) \ 4);

  t0 = getwalltime();
  for (x1_cand = FB_SCAN_MIN_X, FB_SCAN_MAX_X,
    if (kronecker(x1_cand^3 + SECP256K1_B, SECP256K1_P) == 1,
      listput(fb_list, x1_cand);
    );
  );
  fb_vec = Vec(fb_list);
  fb_size = #fb_vec;
  t1 = getwalltime();
  fb_build_ms = t1 - t0;

  printf("SEMAEV_GP\tS3_FB_META\tx_min=%d\tx_max=%d\tvalid_fb_points=%d\tbuild_wall_ms=%d\n",
         FB_SCAN_MIN_X, FB_SCAN_MAX_X, fb_size, fb_build_ms);

  for (idx = 1, #pub_rows,
    my(b = pub_rows[idx][1], Q_pt = pts[idx], xQ = lift(Q_pt[1]),
       min_x2 = SECP256K1_P, best_x1 = 0, roots_tested = 0, quadratics_solved = 0,
       full_fb_hits = 0, ts0, ts1, x1_val, c2, c1, c0, roots_vec, r_val,
       s3_check, y1_mod, y2_mod, P1, P2, group_eq_ok, sign_pattern);

    ts0 = getwalltime();
    for (i = 1, fb_size,
      x1_val = fb_vec[i];
      if (x1_val == xQ, next());
      c2 = Mod(x1_val - xQ, SECP256K1_P)^2;
      c1 = Mod(-2 * (x1_val * xQ * (x1_val + xQ) + 2 * SECP256K1_B), SECP256K1_P);
      c0 = Mod((x1_val * xQ)^2 - 4 * SECP256K1_B * (x1_val + xQ), SECP256K1_P);
      roots_vec = lift(polrootsmod(c2 * x^2 + c1 * x + c0, SECP256K1_P));
      quadratics_solved++;
      for (j = 1, #roots_vec,
        r_val = roots_vec[j];
        roots_tested++;
        if (r_val <= FB_SCAN_MAX_X, full_fb_hits++);
        if (r_val < min_x2,
          min_x2 = r_val;
          best_x1 = x1_val;
        );
      );
    );
    ts1 = getwalltime();

    /* Cryptographically verify the smallest-x2 decomposition on secp256k1 */
    s3_check = lift(semaev_s3_expr(
      Mod(best_x1, SECP256K1_P),
      Mod(min_x2, SECP256K1_P),
      Mod(xQ, SECP256K1_P),
      Mod(SECP256K1_B, SECP256K1_P)
    ));
    y1_mod = (Mod(best_x1, SECP256K1_P)^3 + Mod(SECP256K1_B, SECP256K1_P))^exp_sqrt;
    y2_mod = (Mod(min_x2, SECP256K1_P)^3 + Mod(SECP256K1_B, SECP256K1_P))^exp_sqrt;
    P1 = [Mod(best_x1, SECP256K1_P), y1_mod];
    P2 = [Mod(min_x2, SECP256K1_P), y2_mod];
    group_eq_ok = 0;
    sign_pattern = "NONE";
    if (elladd(E, P1, P2) == Q_pt, group_eq_ok = 1; sign_pattern = "+P1+P2");
    if (!group_eq_ok && elladd(E, P1, ellneg(E, P2)) == Q_pt, group_eq_ok = 1; sign_pattern = "+P1-P2");
    if (!group_eq_ok && elladd(E, ellneg(E, P1), P2) == Q_pt, group_eq_ok = 1; sign_pattern = "-P1+P2");
    if (!group_eq_ok && elladd(E, ellneg(E, P1), ellneg(E, P2)) == Q_pt, group_eq_ok = 1; sign_pattern = "-P1-P2");

    printf(
      "SEMAEV_GP\tS3_FB_SCAN\tbits=%d\tvalid_fb_points=%d\tquadratics_solved=%d\troots_tested=%d\tfull_fb_hits=%d\tbest_x1=%d\tmin_x2_bits=%d\tmin_x2_hex=%064x\ts3_residual_zero=%d\tgroup_eq_verified=%d\tsign_pattern=%s\twall_ms=%d\n",
      b, fb_size, quadratics_solved, roots_tested, full_fb_hits,
      best_x1, bit_length(min_x2), min_x2, s3_check == 0, group_eq_ok, sign_pattern, ts1 - ts0
    );
  );
};

/*
 * Section 4: End-to-end pure Semaev S_3 Index Calculus ECDLP solver on prime-order
 * toy secp256k1-form curves y^2 = x^3 + 7 (mod p_k) with p_k ~ 2^14, 2^17, 2^20.
 * Zero brute force / zero Kangaroo: pure S_3 factor-base decomposition + exact linear algebra mod n_k.
 */
solve_toy_curve_semaev_s3(target_bits, p_k, expected_n_k, fb_bound_B, k_secret, rng_seed) = {
  my(E_k, n_k, trace_t, p_prime_ok, n_prime_ok, non_anom_ok, exp_sqrt,
     G_k, Q_k, fb_x, fb_y, x_to_idx, F_sz,
     t0, t1, t2, t3, rels, seen_xR, trials, s3_evals, target_rels,
     a_cur, b_cur, R_pt, xR, x1_v, x2_v, dx, c2, c1, c0, disc, sd, inv2c2,
     r1, r2, found, j_idx, P1, P2, s1, s2, M_rels, A_mat, avec, bvec,
     K_mat, rank_A, active_cols, col_used, k_found, nondeg_cnt, agree_cnt,
     support_sz, v_col, num_val, den_val, k_cand, verify_kG, verify_match,
     s3_rel_ok_cnt = 0);

  p_prime_ok = isprime(p_k);
  E_k = ellinit([0, 0, 0, 0, SECP256K1_B], p_k);
  n_k = ellcard(E_k);
  n_prime_ok = isprime(n_k);
  non_anom_ok = (n_k != p_k);
  trace_t = p_k + 1 - n_k;
  if (!p_prime_ok || !n_prime_ok || n_k != expected_n_k || !non_anom_ok,
    error(Str("Toy curve validation failed for bits=", target_bits, " p=", p_k, " n=", n_k));
  );

  setrand(rng_seed);
  exp_sqrt = (p_k + 1) \ 4;

  /* Choose generator G strictly outside the factor base (x(G) > B) */
  for (gx = fb_bound_B + 1, p_k - 1,
    if (kronecker(gx^3 + SECP256K1_B, p_k) == 1,
      my(gy = lift(Mod(gx^3 + SECP256K1_B, p_k)^exp_sqrt));
      G_k = [Mod(gx, p_k), Mod(gy, p_k)];
      break;
    );
  );
  Q_k = ellmul(E_k, G_k, k_secret);

  t0 = getwalltime();
  fb_x = List();
  fb_y = List();
  x_to_idx = Map();
  for (xv = 0, fb_bound_B,
    my(rhs = (xv^3 + SECP256K1_B) % p_k);
    if (rhs == 0 || kronecker(rhs, p_k) == 1,
      my(yv = lift(Mod(rhs, p_k)^exp_sqrt));
      /* Canonicalize y <= p/2 so P and -P share one factor-base index */
      if (yv > p_k \ 2, yv = p_k - yv);
      listput(fb_x, xv);
      listput(fb_y, yv);
      mapput(x_to_idx, xv, #fb_x);
    );
  );
  F_sz = #fb_x;
  t1 = getwalltime();

  rels = List();
  seen_xR = Map();
  trials = 0;
  s3_evals = 0;
  target_rels = F_sz + TOY_EXTRA_RELATIONS;

  while (#rels < target_rels,
    a_cur = 1 + random(n_k - 1);
    b_cur = 1 + random(n_k - 1);
    R_pt = elladd(E_k, ellmul(E_k, G_k, a_cur), ellmul(E_k, Q_k, b_cur));
    if (#R_pt == 1, next());
    xR = lift(R_pt[1]);
    if (mapisdefined(seen_xR, xR), next());
    trials++;
    for (i = 1, F_sz,
      x1_v = fb_x[i];
      if (x1_v == xR, next());
      s3_evals++;
      /* Solve S_3(x1_v, X, xR) = c2*X^2 + c1*X + c0 = 0 (mod p_k) via exact quadratic root mod p_k */
      dx = (x1_v - xR) % p_k;
      c2 = (dx * dx) % p_k;
      c1 = (-2 * (((x1_v * xR) % p_k) * ((x1_v + xR) % p_k) + 2 * SECP256K1_B)) % p_k;
      c0 = (((x1_v * xR) % p_k)^2 - 4 * SECP256K1_B * (x1_v + xR)) % p_k;
      disc = (c1 * c1 - 4 * c2 * c0) % p_k;
      sd = lift(Mod(disc, p_k)^exp_sqrt);
      inv2c2 = lift(Mod(2 * c2, p_k)^(-1));
      r1 = ((-c1 + sd) * inv2c2) % p_k;
      r2 = ((-c1 - sd) * inv2c2) % p_k;
      found = 0;
      if (r1 <= fb_bound_B && mapisdefined(x_to_idx, r1, &j_idx), x2_v = r1; found = 1);
      if (!found && r2 <= fb_bound_B && mapisdefined(x_to_idx, r2, &j_idx), x2_v = r2; found = 1);
      if (found,
        my(s3_chk = lift(semaev_s3_expr(
          Mod(x1_v, p_k), Mod(x2_v, p_k), Mod(xR, p_k), Mod(SECP256K1_B, p_k)
        )));
        if (s3_chk != 0, error("Toy S_3 relation failed S_3 == 0 check"));
        P1 = [Mod(x1_v, p_k), Mod(fb_y[i], p_k)];
        P2 = [Mod(x2_v, p_k), Mod(fb_y[j_idx], p_k)];
        s1 = 0; s2 = 0;
        if (elladd(E_k, P1, P2) == R_pt, s1 = 1; s2 = 1);
        if (s1 == 0 && elladd(E_k, P1, ellneg(E_k, P2)) == R_pt, s1 = 1; s2 = -1);
        if (s1 == 0 && elladd(E_k, ellneg(E_k, P1), P2) == R_pt, s1 = -1; s2 = 1);
        if (s1 == 0 && elladd(E_k, ellneg(E_k, P1), ellneg(E_k, P2)) == R_pt, s1 = -1; s2 = -1);
        if (s1 != 0,
          s3_rel_ok_cnt++;
          mapput(seen_xR, xR, 1);
          listput(rels, [a_cur, b_cur, i, s1, j_idx, s2]);
          break;
        );
      );
    );
  );
  t2 = getwalltime();

  M_rels = #rels;
  A_mat = matrix(F_sz, M_rels, r_i, c_j, Mod(0, n_k));
  avec = vector(M_rels);
  bvec = vector(M_rels);
  col_used = vector(F_sz, idx, 0);
  for (r = 1, M_rels,
    my(rel = rels[r]);
    avec[r] = Mod(rel[1], n_k);
    bvec[r] = Mod(rel[2], n_k);
    A_mat[rel[3], r] += Mod(rel[4], n_k);
    A_mat[rel[5], r] += Mod(rel[6], n_k);
    col_used[rel[3]] = 1;
    col_used[rel[5]] = 1;
  );
  active_cols = sum(idx = 1, F_sz, col_used[idx]);
  K_mat = matker(A_mat);
  rank_A = M_rels - #K_mat;
  t3 = getwalltime();

  k_found = -1;
  nondeg_cnt = 0;
  agree_cnt = 0;
  support_sz = 0;
  for (col = 1, #K_mat,
    v_col = K_mat[, col];
    num_val = avec * v_col;
    den_val = bvec * v_col;
    if (den_val != 0,
      nondeg_cnt++;
      k_cand = lift(-num_val / den_val);
      if (k_found == -1,
        k_found = k_cand;
        support_sz = sum(idx = 1, M_rels, if (v_col[idx] != 0, 1, 0));
      );
      if (k_cand == k_found, agree_cnt++);
    );
  );

  verify_match = (k_found == k_secret);
  verify_kG = (k_found > 0 && ellmul(E_k, G_k, k_found) == Q_k);

  printf(
    "SEMAEV_GP\tTOY_INDEX_CALCULUS\tbits=%d\tp=%d\tn=%d\ttrace=%d\tp_prime=%d\tn_prime=%d\tnon_anomalous=%d\tB=%d\tfb_size=%d\tgx=%d\tqx=%d\tg_outside_fb=%d\tq_outside_fb=%d\trelations=%d\ts3_verified_rels=%d\ttrials=%d\ts3_evals=%d\tactive_fb_cols=%d\tmatrix_rank=%d\tkernel_dim=%d\tnondeg_ker_vecs=%d\tagreeing_ker_vecs=%d\tsolving_support=%d\tk_secret=%d\tk_found=%d\tmatch_secret=%d\tverify_kG_eq_Q=%d\tfb_ms=%d\trel_ms=%d\tla_ms=%d\ttotal_ms=%d\n",
    target_bits, p_k, n_k, trace_t, p_prime_ok, n_prime_ok, non_anom_ok,
    fb_bound_B, F_sz, lift(G_k[1]), lift(Q_k[1]),
    lift(G_k[1]) > fb_bound_B, lift(Q_k[1]) > fb_bound_B,
    M_rels, s3_rel_ok_cnt, trials, s3_evals, active_cols, rank_A, #K_mat,
    nondeg_cnt, agree_cnt, support_sz, k_secret, k_found,
    verify_match, verify_kG, t1 - t0, t2 - t1, t3 - t2, t3 - t0
  );
};

run_all_semaev_140_160(pub_rows) = {
  my(E, G, S4_poly, pts);
  E = ellinit([Mod(0, SECP256K1_P), Mod(0, SECP256K1_P), Mod(0, SECP256K1_P), Mod(SECP256K1_A, SECP256K1_P), Mod(SECP256K1_B, SECP256K1_P)]);
  G = [Mod(SECP256K1_GX, SECP256K1_P), Mod(SECP256K1_GY, SECP256K1_P)];
  if (!ellisoncurve(E, G), error("secp256k1 generator G failed curve verification"));

  S4_poly = derive_and_audit_s3_s4();
  pts = verify_s4_on_unsolved_pubkeys(E, G, S4_poly, pub_rows);
  run_s3_factor_base_scan(E, pub_rows, pts);

  /* Three verified prime-order secp256k1-form curves y^2 = x^3 + 7 (mod p_k), p_k = 7 (mod 12) */
  solve_toy_curve_semaev_s3(14, 16879,   17107,   160, 12743,  1401);
  solve_toy_curve_semaev_s3(17, 131251,  130579,  320, 95413,  1701);
  solve_toy_curve_semaev_s3(20, 1048783, 1050337, 520, 719351, 2001);

  printf("SEMAEV_GP\tDONE\tstatus=OK\n");
};
