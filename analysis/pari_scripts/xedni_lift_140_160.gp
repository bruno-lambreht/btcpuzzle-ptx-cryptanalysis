/*
 * xedni_lift_140_160.gp
 * Concrete Silverman Xedni Calculus lifts, CM Frobenius / modular-polynomial
 * isogeny volcano audit (l = 2, 3, 5, 7, 11, 13), Smart p-adic lift obstruction,
 * and Cheon / pairing group audits strictly on unsolved Bitcoin Puzzles #140-#160.
 *
 * Output protocol: tab-delimited structured records prefixed with "XEDNI_AUDIT\t".
 */

default(lines, 0);

/* === Named Cryptographic Constants (secp256k1) === */
SECP256K1_P = 2^256 - 2^32 - 977;
SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141;
SECP256K1_A = 0;
SECP256K1_B = 7;
SECP256K1_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798;
SECP256K1_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8;
SECP256K1_GLV_BETA = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE;
SECP256K1_GLV_LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72;

ISOGENY_PRIMES = [2, 3, 5, 7, 11, 13];
EMBEDDING_SCAN_LIMIT = 1000;
SMALL_MUL_SCAN_LIMIT = 256;
CRT_SMALL_MODULUS = 210; /* 2 * 3 * 5 * 7 for Silverman Mestre-biased CRT lift */
TOY_PRIME = 163;         /* p = 1 (mod 3), p = 3 (mod 4), y^2 = x^3 + 7 has prime order 139 */
TOY_PRIME_2 = 991;       /* 10-bit secp256k1-type prime: y^2 = x^3 + 7 has prime order 1009 */
TOY_XEDNI_TRIALS = 10;
TOY_XEDNI_TRIALS_P2 = 5;
ANOMALOUS_CTRL_PRIME = 127; /* y^2 = x^3 + 7 mod 127 is anomalous (#E == 127, t == 1) */
ANOMALOUS_CTRL_SCALAR = 42;
SMART_TEST_SCALAR = 1337;
HEIGHT_REGULATOR_ZERO_TOL = 1e-20;

/* === Utility Helpers === */

bit_length(val) = {
  my(av = abs(val));
  if (av == 0, return(0));
  return(logint(av, 2) + 1);
};

center_lift(val_mod, modulus) = {
  my(v = lift(val_mod));
  if (2 * v > modulus, v -= modulus);
  return(v);
};

rational_log2_abs(q) = {
  if (q == 0, return(0.0));
  return(log(abs(q * 1.0)) / log(2.0));
};

format_factorization(fac_mat) = {
  my(n_rows = matsize(fac_mat)[1], parts = vector(n_rows));
  if (n_rows == 0, return("1^1"));
  for (i = 1, n_rows,
    parts[i] = Str(fac_mat[i, 1], "^", fac_mat[i, 2]);
  );
  return(strjoin(parts, "*"));
};

all_factors_prime(fac_mat) = {
  my(n_rows = matsize(fac_mat)[1]);
  for (i = 1, n_rows,
    if (!isprime(fac_mat[i, 1]), return(0));
  );
  return(1);
};

decompress_pubkey(prefix, x_int) = {
  my(x_mod, rhs, y_cand, y_int, parity_needed);
  if (prefix != 2 && prefix != 3, return(0));
  if (x_int < 0 || x_int >= SECP256K1_P, return(0));
  x_mod = Mod(x_int, SECP256K1_P);
  rhs = x_mod^3 + Mod(SECP256K1_B, SECP256K1_P);
  /* p = 3 (mod 4) yields direct Euler square root y = rhs^((p+1)/4) mod p */
  y_cand = rhs^((SECP256K1_P + 1) \ 4);
  if (y_cand^2 != rhs, return(0));
  y_int = lift(y_cand);
  parity_needed = prefix - 2;
  if ((y_int % 2) != parity_needed, y_cand = -y_cand);
  return([x_mod, y_cand]);
};

rat_mod_p(q, p) = {
  my(num = numerator(q), den = denominator(q));
  if (gcd(den, p) != 1, return(-1));
  return(Mod(num, p) / Mod(den, p));
};

/*
 * Exact Nagell birational transformation from a smooth ternary cubic
 *   C(U, V, W) = c210*U^2*V + c201*U^2*W + c120*U*V^2 + c021*V^2*W
 *              + c102*U*W^2 + c012*V*W^2 + c111*U*V*W = 0
 * passing through O = [1:0:0], [0:1:0], [0:0:1], [1:1:1] (so c111 = -sum others)
 * to a Weierstrass curve E_nagell and explicit point map phi(pt).
 */
nagell_cubic_to_weierstrass(c210, c201, c120, c021, c102, c012, c111) = {
  my(U = 'U, V1 = 'V1, W1 = 'W1, U1 = 'U1, U2 = 'U2, X = 'X, Y = 'Y,
     W_sub, F1, b0, d0, F2, c_v2u, c_v2w, gam, F3, Faff,
     co_XY2, co_XY, co_Y, co_X2, co_X, co_1, s, a1, a2, a3, a4, a6);
  if (c201 == 0, error("Degenerate Nagell cubic: c201 == 0"));
  W_sub = (W1 - c210 * V1) / c201;
  F1 = (c210 * U^2 * V1 + c201 * U^2 * W_sub + c120 * U * V1^2
        + c021 * V1^2 * W_sub + c102 * U * W_sub^2 + c012 * V1 * W_sub^2
        + c111 * U * V1 * W_sub) * c201^2;
  b0 = polcoef(polcoef(subst(F1, W1, 0), 2, V1), 1, U);
  d0 = polcoef(polcoef(subst(F1, W1, 0), 3, V1), 0, U);
  if (b0 == 0, error("Degenerate Nagell cubic: b0 == 0"));
  F2 = subst(F1, U, (U1 - d0 * V1) / b0) * b0^2;
  c_v2u = polcoef(polcoef(F2, 2, V1), 1, U1);
  c_v2w = polcoef(polcoef(F2, 2, V1), 1, W1);
  if (c_v2u == 0, error("Degenerate Nagell cubic: c_v2u == 0"));
  gam = c_v2w / c_v2u;
  F3 = subst(F2, U1, U2 - gam * W1);
  Faff = subst(subst(subst(F3, W1, 1), U2, X), V1, Y);
  co_XY2 = polcoef(polcoef(Faff, 2, Y), 1, X);
  co_XY  = polcoef(polcoef(Faff, 1, Y), 1, X);
  co_Y   = polcoef(polcoef(Faff, 1, Y), 0, X);
  co_X2  = polcoef(polcoef(Faff, 0, Y), 2, X);
  co_X   = polcoef(polcoef(Faff, 0, Y), 1, X);
  co_1   = polcoef(polcoef(Faff, 0, Y), 0, X);
  if (Faff - (co_XY2 * X * Y^2 + (co_XY * X + co_Y) * Y + (co_X2 * X^2 + co_X * X + co_1)) != 0,
    error("Nagell reduction left unexpected monomials");
  );
  s = -co_XY2 * co_X2;
  if (s == 0, error("Degenerate Nagell scaling: s == 0"));
  a1 = co_XY;
  a2 = -co_XY2 * co_X;
  a3 = s * co_Y;
  a4 = -s * co_XY2 * co_1;
  a6 = 0;
  return([[a1, a2, a3, a4, a6], [c210, c201, b0, d0, gam, co_XY2, s]]);
};

map_cubic_point_nagell(pt, params) = {
  my(U = pt[1], V = pt[2], W = pt[3],
     c210 = params[1], c201 = params[2], b0 = params[3], d0 = params[4],
     gam = params[5], co_XY2 = params[6], s = params[7],
     W1, V1, U1, U2, X, Y, Xh, Yh);
  W1 = c210 * V + c201 * W;
  if (W1 == 0, return([0]));
  V1 = V;
  U1 = b0 * U + d0 * V1;
  U2 = U1 + gam * W1;
  X = U2 / W1;
  Y = V1 / W1;
  Xh = s * X;
  Yh = s * co_XY2 * X * Y;
  return([Xh, Yh]);
};

/*
 * Computes M in GL_3(F_p) mapping [1:0:0], [0:1:0], [0:0:1], [1:1:1]
 * onto four projective points P1..P4 on E(F_p) (each given as [x, y]).
 * Returns [M, c_vec] where c_vec = [c210, c201, c120, c021, c102, c012, c111] mod p.
 */
pgl3_frame_and_cubic_mod_p(pts4, p, b_curve) = {
  my(A3, rhs4, scales, M, U = 'U, V = 'V, W = 'W, Xp, Yp, Zp, Fp,
     c300, c030, c003, c210, c201, c120, c021, c102, c012, c111);
  A3 = matrix(3, 3);
  for (j = 1, 3,
    A3[1, j] = pts4[j][1];
    A3[2, j] = pts4[j][2];
    A3[3, j] = Mod(1, p);
  );
  if (matdet(A3) == 0, error("First 3 projective points are collinear mod p"));
  rhs4 = [pts4[4][1], pts4[4][2], Mod(1, p)]~;
  scales = matsolve(A3, rhs4);
  if (scales[1] == 0 || scales[2] == 0 || scales[3] == 0,
    error("Points not in general position mod p");
  );
  M = matrix(3, 3);
  for (j = 1, 3,
    M[1, j] = A3[1, j] * scales[j];
    M[2, j] = A3[2, j] * scales[j];
    M[3, j] = A3[3, j] * scales[j];
  );
  Xp = M[1, 1] * U + M[1, 2] * V + M[1, 3] * W;
  Yp = M[2, 1] * U + M[2, 2] * V + M[2, 3] * W;
  Zp = M[3, 1] * U + M[3, 2] * V + M[3, 3] * W;
  Fp = Yp^2 * Zp - Xp^3 - Mod(b_curve, p) * Zp^3;
  c300 = polcoef(Fp, 3, U);
  c030 = polcoef(Fp, 3, V);
  c003 = polcoef(Fp, 3, W);
  if (c300 != 0 || c030 != 0 || c003 != 0,
    error("Transformed cubic failed to vanish at frame vertices");
  );
  c210 = polcoef(polcoef(Fp, 2, U), 1, V);
  c201 = polcoef(polcoef(Fp, 2, U), 1, W);
  c120 = polcoef(polcoef(Fp, 1, U), 2, V);
  c021 = polcoef(polcoef(Fp, 0, U), 2, V);
  c021 = polcoef(c021, 1, W);
  c102 = polcoef(polcoef(Fp, 1, U), 2, W);
  c012 = polcoef(polcoef(Fp, 0, U), 1, V);
  c012 = polcoef(c012, 2, W);
  c111 = polcoef(polcoef(polcoef(Fp, 1, U), 1, V), 1, W);
  if (c210 + c201 + c120 + c021 + c102 + c012 + c111 != 0,
    error("Transformed cubic failed to vanish at [1:1:1]");
  );
  return([M, [c210, c201, c120, c021, c102, c012, c111]]);
};

eval_cubic_7(cvec, pt) = {
  my(U = pt[1], V = pt[2], W = pt[3]);
  return(cvec[1] * U^2 * V + cvec[2] * U^2 * W + cvec[3] * U * V^2
       + cvec[4] * V^2 * W + cvec[5] * U * W^2 + cvec[6] * V * W^2
       + cvec[7] * U * V * W);
};

/* === Module 1: Target Verification, Pairing & Small-Multiplier Screen === */

audit_targets_and_group_checks(E, G, target_rows) = {
  my(n_tgt = #target_rows, Q_list = vector(n_tgt), bits_list = vector(n_tgt),
     row, bits, prefix, x_int, Q, on_c, ord_ok, glv_ok, leg, cub_char, wp_val,
     gcd_n_pm1, small_emb_found, cur_pow, f_nm1, f_np1, ord_p, emb_idx,
     pair_hits = 0, pair_checks = 0, beta_m = Mod(SECP256K1_GLV_BETA, SECP256K1_P),
     beta2_m = beta_m^2, cQ, neg_cQ, psi_cQ, psi2_cQ);

  for (i = 1, n_tgt,
    row = target_rows[i];
    bits = row[1];
    prefix = row[2];
    x_int = row[3];
    Q = decompress_pubkey(prefix, x_int);
    if (Q == 0, error("Failed to decompress target pubkey for #", bits));
    on_c = ellisoncurve(E, Q);
    ord_ok = (Q != [0]) && (ellmul(E, Q, SECP256K1_N) == [0]);
    glv_ok = (ellmul(E, Q, SECP256K1_GLV_LAMBDA) == [beta_m * Q[1], Q[2]]);
    leg = kronecker(lift(Q[1]), SECP256K1_P);
    cub_char = lift(Q[1]^((SECP256K1_P - 1) \ 3));
    wp_val = lift(ellweilpairing(E, G, Q, SECP256K1_N));
    Q_list[i] = Q;
    bits_list[i] = bits;
    printf("XEDNI_AUDIT\tTARGET_VERIFY\tbits=%d\ton_curve=%d\tfull_order_n=%d\tglv_endo_ok=%d\tlegendre_x=%d\tcubic_char_is_1=%d\tweil_pairing_G_Q=%d\tx_hex=%x\ty_hex=%x\n",
      bits, on_c, ord_ok, glv_ok, leg, (cub_char == 1), wp_val, lift(Q[1]), lift(Q[2]));
  );

  /* Pairwise small-multiplier scan Q_j == +-psi^r(c * Q_i) for 1 <= c <= 256 */
  for (i = 1, n_tgt,
    cQ = [0];
    for (c = 1, SMALL_MUL_SCAN_LIMIT,
      cQ = elladd(E, cQ, Q_list[i]);
      neg_cQ = ellneg(E, cQ);
      psi_cQ = [beta_m * cQ[1], cQ[2]];
      psi2_cQ = [beta2_m * cQ[1], cQ[2]];
      for (j = i + 1, n_tgt,
        pair_checks += 6;
        if (Q_list[j][1] == cQ[1] || Q_list[j][1] == psi_cQ[1] || Q_list[j][1] == psi2_cQ[1],
          pair_hits += 1;
        );
      );
    );
  );

  /* Complete n - 1 and n + 1 factorizations + exact embedding degree + Weil/Tate checks */
  f_nm1 = factor(SECP256K1_N - 1);
  f_np1 = factor(SECP256K1_N + 1);
  gcd_n_pm1 = gcd(SECP256K1_N, SECP256K1_P - 1);
  small_emb_found = 0;
  cur_pow = Mod(1, SECP256K1_N);
  for (k = 1, EMBEDDING_SCAN_LIMIT,
    cur_pow *= Mod(SECP256K1_P, SECP256K1_N);
    if (cur_pow == 1,
      small_emb_found = k;
      break;
    );
  );
  ord_p = znorder(Mod(SECP256K1_P, SECP256K1_N), f_nm1);
  emb_idx = (SECP256K1_N - 1) \ ord_p;

  printf("XEDNI_AUDIT\tGROUP_ORDER_PROOFS\tgcd_n_pm1=%d\tsmall_emb_le_1000=%d\temb_degree=%d\temb_degree_bits=%d\temb_index=%d\tnm1_all_prime=%d\tnm1_fac=%s\tnp1_all_prime=%d\tnp1_fac=%s\tpair_scan_limit=%d\tpair_checks=%d\tpair_hits=%d\n",
    gcd_n_pm1, small_emb_found, ord_p, bit_length(ord_p), emb_idx,
    all_factors_prime(f_nm1), format_factorization(f_nm1),
    all_factors_prime(f_np1), format_factorization(f_np1),
    SMALL_MUL_SCAN_LIMIT, pair_checks, pair_hits);

  return([Q_list, bits_list, f_nm1]);
};

/* === Module 2A: Exact Direct Weierstrass Lifts of Real #140-#160 Points (r = 1..5) === */

run_one_direct_weierstrass_lift(label, pts, r) = {
  my(t0, Xs, Ys, Rs, M, c_sol, c1, c2, c3, c4, c6, a_vec, Et,
     all_on, mod_p_ok, j_mod_p_ok, max_ai_num_bits, max_ai_den_bits,
     D, disc_q, disc_num_bits, disc_den_bits, disc_height_bits, disc_log2,
     u_crt, a_int_vec, Et_int, int_all_on, int_mod_p_ok, int_max_ai_bits, int_disc_bits, t1);

  t0 = getwalltime();
  Xs = vector(r, i, center_lift(pts[i][1], SECP256K1_P));
  Ys = vector(r, i, center_lift(pts[i][2], SECP256K1_P));
  Rs = vector(r, i, (Ys[i]^2 - Xs[i]^3 - SECP256K1_B) / SECP256K1_P);

  /*
   * Exact linear system for a_k = p*c_k (a_6 = 7 + p*c_6):
   *   c6 + X_i*c4 + X_i^2*c2 - Y_i*c3 - X_i*Y_i*c1 = R_i
   * Column order chosen by increasing model complexity as r grows from 1 to 5.
   */
  M = matrix(r, r);
  for (i = 1, r,
    M[i, 1] = 1;
    if (r >= 2, M[i, 2] = Xs[i]);
    if (r >= 3, M[i, 3] = Xs[i]^2);
    if (r >= 4, M[i, 4] = -Ys[i]);
    if (r >= 5, M[i, 5] = -Xs[i] * Ys[i]);
  );
  c_sol = matsolve(M, Rs~);
  c6 = c_sol[1];
  c4 = if (r >= 2, c_sol[2], 0);
  c2 = if (r >= 3, c_sol[3], 0);
  c3 = if (r >= 4, c_sol[4], 0);
  c1 = if (r >= 5, c_sol[5], 0);

  a_vec = [SECP256K1_P * c1, SECP256K1_P * c2, SECP256K1_P * c3, SECP256K1_P * c4, SECP256K1_B + SECP256K1_P * c6];
  Et = ellinit(a_vec);

  all_on = 1;
  for (i = 1, r,
    if (!ellisoncurve(Et, [Xs[i], Ys[i]]), all_on = 0);
  );

  D = 1;
  max_ai_num_bits = 0;
  max_ai_den_bits = 0;
  for (k = 1, 5,
    D = lcm(D, denominator(a_vec[k]));
    max_ai_num_bits = max(max_ai_num_bits, bit_length(numerator(a_vec[k])));
    max_ai_den_bits = max(max_ai_den_bits, bit_length(denominator(a_vec[k])));
  );

  mod_p_ok = (gcd(D, SECP256K1_P) == 1)
    && (rat_mod_p(a_vec[1], SECP256K1_P) == 0)
    && (rat_mod_p(a_vec[2], SECP256K1_P) == 0)
    && (rat_mod_p(a_vec[3], SECP256K1_P) == 0)
    && (rat_mod_p(a_vec[4], SECP256K1_P) == 0)
    && (rat_mod_p(a_vec[5], SECP256K1_P) == Mod(SECP256K1_B, SECP256K1_P));
  j_mod_p_ok = (rat_mod_p(Et.j, SECP256K1_P) == 0);

  disc_q = Et.disc;
  disc_num_bits = bit_length(numerator(disc_q));
  disc_den_bits = bit_length(denominator(disc_q));
  disc_height_bits = max(disc_num_bits, disc_den_bits);
  disc_log2 = rational_log2_abs(disc_q);

  /*
   * Pure-integer CRT-scaled model E_int / Z: pick u = D * (D^-1 mod p) (or 1 if D == 1)
   * so u == 0 (mod D) clears all denominators AND u == 1 (mod p) preserves exact mod-p reduction
   * to y^2 = x^3 + 7 AND maps every integer point (u^2*X_i, u^3*Y_i) onto E_int(Z) reducing to P_i!
   */
  u_crt = if (D == 1, 1, D * lift(Mod(D, SECP256K1_P)^(-1)));
  a_int_vec = [a_vec[1] * u_crt, a_vec[2] * u_crt^2, a_vec[3] * u_crt^3, a_vec[4] * u_crt^4, a_vec[5] * u_crt^6];
  Et_int = ellinit(a_int_vec);
  int_all_on = 1;
  for (i = 1, r,
    if (!ellisoncurve(Et_int, [u_crt^2 * Xs[i], u_crt^3 * Ys[i]]), int_all_on = 0);
  );
  int_mod_p_ok = (Mod(a_int_vec[1], SECP256K1_P) == 0)
    && (Mod(a_int_vec[2], SECP256K1_P) == 0)
    && (Mod(a_int_vec[3], SECP256K1_P) == 0)
    && (Mod(a_int_vec[4], SECP256K1_P) == 0)
    && (Mod(a_int_vec[5], SECP256K1_P) == Mod(SECP256K1_B, SECP256K1_P));
  int_max_ai_bits = 0;
  for (k = 1, 5, int_max_ai_bits = max(int_max_ai_bits, bit_length(a_int_vec[k])));
  int_disc_bits = bit_length(Et_int.disc);
  t1 = getwalltime();

  printf("XEDNI_AUDIT\tDIRECT_LIFT\tlabel=%s\tr=%d\tall_on_curve=%d\tmod_p_secp=%d\tj_mod_p_zero=%d\tdisc_nonzero=%d\tmax_ai_num_bits=%d\tmax_ai_den_bits=%d\tcommon_den_bits=%d\tdisc_num_bits=%d\tdisc_den_bits=%d\tdisc_height_bits=%d\tdisc_log2_abs=%.4f\tint_all_on_curve=%d\tint_mod_p_secp=%d\tint_max_ai_bits=%d\tint_disc_bits=%d\twall_ms=%d\n",
    label, r, all_on, mod_p_ok, j_mod_p_ok, (disc_q != 0),
    max_ai_num_bits, max_ai_den_bits, bit_length(D),
    disc_num_bits, disc_den_bits, disc_height_bits, disc_log2,
    int_all_on, int_mod_p_ok, int_max_ai_bits, int_disc_bits, (t1 - t0));
};

audit_direct_weierstrass_lifts(G, Q_list) = {
  my(pts_unsolved = Q_list, pts_with_g = [G, Q_list[1], Q_list[2], Q_list[3], Q_list[4]]);
  run_one_direct_weierstrass_lift("Q140", pts_unsolved, 1);
  run_one_direct_weierstrass_lift("Q140_Q145", pts_unsolved, 2);
  run_one_direct_weierstrass_lift("Q140_Q145_Q150", pts_unsolved, 3);
  run_one_direct_weierstrass_lift("Q140_Q145_Q150_Q155", pts_unsolved, 4);
  run_one_direct_weierstrass_lift("Q140_Q145_Q150_Q155_Q160", pts_unsolved, 5);
  run_one_direct_weierstrass_lift("G_Q140_Q145_Q150_Q155", pts_with_g, 5);
};

/* === Module 2B: Silverman Small-Coordinate Projective + CRT Xedni Lifts (r = 4, 5) === */

verify_and_emit_silverman_cubic(label, r, c_int, lifted_pts, c_mod_p) = {
  my(t0, cubic_ok, mod_p_ok, max_c_bits, x = 'x, y = 'y,
     f_aff, E_jac_vec, E_jac, nag, E_nag, iso, mapped_ok, j_mod_p_ok,
     max_ai_bits, disc_bits, nag_disc_bits, t1, pt_nag, pt_jac);

  t0 = getwalltime();
  cubic_ok = 1;
  for (i = 1, #lifted_pts,
    if (eval_cubic_7(c_int, lifted_pts[i]) != 0, cubic_ok = 0);
  );
  mod_p_ok = 1;
  max_c_bits = 0;
  for (k = 1, 7,
    if (Mod(c_int[k], SECP256K1_P) != c_mod_p[k], mod_p_ok = 0);
    max_c_bits = max(max_c_bits, bit_length(c_int[k]));
  );

  f_aff = c_int[1] * x^2 * y + c_int[2] * x^2 + c_int[3] * x * y^2
        + c_int[4] * y^2 + c_int[5] * x + c_int[6] * y + c_int[7] * x * y;
  E_jac_vec = ellfromeqn(f_aff);
  E_jac = ellinit(E_jac_vec);

  nag = nagell_cubic_to_weierstrass(c_int[1], c_int[2], c_int[3], c_int[4], c_int[5], c_int[6], c_int[7]);
  E_nag = ellinit(nag[1]);
  iso = ellisisom(E_nag, E_jac);
  if (iso == 0, error("Nagell and ellfromeqn Jacobians not isomorphic for ", label));

  mapped_ok = 1;
  for (i = 1, #lifted_pts,
    pt_nag = map_cubic_point_nagell(lifted_pts[i], nag[2]);
    if (!ellisoncurve(E_nag, pt_nag), mapped_ok = 0);
    pt_jac = ellchangepoint(pt_nag, iso);
    if (!ellisoncurve(E_jac, pt_jac), mapped_ok = 0);
  );

  j_mod_p_ok = (rat_mod_p(E_jac.j, SECP256K1_P) == 0);
  max_ai_bits = 0;
  for (k = 1, 5, max_ai_bits = max(max_ai_bits, bit_length(numerator(E_jac_vec[k]))));
  disc_bits = bit_length(numerator(E_jac.disc));
  nag_disc_bits = bit_length(numerator(E_nag.disc));
  t1 = getwalltime();

  printf("XEDNI_AUDIT\tSILVERMAN_XEDNI\tlabel=%s\tr=%d\tcubic_exact_zero=%d\tmod_p_match=%d\tall_mapped_on_jac=%d\tj_mod_p_zero=%d\tmax_cubic_coeff_bits=%d\tjac_max_ai_bits=%d\tjac_disc_num_bits=%d\tjac_disc_den_bits=%d\tjac_disc_log2=%.4f\tnagell_disc_bits=%d\twall_ms=%d\n",
    label, r, cubic_ok, mod_p_ok, mapped_ok, j_mod_p_ok,
    max_c_bits, max_ai_bits, disc_bits, bit_length(denominator(E_jac.disc)),
    rational_log2_abs(E_jac.disc), nag_disc_bits, (t1 - t0));
};

audit_silverman_xedni_small_coord_lifts(Q_list) = {
  my(pts4, frame, M, c_mod_p, small_pts4, c4_centered, c4_crt, crt_targets,
     M_inv, q5_proj, x5p, y5p, lat5, U_lll, B_red, best_col, best_norm, col, nsq,
     u5, v5, w5, p5_cong_ok, p5_max_bits,
     mon5, eval4_p5, rhs_vec, A27, hnf_res, H_mat, U_mat, y_part, delta_part,
     K_ker, K_lll_U, K_red, Gram, G_inv, coeff_babai, delta_short, c5_int, small_pts5);

  pts4 = [Q_list[1], Q_list[2], Q_list[3], Q_list[4]];
  frame = pgl3_frame_and_cubic_mod_p(pts4, SECP256K1_P, SECP256K1_B);
  M = frame[1];
  c_mod_p = frame[2];
  small_pts4 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]];

  /* 4a: Centered minimal-height lift modulo p */
  c4_centered = vector(7);
  for (k = 1, 6, c4_centered[k] = center_lift(c_mod_p[k], SECP256K1_P));
  c4_centered[7] = -(c4_centered[1] + c4_centered[2] + c4_centered[3] + c4_centered[4] + c4_centered[5] + c4_centered[6]);
  verify_and_emit_silverman_cubic("PGL3_4pt_centered_Q140_Q155", 4, c4_centered, small_pts4, c_mod_p);

  /* 4b: Silverman CRT Mestre-biased lift combining mod p with smooth small-prime target mod 210 */
  crt_targets = [2, 3, 5, 7, 11, 13];
  c4_crt = vector(7);
  for (k = 1, 6,
    c4_crt[k] = center_lift(chinese(c_mod_p[k], Mod(crt_targets[k], CRT_SMALL_MODULUS)), SECP256K1_P * CRT_SMALL_MODULUS);
  );
  c4_crt[7] = -(c4_crt[1] + c4_crt[2] + c4_crt[3] + c4_crt[4] + c4_crt[5] + c4_crt[6]);
  verify_and_emit_silverman_cubic("PGL3_4pt_CRT210_Q140_Q155", 4, c4_crt, small_pts4, c_mod_p);

  /* 5-point Silverman lift: map Q160 into the PGL_3 frame and shorten via 3D qflll (~p^(2/3) ~ 171 bits) */
  M_inv = M^(-1);
  q5_proj = M_inv * [Q_list[5][1], Q_list[5][2], Mod(1, SECP256K1_P)]~;
  x5p = lift(q5_proj[1] / q5_proj[3]);
  y5p = lift(q5_proj[2] / q5_proj[3]);
  lat5 = [SECP256K1_P, 0, x5p; 0, SECP256K1_P, y5p; 0, 0, 1];
  U_lll = qflll(lat5);
  B_red = lat5 * U_lll;
  best_col = 1;
  best_norm = -1;
  for (j = 1, 3,
    col = B_red[, j];
    if (Mod(col[3], SECP256K1_P) != 0,
      nsq = col[1]^2 + col[2]^2 + col[3]^2;
      if (best_norm < 0 || nsq < best_norm,
        best_norm = nsq;
        best_col = j;
      );
    );
  );
  u5 = B_red[1, best_col];
  v5 = B_red[2, best_col];
  w5 = B_red[3, best_col];
  p5_cong_ok = (Mod(u5, SECP256K1_P) / Mod(w5, SECP256K1_P) == Mod(x5p, SECP256K1_P))
            && (Mod(v5, SECP256K1_P) / Mod(w5, SECP256K1_P) == Mod(y5p, SECP256K1_P));
  p5_max_bits = max(bit_length(u5), max(bit_length(v5), bit_length(w5)));
  printf("XEDNI_AUDIT\tSILVERMAN_P5_LLL\tu5_bits=%d\tv5_bits=%d\tw5_bits=%d\tmax_coord_bits=%d\tprojective_mod_p_ok=%d\n",
    bit_length(u5), bit_length(v5), bit_length(w5), p5_max_bits, p5_cong_ok);

  /*
   * Exact 5-point pure-integer cubic lift via Hermite Normal Form + 5D LLL kernel reduction:
   * Set c5 = c4_centered + p * delta with delta in Z^7 satisfying:
   *   (1) sum(delta) = 0  (preserves C(1,1,1) == 0)
   *   (2) sum(mon5[k] * delta[k]) = -eval_cubic_7(c4_centered, [u5,v5,w5]) / p  (forces C(u5,v5,w5) == 0)
   */
  mon5 = [u5^2 * v5, u5^2 * w5, u5 * v5^2, v5^2 * w5, u5 * w5^2, v5 * w5^2, u5 * v5 * w5];
  eval4_p5 = eval_cubic_7(c4_centered, [u5, v5, w5]);
  if (eval4_p5 % SECP256K1_P != 0, error("c4_centered failed mod-p vanishing at lifted P5"));
  rhs_vec = [0, -(eval4_p5 \ SECP256K1_P)]~;

  A27 = matrix(2, 7);
  for (k = 1, 7,
    A27[1, k] = 1;
    A27[2, k] = mon5[k];
  );
  hnf_res = mathnf(A27, 1);
  H_mat = hnf_res[1]; /* 2x2 upper-triangular HNF */
  U_mat = hnf_res[2]; /* 7x7 unimodular: A27 * U_mat = [0_{2x5} | H_mat] */
  y_part = matsolve(H_mat, rhs_vec);
  if (denominator(y_part[1]) != 1 || denominator(y_part[2]) != 1,
    error("Non-integral HNF solution for 5-point cubic lift");
  );
  delta_part = U_mat[, 6] * y_part[1] + U_mat[, 7] * y_part[2];
  K_ker = vecextract(U_mat, "..", "1..5");
  K_lll_U = qflll(K_ker);
  K_red = K_ker * K_lll_U;
  /* Babai nearest-plane reduction of delta_part against the LLL-reduced 5D kernel */
  Gram = K_red~ * K_red;
  coeff_babai = round(matsolve(Gram, K_red~ * delta_part));
  delta_short = delta_part - K_red * coeff_babai;

  c5_int = vector(7, k, c4_centered[k] + SECP256K1_P * delta_short[k]);
  small_pts5 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [u5, v5, w5]];
  verify_and_emit_silverman_cubic("PGL3_5pt_LLL_HNF_Q140_Q160", 5, c5_int, small_pts5, c_mod_p);
};

/* === Module 2C: Small-Discriminant Toy Curve Canonical Height & Regulator Benchmark === */

audit_toy_xedni_heights() = {
  my(pt = TOY_PRIME, Et, nt, G_toy, x_try, rhs, y_try,
     pts_toy, r_val, Xs, Ys, Rs, M, c_sol, a_vec, E_lift,
     lifted_pts, hm, det_hm, h_mean, log_disc,
     E_ctrl, P_ctrl, P2_ctrl, hm_ctrl, det_ctrl,
     trial, idx4, frame, c_mod_p, c_int, x = 'x, y = 'y, f_aff,
     E_jac_vec, E_jac, nag, E_nag, iso, p2, p3, p4, hm4, det4,
     h2, h3, h4, h_avg4, disc_bits4, ln_disc4, ratio4,
     indep_count = 0, small_pts4 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]]);

  Et = ellinit([0, SECP256K1_B] * Mod(1, pt));
  nt = ellcard(Et);
  /* Find deterministic generator G_toy on E_toy(F_163) */
  G_toy = [0];
  for (x_try = 1, pt - 1,
    rhs = Mod(x_try, pt)^3 + Mod(SECP256K1_B, pt);
    if (issquare(rhs, &y_try),
      G_toy = [Mod(x_try, pt), y_try];
      if (ellmul(Et, G_toy, nt) == [0], break);
    );
  );

  /* Direct Weierstrass lifts for r = 1, 2 on toy curve (small enough for exact ellheight!) */
  pts_toy = vector(4, i, ellmul(Et, G_toy, 7 * i + 3));
  for (r_val = 1, 2,
    Xs = vector(r_val, i, center_lift(pts_toy[i][1], pt));
    Ys = vector(r_val, i, center_lift(pts_toy[i][2], pt));
    Rs = vector(r_val, i, (Ys[i]^2 - Xs[i]^3 - SECP256K1_B) / pt);
    M = matrix(r_val, r_val);
    for (i = 1, r_val,
      M[i, 1] = 1;
      if (r_val >= 2, M[i, 2] = Xs[i]);
    );
    c_sol = matsolve(M, Rs~);
    a_vec = [0, 0, 0, if (r_val >= 2, pt * c_sol[2], 0), SECP256K1_B + pt * c_sol[1]];
    E_lift = ellinit(a_vec);
    lifted_pts = vector(r_val, i, [Xs[i], Ys[i]]);
    hm = ellheightmatrix(E_lift, lifted_pts);
    det_hm = matdet(hm);
    h_mean = sum(i = 1, r_val, ellheight(E_lift, lifted_pts[i])) / r_val;
    log_disc = log(abs(E_lift.disc * 1.0));
    printf("XEDNI_AUDIT\tTOY_DIRECT_HEIGHT\tp_toy=%d\tn_toy=%d\tr=%d\tdisc_log2=%.4f\tln_disc=%.4f\tmean_height=%.6f\theight_over_ln_disc=%.6f\tregulator_det=%.10e\tindependent=%d\n",
      pt, nt, r_val, rational_log2_abs(E_lift.disc), log_disc, h_mean, h_mean / log_disc, det_hm, (det_hm > HEIGHT_REGULATOR_ZERO_TOL));
  );

  /* Dependent-lift positive control: lift a single point P_ctrl and take P2_ctrl = 2*P_ctrl on E_ctrl(Q) */
  my(x0 = center_lift(G_toy[1], pt), y0 = center_lift(G_toy[2], pt));
  my(r0 = (y0^2 - x0^3 - SECP256K1_B) / pt);
  E_ctrl = ellinit([0, 0, 0, 0, SECP256K1_B + pt * r0]);
  P_ctrl = [x0, y0];
  P2_ctrl = elladd(E_ctrl, P_ctrl, P_ctrl);
  hm_ctrl = ellheightmatrix(E_ctrl, [P_ctrl, P2_ctrl]);
  det_ctrl = matdet(hm_ctrl);
  printf("XEDNI_AUDIT\tTOY_DEP_CONTROL\tp_toy=%d\tr=2\tdisc_log2=%.4f\th_P1=%.6f\th_P2=%.6f\tregulator_det=%.10e\tdependence_detected=%d\n",
    pt, rational_log2_abs(E_ctrl.disc), ellheight(E_ctrl, P_ctrl), ellheight(E_ctrl, P2_ctrl),
    det_ctrl, (abs(det_ctrl) < HEIGHT_REGULATOR_ZERO_TOL));

  /* 10 Silverman 4-point PGL_3 small-coordinate lifts on E_toy(F_163) with exact ellheightmatrix */
  for (trial = 1, TOY_XEDNI_TRIALS,
    idx4 = [2 * trial + 1, 5 * trial + 7, 11 * trial + 13, 17 * trial + 29];
    pts_toy = vector(4, i, ellmul(Et, G_toy, (idx4[i] % (nt - 1)) + 1));
    frame = iferr(pgl3_frame_and_cubic_mod_p(pts_toy, pt, SECP256K1_B), err, 0);
    if (frame == 0, next);
    c_mod_p = frame[2];
    c_int = vector(7);
    for (k = 1, 6, c_int[k] = center_lift(c_mod_p[k], pt));
    c_int[7] = -(c_int[1] + c_int[2] + c_int[3] + c_int[4] + c_int[5] + c_int[6]);
    f_aff = c_int[1] * x^2 * y + c_int[2] * x^2 + c_int[3] * x * y^2
          + c_int[4] * y^2 + c_int[5] * x + c_int[6] * y + c_int[7] * x * y;
    E_jac_vec = ellfromeqn(f_aff);
    E_jac = ellinit(E_jac_vec);
    nag = iferr(nagell_cubic_to_weierstrass(c_int[1], c_int[2], c_int[3], c_int[4], c_int[5], c_int[6], c_int[7]), err, 0);
    if (nag == 0, next);
    E_nag = ellinit(nag[1]);
    iso = ellisisom(E_nag, E_jac);
    p2 = ellchangepoint(map_cubic_point_nagell(small_pts4[2], nag[2]), iso);
    p3 = ellchangepoint(map_cubic_point_nagell(small_pts4[3], nag[2]), iso);
    p4 = ellchangepoint(map_cubic_point_nagell(small_pts4[4], nag[2]), iso);
    hm4 = ellheightmatrix(E_jac, [p2, p3, p4]);
    det4 = matdet(hm4);
    h2 = ellheight(E_jac, p2);
    h3 = ellheight(E_jac, p3);
    h4 = ellheight(E_jac, p4);
    h_avg4 = (h2 + h3 + h4) / 3.0;
    disc_bits4 = rational_log2_abs(E_jac.disc);
    ln_disc4 = log(abs(E_jac.disc * 1.0));
    ratio4 = h_avg4 / ln_disc4;
    if (det4 > HEIGHT_REGULATOR_ZERO_TOL, indep_count += 1);
    printf("XEDNI_AUDIT\tTOY_SILVERMAN_HEIGHT\ttrial=%d\tp_toy=%d\tr=4\tdisc_log2=%.4f\tln_disc=%.4f\th_p2=%.6f\th_p3=%.6f\th_p4=%.6f\tmean_height=%.6f\theight_over_ln_disc=%.6f\tregulator_det=%.10e\tindependent=%d\ttorsion_hit=%d\n",
      trial, pt, disc_bits4, ln_disc4, h2, h3, h4, h_avg4, ratio4, det4, (det4 > HEIGHT_REGULATOR_ZERO_TOL),
      (h2 < HEIGHT_REGULATOR_ZERO_TOL || h3 < HEIGHT_REGULATOR_ZERO_TOL || h4 < HEIGHT_REGULATOR_ZERO_TOL));
  );
  printf("XEDNI_AUDIT\tTOY_SUMMARY\tp_toy=%d\ttrials=%d\tindependent_trials=%d\tdependent_trials=%d\n",
    pt, TOY_XEDNI_TRIALS, indep_count, TOY_XEDNI_TRIALS - indep_count);

  /* Second larger toy prime p_toy = 991 (10 bits, prime order 1009) showing rapid discriminant/height growth */
  my(pt2 = TOY_PRIME_2, Et2, nt2, G2_toy, indep2 = 0);
  Et2 = ellinit([0, SECP256K1_B] * Mod(1, pt2));
  nt2 = ellcard(Et2);
  G2_toy = [0];
  for (x_try = 1, pt2 - 1,
    rhs = Mod(x_try, pt2)^3 + Mod(SECP256K1_B, pt2);
    if (issquare(rhs, &y_try),
      G2_toy = [Mod(x_try, pt2), y_try];
      if (ellmul(Et2, G2_toy, nt2) == [0], break);
    );
  );
  for (trial = 1, TOY_XEDNI_TRIALS_P2,
    idx4 = [3 * trial + 2, 11 * trial + 5, 29 * trial + 17, 53 * trial + 31];
    pts_toy = vector(4, i, ellmul(Et2, G2_toy, (idx4[i] % (nt2 - 1)) + 1));
    frame = iferr(pgl3_frame_and_cubic_mod_p(pts_toy, pt2, SECP256K1_B), err, 0);
    if (frame == 0, next);
    c_mod_p = frame[2];
    c_int = vector(7);
    for (k = 1, 6, c_int[k] = center_lift(c_mod_p[k], pt2));
    c_int[7] = -(c_int[1] + c_int[2] + c_int[3] + c_int[4] + c_int[5] + c_int[6]);
    f_aff = c_int[1] * x^2 * y + c_int[2] * x^2 + c_int[3] * x * y^2
          + c_int[4] * y^2 + c_int[5] * x + c_int[6] * y + c_int[7] * x * y;
    E_jac_vec = ellfromeqn(f_aff);
    E_jac = ellinit(E_jac_vec);
    nag = iferr(nagell_cubic_to_weierstrass(c_int[1], c_int[2], c_int[3], c_int[4], c_int[5], c_int[6], c_int[7]), err, 0);
    if (nag == 0, next);
    E_nag = ellinit(nag[1]);
    iso = ellisisom(E_nag, E_jac);
    p2 = ellchangepoint(map_cubic_point_nagell(small_pts4[2], nag[2]), iso);
    p3 = ellchangepoint(map_cubic_point_nagell(small_pts4[3], nag[2]), iso);
    p4 = ellchangepoint(map_cubic_point_nagell(small_pts4[4], nag[2]), iso);
    hm4 = ellheightmatrix(E_jac, [p2, p3, p4]);
    det4 = matdet(hm4);
    h2 = ellheight(E_jac, p2);
    h3 = ellheight(E_jac, p3);
    h4 = ellheight(E_jac, p4);
    h_avg4 = (h2 + h3 + h4) / 3.0;
    disc_bits4 = rational_log2_abs(E_jac.disc);
    ln_disc4 = log(abs(E_jac.disc * 1.0));
    ratio4 = h_avg4 / ln_disc4;
    if (det4 > HEIGHT_REGULATOR_ZERO_TOL, indep2 += 1);
    printf("XEDNI_AUDIT\tTOY_SILVERMAN_HEIGHT\ttrial=%d\tp_toy=%d\tr=4\tdisc_log2=%.4f\tln_disc=%.4f\th_p2=%.6f\th_p3=%.6f\th_p4=%.6f\tmean_height=%.6f\theight_over_ln_disc=%.6f\tregulator_det=%.10e\tindependent=%d\ttorsion_hit=%d\n",
      trial, pt2, disc_bits4, ln_disc4, h2, h3, h4, h_avg4, ratio4, det4, (det4 > HEIGHT_REGULATOR_ZERO_TOL),
      (h2 < HEIGHT_REGULATOR_ZERO_TOL || h3 < HEIGHT_REGULATOR_ZERO_TOL || h4 < HEIGHT_REGULATOR_ZERO_TOL));
  );
  printf("XEDNI_AUDIT\tTOY_SUMMARY\tp_toy=%d\ttrials=%d\tindependent_trials=%d\tdependent_trials=%d\n",
    pt2, TOY_XEDNI_TRIALS_P2, indep2, TOY_XEDNI_TRIALS_P2 - indep2);
};

/* === Module 3: CM Endomorphism Ring Z[zeta_3], Frobenius & l-Isogeny Graph === */

audit_cm_frobenius_and_isogenies(E, G, Q_list, bits_list, f_nm1) = {
  my(t_frob, d3, b_abs, b_frob, a_frob, norm_pi, norm_pim1, glv_cong_ok,
     f_cond, glv_v1_x, glv_v1_y, ord_p,
     l_idx, l_val, kron, v_l, Phi_l, fac_phi, degs_str, rts_phi, rts_lift,
     dp_l, fac_dp, valid_iso_count, horiz_count, desc_count,
     E3_floor, iso3_desc, floor_roots, pG, pQ, on_e3, ord_e3,
     g_cand, iso_obj, Ep, pG_t, pG2_t, G2, ok_hom, cp, emb_ep,
     g13_lin, g13_quad, k_cands);

  t_frob = SECP256K1_P + 1 - SECP256K1_N;
  d3 = (4 * SECP256K1_P - t_frob^2) \ 3;
  if (!issquare(d3, &b_abs), error("(4p - t^2)/3 is not a square!"));

  /* Select sign of b so pi = a + b*zeta_3 acts as 1 on E(F_p), i.e., (a-1) + b*lambda == 0 (mod n) */
  b_frob = -b_abs;
  a_frob = (t_frob + b_frob) \ 2;
  if (Mod(a_frob - 1 + b_frob * SECP256K1_GLV_LAMBDA, SECP256K1_N) != 0,
    b_frob = b_abs;
    a_frob = (t_frob + b_frob) \ 2;
  );
  norm_pi = a_frob^2 - a_frob * b_frob + b_frob^2;
  norm_pim1 = (a_frob - 1)^2 - (a_frob - 1) * b_frob + b_frob^2;
  glv_cong_ok = (Mod(a_frob - 1 + b_frob * SECP256K1_GLV_LAMBDA, SECP256K1_N) == 0);
  f_cond = factor(b_abs);
  glv_v1_x = -(a_frob - 1);
  glv_v1_y = -b_frob;

  printf("XEDNI_AUDIT\tCM_FROBENIUS\tt_frob=%d\tt_bits=%d\ta_frob=%d\tb_frob=%d\ttrace_eq_t=%d\tnorm_pi_eq_p=%d\tnorm_pim1_eq_n=%d\tglv_cong_ok=%d\tconductor_f_pi=%d\tconductor_bits=%d\tconductor_all_prime=%d\tconductor_fac=%s\tglv_v1_x=%d\tglv_v1_y=%d\n",
    t_frob, bit_length(t_frob), a_frob, b_frob,
    (2 * a_frob - b_frob == t_frob), (norm_pi == SECP256K1_P), (norm_pim1 == SECP256K1_N),
    glv_cong_ok, b_abs, bit_length(b_abs), all_factors_prime(f_cond), format_factorization(f_cond),
    glv_v1_x, glv_v1_y);

  G2 = elladd(E, G, G);
  ord_p = znorder(Mod(SECP256K1_P, SECP256K1_N), f_nm1);
  E3_floor = 0;
  iso3_desc = 0;

  for (l_idx = 1, #ISOGENY_PRIMES,
    l_val = ISOGENY_PRIMES[l_idx];
    kron = kronecker(-3, l_val);
    v_l = valuation(b_abs, l_val);
    Phi_l = subst(polmodular(l_val), 'x, 0);
    fac_phi = factormod(Phi_l, SECP256K1_P);
    degs_str = strjoin(vector(matsize(fac_phi)[1], i, Str(poldegree(fac_phi[i, 1]), "^", fac_phi[i, 2])), ",");
    rts_phi = polrootsmod(Phi_l, SECP256K1_P);
    rts_lift = vector(#rts_phi, i, lift(rts_phi[i]));

    dp_l = elldivpol(E, l_val);
    fac_dp = factormod(dp_l, SECP256K1_P);

    valid_iso_count = 0;
    horiz_count = 0;
    desc_count = 0;

    /* Validate every candidate rational kernel polynomial of degree (l-1)/2 (or 1 for l=2) */
    k_cands = List();
    if (l_val == 2,
      for (i = 1, matsize(fac_dp)[1], if (poldegree(fac_dp[i, 1]) == 1, listput(k_cands, fac_dp[i, 1])));
    ,
      if (l_val == 13,
        /* For l=13, split endomorphism kernels are degree-6 products of 6 linear or 3 quadratic factors */
        g13_lin = Mod(1, SECP256K1_P);
        g13_quad = Mod(1, SECP256K1_P);
        for (i = 1, matsize(fac_dp)[1],
          if (poldegree(fac_dp[i, 1]) == 1, g13_lin *= fac_dp[i, 1]);
          if (poldegree(fac_dp[i, 1]) == 2, g13_quad *= fac_dp[i, 1]);
        );
        if (poldegree(g13_lin) == 6, listput(k_cands, g13_lin));
        if (poldegree(g13_quad) == 6, listput(k_cands, g13_quad));
      ,
        for (i = 1, matsize(fac_dp)[1],
          if (poldegree(fac_dp[i, 1]) == (l_val - 1) \ 2, listput(k_cands, fac_dp[i, 1]));
        );
      );
    );

    for (ci = 1, #k_cands,
      g_cand = k_cands[ci];
      iso_obj = iferr(ellisogeny(E, g_cand, 0), err, 0);
      if (iso_obj == 0, next);
      Ep = ellinit(iso_obj[1]);
      pG_t = ellisogenyapply(iso_obj[2], G);
      pG2_t = ellisogenyapply(iso_obj[2], G2);
      ok_hom = ellisoncurve(Ep, pG_t) && (elladd(Ep, pG_t, pG_t) == pG2_t);
      if (!ok_hom, next);
      cp = ellcard(Ep);
      emb_ep = znorder(Mod(SECP256K1_P, cp), f_nm1);
      valid_iso_count += 1;
      if (lift(Ep.j) == 0,
        horiz_count += 1;
      ,
        desc_count += 1;
        if (l_val == 3 && E3_floor == 0,
          E3_floor = Ep;
          iso3_desc = iso_obj[2];
        );
      );
      printf("XEDNI_AUDIT\tISOGENY_CURVE\tl=%d\tidx=%d\tj_prime=%d\tcard_eq_n=%d\temb_unchanged=%d\ttwist_card_eq=%d\tdirection=%s\n",
        l_val, valid_iso_count, lift(Ep.j), (cp == SECP256K1_N), (emb_ep == ord_p),
        (ellcard(ellinit(elltwist(Ep))) == 2 * SECP256K1_P + 2 - SECP256K1_N),
        if (lift(Ep.j) == 0, "horizontal_endo", "descending"));
    );

    printf("XEDNI_AUDIT\tISOGENY_LEVEL\tl=%d\tkron_neg3_l=%d\tvolcano_depth=%d\tphi_deg=%d\tphi_splitting=%s\tphi_fp_roots=%d\ttrue_fp_isogenies=%d\thorizontal=%d\tdescending=%d\n",
      l_val, kron, v_l, poldegree(Phi_l), degs_str, #rts_phi, valid_iso_count, horiz_count, desc_count);
  );

  /* Verify 3-volcano floor termination and push G + Q140..Q160 onto E'_3 (j = -12288000 mod p) */
  if (E3_floor != 0,
    floor_roots = lift(polrootsmod(subst(polmodular(3), 'x, E3_floor.j), SECP256K1_P));
    pG = ellisogenyapply(iso3_desc, G);
    printf("XEDNI_AUDIT\tISOGENY_3_FLOOR\tj_floor=%d\tfloor_phi3_roots=%d\tfloor_only_ascends_to_0=%d\tG_pushed_on_curve=%d\tG_pushed_order_n=%d\n",
      lift(E3_floor.j), #floor_roots, (#floor_roots == 1 && floor_roots[1] == 0),
      ellisoncurve(E3_floor, pG), (pG != [0] && ellmul(E3_floor, pG, SECP256K1_N) == [0]));
    for (i = 1, #Q_list,
      pQ = ellisogenyapply(iso3_desc, Q_list[i]);
      on_e3 = ellisoncurve(E3_floor, pQ);
      ord_e3 = (pQ != [0]) && (ellmul(E3_floor, pQ, SECP256K1_N) == [0]);
      printf("XEDNI_AUDIT\tISOGENY_3_PUSH\tbits=%d\ton_E3=%d\tfull_order_n=%d\tx_E3_hex=%x\n",
        bits_list[i], on_e3, ord_e3, lift(pQ[1]));
    );
  );
};

/* === Module 4: Smart Anomalous p-adic Lift & Weil/GHS Descent Obstruction === */

hensel_lift_qp(pt_fp, delta_x, prime_q, a4_lift, b_lift) = {
  my(x0 = lift(pt_fp[1]), y0 = lift(pt_fp[2]), xl, yl);
  xl = x0 + delta_x * prime_q + O(prime_q^2);
  yl = sqrt(xl^3 + a4_lift * xl + b_lift);
  if (lift(Mod(truncate(yl), prime_q)) != y0, yl = -yl);
  return([xl, yl]);
};

formal_log_qp(pt_qp, prime_q) = {
  /* Formal group parameter t(P) = -x/y in p*Z_p / p^2*Z_p mapped to F_p */
  if (pt_qp == [0], return(Mod(0, prime_q)));
  return(Mod(truncate((-pt_qp[1] / pt_qp[2]) / prime_q), prime_q));
};

audit_smart_and_weil_obstructions(E, G, Q140) = {
  my(t_frob = SECP256K1_P + 1 - SECP256K1_N, Ep,
     Q_known, G_lift, Q_lift_a, Q_lift_b, Q140_lift_a, Q140_lift_b,
     nG, nQa, nQb, nQ140a, nQ140b,
     log_G, log_Qa, log_Qb, log_140a, log_140b,
     ratio_a, ratio_b, ratio_140a, ratio_140b,
     qa = ANOMALOUS_CTRL_PRIME, Ea_fp, Ea_qp, Ga_fp, Qa_fp, x_try, y_try,
     Ga_l, Qa_l1, Qa_l2, qG, qQ1, qQ2, ctrl_r1, ctrl_r2, ctrl_ok);

  /* Native PARI/GP p-adic arithmetic over Q_p (mod p^2) on non-canonical lift y^2 = x^3 + p*x + 7 */
  Ep = ellinit([SECP256K1_P, SECP256K1_B] * (1 + O(SECP256K1_P^2)));
  Q_known = ellmul(E, G, SMART_TEST_SCALAR);
  G_lift = hensel_lift_qp(G, 0, SECP256K1_P, SECP256K1_P, SECP256K1_B);
  Q_lift_a = hensel_lift_qp(Q_known, 0, SECP256K1_P, SECP256K1_P, SECP256K1_B);
  Q_lift_b = hensel_lift_qp(Q_known, 1, SECP256K1_P, SECP256K1_P, SECP256K1_B);
  Q140_lift_a = hensel_lift_qp(Q140, 0, SECP256K1_P, SECP256K1_P, SECP256K1_B);
  Q140_lift_b = hensel_lift_qp(Q140, 1, SECP256K1_P, SECP256K1_P, SECP256K1_B);

  nG = ellmul(Ep, G_lift, SECP256K1_N);
  nQa = ellmul(Ep, Q_lift_a, SECP256K1_N);
  nQb = ellmul(Ep, Q_lift_b, SECP256K1_N);
  nQ140a = ellmul(Ep, Q140_lift_a, SECP256K1_N);
  nQ140b = ellmul(Ep, Q140_lift_b, SECP256K1_N);

  log_G = formal_log_qp(nG, SECP256K1_P);
  log_Qa = formal_log_qp(nQa, SECP256K1_P);
  log_Qb = formal_log_qp(nQb, SECP256K1_P);
  log_140a = formal_log_qp(nQ140a, SECP256K1_P);
  log_140b = formal_log_qp(nQ140b, SECP256K1_P);

  ratio_a = lift(log_Qa / log_G);
  ratio_b = lift(log_Qb / log_G);
  ratio_140a = lift(log_140a / log_G);
  ratio_140b = lift(log_140b / log_G);

  /*
   * Positive control: identical equation y^2 = x^3 + 7 over anomalous F_127 (#E == 127).
   * Non-canonical lift y^2 = x^3 + q*x + 7 avoids the canonical Serre-Tate lift kernel.
   */
  Ea_fp = ellinit([SECP256K1_A, SECP256K1_B] * Mod(1, qa));
  Ea_qp = ellinit([qa, SECP256K1_B] * (1 + O(qa^2)));
  Ga_fp = [0];
  for (x_try = 1, qa - 1,
    if (issquare(Mod(x_try, qa)^3 + SECP256K1_B, &y_try),
      Ga_fp = [Mod(x_try, qa), y_try];
      break;
    );
  );
  Qa_fp = ellmul(Ea_fp, Ga_fp, ANOMALOUS_CTRL_SCALAR);
  Ga_l = hensel_lift_qp(Ga_fp, 0, qa, qa, SECP256K1_B);
  Qa_l1 = hensel_lift_qp(Qa_fp, 0, qa, qa, SECP256K1_B);
  Qa_l2 = hensel_lift_qp(Qa_fp, 3, qa, qa, SECP256K1_B);
  qG = ellmul(Ea_qp, Ga_l, qa);
  qQ1 = ellmul(Ea_qp, Qa_l1, qa);
  qQ2 = ellmul(Ea_qp, Qa_l2, qa);
  ctrl_r1 = lift(formal_log_qp(qQ1, qa) / formal_log_qp(qG, qa));
  ctrl_r2 = lift(formal_log_qp(qQ2, qa) / formal_log_qp(qG, qa));
  ctrl_ok = (ellcard(Ea_fp) == qa) && (ctrl_r1 == ANOMALOUS_CTRL_SCALAR) && (ctrl_r2 == ANOMALOUS_CTRL_SCALAR);

  printf("XEDNI_AUDIT\tSMART_WEIL\tnon_anomalous=%d\tfrob_trace_bits=%d\tn_mod_p_nonzero=%d\tknown_k=%d\tratio_a_matches_k=%d\tratio_b_matches_k=%d\tratio_a_eq_b=%d\tq140_ratio_a_eq_b=%d\tanomalous_ctrl_prime=%d\tanomalous_ctrl_k=%d\tanomalous_ctrl_both_lifts_exact=%d\tweil_ext_degree=1\tweil_proper_subfields=0\n",
    (t_frob != 1), bit_length(t_frob), (SECP256K1_N % SECP256K1_P != 0),
    SMART_TEST_SCALAR,
    (ratio_a == SMART_TEST_SCALAR), (ratio_b == SMART_TEST_SCALAR),
    (ratio_a == ratio_b), (ratio_140a == ratio_140b),
    qa, ANOMALOUS_CTRL_SCALAR, ctrl_ok);
};

/* === Main Entry Point === */

run_xedni_group_audit(target_rows) = {
  my(t_start = getwalltime(), E, G, res, Q_list, bits_list, f_nm1);
  E = ellinit([SECP256K1_A, SECP256K1_B] * Mod(1, SECP256K1_P));
  G = [Mod(SECP256K1_GX, SECP256K1_P), Mod(SECP256K1_GY, SECP256K1_P)];

  res = audit_targets_and_group_checks(E, G, target_rows);
  Q_list = res[1];
  bits_list = res[2];
  f_nm1 = res[3];

  audit_direct_weierstrass_lifts(G, Q_list);
  audit_silverman_xedni_small_coord_lifts(Q_list);
  audit_toy_xedni_heights();
  audit_cm_frobenius_and_isogenies(E, G, Q_list, bits_list, f_nm1);
  audit_smart_and_weil_obstructions(E, G, Q_list[1]);

  printf("XEDNI_AUDIT\tDONE\ttotal_ms=%d\n", getwalltime() - t_start);
};
