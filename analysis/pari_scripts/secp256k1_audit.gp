/*
 * secp256k1_audit.gp
 * Real PARI/GP algebraic elliptic-curve cryptanalysis for secp256k1
 * and the Bitcoin Puzzle Challenge dataset.
 *
 * Output protocol: tab-delimited structured records prefixed with "PARI_AUDIT\t"
 * so external orchestrators can parse exact integer/algebraic outputs deterministically.
 */

default(lines, 0);

/* === Named Cryptographic Constants (secp256k1) === */
SECP256K1_P = 2^256 - 2^32 - 977;
SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141;
SECP256K1_A = 0;
SECP256K1_B = 7;
SECP256K1_TWIST_B = -7;
SECP256K1_GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798;
SECP256K1_GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8;

/* GLV endomorphism constants: beta^3 = 1 (mod p), lambda^3 = 1 (mod n), lambda*P = (beta*x, y) */
SECP256K1_GLV_BETA = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE;
SECP256K1_GLV_LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72;

EMBEDDING_SMALL_CHECK_LIMIT = 1000;
SMOOTH_BOUNDS = [2^16, 2^20, 2^24, 2^32];

/* === Helper Functions === */

bit_length(val) = {
  if (val <= 0, return(0));
  return(logint(val, 2) + 1);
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

largest_factor_info(val, fac_mat) = {
  my(n_rows = matsize(fac_mat)[1], max_p, exp_sum, smooth_bits, largest_bits, total_bits);
  if (val <= 1 || n_rows == 0,
    return([1, 0, 0, 0, 1]);
  );
  max_p = fac_mat[n_rows, 1];
  exp_sum = sum(i = 1, n_rows, fac_mat[i, 2]);
  largest_bits = bit_length(max_p);
  total_bits = bit_length(val);
  return([max_p, largest_bits, n_rows, exp_sum, all_factors_prime(fac_mat)]);
};

smooth_flags_str(max_p) = {
  my(n_b = #SMOOTH_BOUNDS, flags = vector(n_b));
  for (i = 1, n_b,
    flags[i] = if (max_p <= SMOOTH_BOUNDS[i], "1", "0");
  );
  return(strjoin(flags, ","));
};

decompress_pubkey(E, prefix, x_int) = {
  my(x_mod, rhs, y_cand, y_int, parity_needed);
  if (prefix != 2 && prefix != 3, return(0));
  if (x_int < 0 || x_int >= SECP256K1_P, return(0));
  x_mod = Mod(x_int, SECP256K1_P);
  rhs = x_mod^3 + Mod(SECP256K1_B, SECP256K1_P);
  /* p = 3 (mod 4) permits direct Euler root extraction y = rhs^((p+1)/4) mod p */
  y_cand = rhs^((SECP256K1_P + 1) \ 4);
  if (y_cand^2 != rhs, return(0));
  y_int = lift(y_cand);
  parity_needed = prefix - 2;
  if ((y_int % 2) != parity_needed, y_cand = -y_cand);
  return([x_mod, y_cand]);
};

/* === Semaev Summation Polynomials for y^2 = x^3 + B (A = 0) === */

semaev_s2(x1, x2) = {
  return(x1 - x2);
};

semaev_s3(x1, x2, x3, b_param) = {
  /*
   * Exact 3rd Semaev summation polynomial for short Weierstrass curve y^2 = x^3 + B:
   * S_3(x1, x2, x3) = (x1 - x2)^2 * x3^2 - 2*(x1*x2*(x1 + x2) + 2*B)*x3 + (x1*x2)^2 - 4*B*(x1 + x2)
   * Vanishes iff there exist y1, y2, y3 on E such that (x1,y1) + (x2,y2) + (x3,y3) = O.
   */
  return((x1 - x2)^2 * x3^2 - 2 * (x1 * x2 * (x1 + x2) + 2 * b_param) * x3 + (x1 * x2)^2 - 4 * b_param * (x1 + x2));
};

/* === Audit Modules === */

init_secp256k1() = {
  my(E, G, Et);
  E = ellinit([SECP256K1_A, SECP256K1_B] * Mod(1, SECP256K1_P));
  G = [Mod(SECP256K1_GX, SECP256K1_P), Mod(SECP256K1_GY, SECP256K1_P)];
  /* Since p = 3 (mod 4), u = -1 is a quadratic non-residue; quadratic twist is y^2 = x^3 + 7*u^3 = x^3 - 7 */
  Et = ellinit([SECP256K1_A, SECP256K1_TWIST_B] * Mod(1, SECP256K1_P));
  return([E, G, Et]);
};

audit_curve_and_twist(E, G, Et) = {
  my(t0, card_E, t1, mul_n_G, on_curve_G, frob_trace, j_inv, glv_beta_ok, glv_lambda_ok, glv_endo_ok,
     t2, card_Et, expected_twist, twist_match, t3, f_twist, t4, twist_info, twist_cofactor);

  t0 = getwalltime();
  card_E = ellcard(E);
  t1 = getwalltime();
  on_curve_G = ellisoncurve(E, G);
  mul_n_G = (ellmul(E, G, SECP256K1_N) == [0]);
  frob_trace = SECP256K1_P + 1 - card_E;
  j_inv = lift(E.j);

  glv_beta_ok = (Mod(SECP256K1_GLV_BETA, SECP256K1_P)^3 == 1) && (SECP256K1_GLV_BETA != 1);
  glv_lambda_ok = (Mod(SECP256K1_GLV_LAMBDA, SECP256K1_N)^3 == 1) && (SECP256K1_GLV_LAMBDA != 1);
  glv_endo_ok = (ellmul(E, G, SECP256K1_GLV_LAMBDA) == [Mod(SECP256K1_GLV_BETA, SECP256K1_P) * G[1], G[2]]);

  printf("PARI_AUDIT\tCURVE\tp_isprime=%d\tn_isprime=%d\tg_on_curve=%d\tellcard_eq_n=%d\tellmul_n_g_inf=%d\tellcard_ms=%d\tfrob_trace=%d\tfrob_trace_bits=%d\tnon_anomalous=%d\tnon_supersingular=%d\tj_invariant=%d\tglv_beta_ok=%d\tglv_lambda_ok=%d\tglv_endo_ok=%d\n",
    isprime(SECP256K1_P), isprime(SECP256K1_N), on_curve_G, (card_E == SECP256K1_N), mul_n_G, (t1 - t0),
    frob_trace, bit_length(abs(frob_trace)), (card_E != SECP256K1_P), (frob_trace != 0), j_inv,
    glv_beta_ok, glv_lambda_ok, glv_endo_ok);

  t2 = getwalltime();
  card_Et = ellcard(Et);
  expected_twist = 2 * SECP256K1_P + 2 - SECP256K1_N;
  twist_match = (card_Et == expected_twist);
  t3 = getwalltime();
  f_twist = factor(card_Et);
  t4 = getwalltime();
  twist_info = largest_factor_info(card_Et, f_twist);
  twist_cofactor = card_Et \ twist_info[1];

  printf("PARI_AUDIT\tTWIST\torder=%d\texpected_eq=%d\tellcard_ms=%d\tfactor_ms=%d\tall_prime=%d\tlargest_prime=%d\tlargest_prime_bits=%d\tcofactor=%d\tcofactor_bits=%d\tfactorization=%s\n",
    card_Et, twist_match, (t3 - t2), (t4 - t3), twist_info[5],
    twist_info[1], twist_info[2], twist_cofactor, bit_length(twist_cofactor), format_factorization(f_twist));
};

audit_order_factorizations_and_embedding() = {
  my(targets, names, t0, fac, t1, info, f_nm1, ord_p, t_ord0, t_ord1, small_emb_found, cur_pow, emb_index);
  names = ["p-1", "p+1", "n-1", "n+1"];
  targets = [SECP256K1_P - 1, SECP256K1_P + 1, SECP256K1_N - 1, SECP256K1_N + 1];

  for (idx = 1, #targets,
    t0 = getwalltime();
    fac = factor(targets[idx]);
    t1 = getwalltime();
    info = largest_factor_info(targets[idx], fac);
    if (names[idx] == "n-1", f_nm1 = fac);
    printf("PARI_AUDIT\tGROUP_FACTOR\tlabel=%s\tvalue=%d\tbits=%d\tfactor_ms=%d\tall_prime=%d\tlargest_prime=%d\tlargest_prime_bits=%d\tdistinct_primes=%d\tfactorization=%s\n",
      names[idx], targets[idx], bit_length(targets[idx]), (t1 - t0), info[5],
      info[1], info[2], info[3], format_factorization(fac));
  );

  /* Explicit MOV / Frey-Ruck small embedding degree scan k <= 1000 */
  small_emb_found = 0;
  cur_pow = Mod(1, SECP256K1_N);
  for (k = 1, EMBEDDING_SMALL_CHECK_LIMIT,
    cur_pow *= Mod(SECP256K1_P, SECP256K1_N);
    if (cur_pow == 1,
      small_emb_found = k;
      break;
    );
  );

  /* Exact multiplicative order ord_n(p) using complete prime factorization of n - 1 */
  t_ord0 = getwalltime();
  ord_p = znorder(Mod(SECP256K1_P, SECP256K1_N), f_nm1);
  t_ord1 = getwalltime();
  emb_index = (SECP256K1_N - 1) \ ord_p;

  printf("PARI_AUDIT\tEMBEDDING\tsmall_limit=%d\tsmall_emb_found=%d\texact_order=%d\texact_order_bits=%d\tindex_in_zn_star=%d\tznorder_ms=%d\tverify_p_pow_ord=%d\n",
    EMBEDDING_SMALL_CHECK_LIMIT, small_emb_found, ord_p, bit_length(ord_p), emb_index, (t_ord1 - t_ord0),
    (Mod(SECP256K1_P, SECP256K1_N)^ord_p == 1));

  return(f_nm1);
};

audit_semaev_symbolic() = {
  my(s2_poly, s3_poly, sym_12, sym_23, sym_13, deg_x1, deg_x2, deg_x3);
  s2_poly = semaev_s2('x1, 'x2);
  s3_poly = semaev_s3('x1, 'x2, 'x3, SECP256K1_B);
  sym_12 = (s3_poly == semaev_s3('x2, 'x1, 'x3, SECP256K1_B));
  sym_23 = (s3_poly == semaev_s3('x1, 'x3, 'x2, SECP256K1_B));
  sym_13 = (s3_poly == semaev_s3('x3, 'x2, 'x1, SECP256K1_B));
  deg_x1 = poldegree(s3_poly, 'x1);
  deg_x2 = poldegree(s3_poly, 'x2);
  deg_x3 = poldegree(s3_poly, 'x3);

  printf("PARI_AUDIT\tSEMAEV_SYM\ts2=%Ps\ts3=%Ps\tsymmetric=%d\tdeg_x1=%d\tdeg_x2=%d\tdeg_x3=%d\n",
    s2_poly, s3_poly, (sym_12 && sym_23 && sym_13), deg_x1, deg_x2, deg_x3);
};

audit_semaev_pair(E, label, P, Q) = {
  my(P_plus_Q, P_minus_Q, xP, xQ, xSum, xDiff, s3_sum, s3_diff, s2_opp, s2_pq, roots_vec, root_match_sum, root_match_diff, poly_x3);
  P_plus_Q = elladd(E, P, Q);
  P_minus_Q = ellsub(E, P, Q);
  xP = P[1];
  xQ = Q[1];
  xSum = P_plus_Q[1];

  s3_sum = (semaev_s3(xP, xQ, xSum, Mod(SECP256K1_B, SECP256K1_P)) == 0);
  s2_opp = (semaev_s2(xP, ellneg(E, P)[1]) == 0);
  s2_pq = (semaev_s2(xP, xQ) == 0);

  if (P_minus_Q == [0],
    /* Doubling case P == Q: S_3(xP, xP, X) becomes linear in X with unique root x(2P) */
    s3_diff = 1;
    poly_x3 = semaev_s3(xP, xQ, 'X, Mod(SECP256K1_B, SECP256K1_P));
    roots_vec = polrootsmod(poly_x3, SECP256K1_P);
    root_match_sum = (#roots_vec == 1 && roots_vec[1] == xSum);
    root_match_diff = 1;
    printf("PARI_AUDIT\tSEMAEV_CHECK\tlabel=%s\tmode=doubling\ts3_sum_zero=%d\ts3_diff_zero=%d\ts2_neg_zero=%d\ts2_pq_zero=%d\troots_count=%d\troot_matches_sum=%d\troot_matches_diff=%d\tx_sum_hex=%x\n",
      label, s3_sum, s3_diff, s2_opp, s2_pq, #roots_vec, root_match_sum, root_match_diff, lift(xSum));
  ,
    xDiff = P_minus_Q[1];
    s3_diff = (semaev_s3(xP, xQ, xDiff, Mod(SECP256K1_B, SECP256K1_P)) == 0);
    poly_x3 = semaev_s3(xP, xQ, 'X, Mod(SECP256K1_B, SECP256K1_P));
    roots_vec = polrootsmod(poly_x3, SECP256K1_P);
    root_match_sum = (vecsearch(vecsort(lift(roots_vec)), lift(xSum)) > 0);
    root_match_diff = (vecsearch(vecsort(lift(roots_vec)), lift(xDiff)) > 0);
    printf("PARI_AUDIT\tSEMAEV_CHECK\tlabel=%s\tmode=addition\ts3_sum_zero=%d\ts3_diff_zero=%d\ts2_neg_zero=%d\ts2_pq_zero=%d\troots_count=%d\troot_matches_sum=%d\troot_matches_diff=%d\tx_sum_hex=%x\n",
      label, s3_sum, s3_diff, s2_opp, s2_pq, #roots_vec, root_match_sum, root_match_diff, lift(xSum));
  );
};

audit_puzzle_batch(E, G, f_nm1, priv_rows, pub_rows, semaev_target_bits) = {
  /*
   * priv_rows: vector of [bits, priv_int, pub_prefix, pub_x_int]
   * pub_rows:  vector of [bits, pub_prefix, pub_x_int] (all verified pubkeys including unsolved)
   */
  my(n_priv = #priv_rows, n_pub = #pub_rows, pt_map = Map(), priv_map = Map(),
     row, bits, k_val, prefix, x_int, Q, mul_Q, on_c, mul_ok, ord_ok,
     fk, fkm1, fkp1, ik, ikm1, ikp1, ord_k, sub_idx, t_all0, t_all1,
     p65, p70, p130, neg_ctrl);

  t_all0 = getwalltime();

  for (i = 1, n_pub,
    row = pub_rows[i];
    bits = row[1];
    prefix = row[2];
    x_int = row[3];
    Q = decompress_pubkey(E, prefix, x_int);
    on_c = if (Q == 0, 0, ellisoncurve(E, Q));
    ord_ok = if (on_c, (ellmul(E, Q, SECP256K1_N) == [0]), 0);
    if (on_c, mapput(pt_map, bits, Q));
    printf("PARI_AUDIT\tPUBKEY_VERIFY\tbits=%d\ton_curve=%d\torder_n_ok=%d\n", bits, on_c, ord_ok);
  );

  for (i = 1, n_priv,
    row = priv_rows[i];
    bits = row[1];
    k_val = row[2];
    prefix = row[3];
    x_int = row[4];
    mapput(priv_map, bits, k_val);

    Q = decompress_pubkey(E, prefix, x_int);
    mul_Q = ellmul(E, G, k_val);
    mul_ok = (Q != 0 && mul_Q == Q);

    fk = if (k_val > 1, factorint(k_val), matrix(0, 2));
    fkm1 = if (k_val - 1 > 1, factorint(k_val - 1), matrix(0, 2));
    fkp1 = factorint(k_val + 1);

    ik = largest_factor_info(k_val, fk);
    ikm1 = largest_factor_info(k_val - 1, fkm1);
    ikp1 = largest_factor_info(k_val + 1, fkp1);

    ord_k = znorder(Mod(k_val, SECP256K1_N), f_nm1);
    sub_idx = (SECP256K1_N - 1) \ ord_k;

    printf("PARI_AUDIT\tPRIVKEY_AUDIT\tbits=%d\tk_hex=%x\tellmul_eq_q=%d\tk_isprime=%d\tk_lpf=%d\tk_lpf_bits=%d\tk_omega=%d\tk_bigomega=%d\tk_smooth=%s\tk_fac=%s\tkm1_lpf=%d\tkm1_lpf_bits=%d\tkm1_smooth=%s\tkm1_fac=%s\tkp1_lpf=%d\tkp1_lpf_bits=%d\tkp1_smooth=%s\tkp1_fac=%s\tord_n_bits=%d\tsubgroup_index=%d\tall_prime_fac=%d\n",
      bits, k_val, mul_ok, isprime(k_val),
      ik[1], ik[2], ik[3], ik[4], smooth_flags_str(ik[1]), format_factorization(fk),
      ikm1[1], ikm1[2], smooth_flags_str(ikm1[1]), format_factorization(fkm1),
      ikp1[1], ikp1[2], smooth_flags_str(ikp1[1]), format_factorization(fkp1),
      bit_length(ord_k), sub_idx, (ik[5] && ikm1[5] && ikp1[5]));
  );

  /* Semaev S_3 verification on real puzzle public keys (#65, #70, #130) + cross checks */
  for (i = 1, #semaev_target_bits,
    my(b = semaev_target_bits[i], Pb);
    if (mapisdefined(pt_map, b, &Pb),
      audit_semaev_pair(E, Str("Q", b, "+G"), Pb, G);
      audit_semaev_pair(E, Str("Q", b, "+Q", b), Pb, Pb);
    );
  );

  if (mapisdefined(pt_map, 65, &p65) && mapisdefined(pt_map, 70, &p70),
    audit_semaev_pair(E, "Q65+Q70", p65, p70);
    if (mapisdefined(priv_map, 65) && mapisdefined(priv_map, 70),
      my(sum_match = (elladd(E, p65, p70) == ellmul(E, G, mapget(priv_map, 65) + mapget(priv_map, 70))));
      printf("PARI_AUDIT\tSEMAEV_SCALAR_HOM\tpair=Q65+Q70\telladd_eq_ellmul_sum=%d\n", sum_match);
    );
  );

  if (mapisdefined(pt_map, 65, &p65) && mapisdefined(pt_map, 130, &p130),
    audit_semaev_pair(E, "Q65+Q130", p65, p130);
    if (mapisdefined(priv_map, 65) && mapisdefined(priv_map, 130),
      my(sum_match = (elladd(E, p65, p130) == ellmul(E, G, mapget(priv_map, 65) + mapget(priv_map, 130))));
      printf("PARI_AUDIT\tSEMAEV_SCALAR_HOM\tpair=Q65+Q130\telladd_eq_ellmul_sum=%d\n", sum_match);
    );
  );

  if (mapisdefined(pt_map, 70, &p70) && mapisdefined(pt_map, 130, &p130),
    audit_semaev_pair(E, "Q70+Q130", p70, p130);
    if (mapisdefined(priv_map, 70) && mapisdefined(priv_map, 130),
      my(sum_match = (elladd(E, p70, p130) == ellmul(E, G, mapget(priv_map, 70) + mapget(priv_map, 130))));
      printf("PARI_AUDIT\tSEMAEV_SCALAR_HOM\tpair=Q70+Q130\telladd_eq_ellmul_sum=%d\n", sum_match);
    );
  );

  /* Pubkey-only Semaev S_3 check on unsolved exposed public keys (#140, #145) if present */
  my(p140, p145);
  if (mapisdefined(pt_map, 140, &p140) && mapisdefined(pt_map, 145, &p145),
    audit_semaev_pair(E, "Q140+Q145", p140, p145);
  );

  /* Negative control: S_3(x(Q65), x(Q70), x(Q130)) must NOT vanish since Q65 + Q70 != +-Q130 */
  if (mapisdefined(pt_map, 65, &p65) && mapisdefined(pt_map, 70, &p70) && mapisdefined(pt_map, 130, &p130),
    neg_ctrl = (semaev_s3(p65[1], p70[1], p130[1], Mod(SECP256K1_B, SECP256K1_P)) != 0);
    printf("PARI_AUDIT\tSEMAEV_NEG_CTRL\ttriple=Q65,Q70,Q130\tnonzero=%d\n", neg_ctrl);
  );

  t_all1 = getwalltime();
  printf("PARI_AUDIT\tTIMING\tbatch_ms=%d\tpriv_count=%d\tpub_count=%d\n", (t_all1 - t_all0), n_priv, n_pub);
};

run_full_audit(priv_rows, pub_rows, semaev_target_bits) = {
  my(ctx, E, G, Et, f_nm1, t0, t1);
  t0 = getwalltime();
  ctx = init_secp256k1();
  E = ctx[1];
  G = ctx[2];
  Et = ctx[3];
  audit_curve_and_twist(E, G, Et);
  f_nm1 = audit_order_factorizations_and_embedding();
  audit_semaev_symbolic();
  audit_puzzle_batch(E, G, f_nm1, priv_rows, pub_rows, semaev_target_bits);
  t1 = getwalltime();
  printf("PARI_AUDIT\tCOMPLETE\ttotal_ms=%d\n", (t1 - t0));
};

run_standalone_audit() = {
  /* Verified real Bitcoin Puzzle keys #65, #70, #130 for standalone CLI invocation */
  my(sample_priv, sample_pub);
  sample_priv = [
    [65,  0x1a838b13505b26867,                 2, 0x30210c23b1a047bc9bdbb13448e67deddc108946de6de639bcc75d47c0216b1b],
    [70,  0x349b84b6431a6c4ef1,                2, 0x90e6900a58d33393bc1097b5aed31f2e4e7cbd3e5466af958665bc0121248483],
    [130, 0x33e7665705359f04f28b88cf897c603c9, 3, 0x633cbe3ec02b9401c5effa144c5b4d22f87940259634858fc7e59b1c09937852]
  ];
  sample_pub = [
    [65,  2, 0x30210c23b1a047bc9bdbb13448e67deddc108946de6de639bcc75d47c0216b1b],
    [70,  2, 0x90e6900a58d33393bc1097b5aed31f2e4e7cbd3e5466af958665bc0121248483],
    [130, 3, 0x633cbe3ec02b9401c5effa144c5b4d22f87940259634858fc7e59b1c09937852]
  ];
  run_full_audit(sample_priv, sample_pub, [65, 70, 130]);
};

{
if (type(AUDIT_MODE) == "t_POL",
  run_standalone_audit();
  quit;
);
}
