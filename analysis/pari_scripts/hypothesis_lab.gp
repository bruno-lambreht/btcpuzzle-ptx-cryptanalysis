/* Rapid Cryptanalytic Hypothesis Lab — PARI/GP Companion Script
 * Generates secp256k1-isomorphic j=0 curves E/F_p: y^2 = x^3 + 7 (p = 7 mod 12, prime order n)
 * with exact GLV endomorphism (beta, lambda) and runs Experiment A (Interval-Restricted Semaev S3).
 */

find_secp_toy_curve(bits) =
{
  my(p, E, n, beta, G, lam, phiG, y, r);
  p = nextprime(2^(bits - 1) + 2^(bits - 2) + 7);
  while(1,
    if(p % 12 == 7,
      E = ellinit([0, 7], p);
      n = ellcard(E);
      if(isprime(n) && n % 3 == 1 && n != p && n > 2^(bits - 1) + 2^(bits - 3) && n < 2^bits,
        /* Find primitive cube root beta of unity mod p */
        beta = lift(polrootsmod('X^2 + 'X + 1, p)[1]);
        /* Find deterministic generator G */
        G = 0;
        for(cand = 1, 500,
          r = Mod(cand, p)^3 + 7;
          if(issquare(r, &y),
            G = [Mod(cand, p), y];
            break;
          );
        );
        if(G != 0,
          phiG = [Mod(beta, p) * G[1], G[2]];
          my(roots_lam = polrootsmod('X^2 + 'X + 1, n));
          lam = lift(roots_lam[1]);
          if(ellmul(E, G, lam) != phiG,
            lam = lift(roots_lam[2]);
          );
          if(ellmul(E, G, lam) == phiG,
            return([bits, p, n, beta, lam, lift(G[1]), lift(G[2])]);
          );
        );
      );
    );
    p = nextprime(p + 1);
  );
}

/* Semaev S3(x1, x2, x3) = 0 polynomial in variable x2 over F_p for y^2 = x^3 + 7 */
s3_roots_x2(x1, x3, p) =
{
  my(a, b, c, poly, roots);
  a = Mod(x1 - x3, p)^2;
  b = -2 * (Mod(x1, p) * Mod(x3, p) * (Mod(x1, p) + Mod(x3, p)) + 14);
  c = (Mod(x1, p) * Mod(x3, p))^2 - 28 * (Mod(x1, p) + Mod(x3, p));
  poly = a * 'X^2 + b * 'X + c;
  if(poldegree(poly) < 1, return([]));
  roots = polrootsmod(poly, p);
  vector(#roots, i, lift(roots[i]));
}

/* Run Experiment A (Planted Positive Control + Interval FB vs X-Coordinate FB S3 density) */
run_exp_a_for_curve(curve_vec, fb_size, num_trials, seed_offset) =
{
  my(bits = curve_vec[1], p = curve_vec[2], n = curve_vec[3]);
  my(E = ellinit([0, 7], p));
  my(G = [Mod(curve_vec[6], p), Mod(curve_vec[7], p)]);
  my(fb_int_map = Map(), fb_int_vec = vector(fb_size));
  my(fb_x_map = Map(), fb_x_vec = vector(fb_size));
  my(cur = G, cnt = 0, xcand = 1, ytmp, rtmp);

  /* Build Interval-Structured Factor Base F_int = { x(a*G) : a in [1..fb_size] } */
  for(a = 1, fb_size,
    my(xv = lift(cur[1]));
    fb_int_vec[a] = xv;
    if(!mapisdefined(fb_int_map, xv), mapput(fb_int_map, xv, a));
    cur = elladd(E, cur, G);
  );

  /* Build Standard Small-X Factor Base F_x = { first fb_size curve x-coordinates } */
  while(cnt < fb_size && xcand < p,
    rtmp = Mod(xcand, p)^3 + 7;
    if(issquare(rtmp, &ytmp),
      cnt++;
      fb_x_vec[cnt] = xcand;
      mapput(fb_x_map, xcand, cnt);
    );
    xcand++;
  );

  /* 1. Planted Positive Control: Q = (a1 + a2)*G with a1, a2 in [1..fb_size] */
  my(planted_ok = 0, planted_total = 10);
  for(t = 1, planted_total,
    my(a1 = 1 + ((t * 73 + seed_offset) % (fb_size - 1)));
    my(a2 = 1 + ((t * 137 + seed_offset + 11) % (fb_size - 1)));
    if(a1 == a2, a2 = (a2 % fb_size) + 1);
    my(k_true = (a1 + a2) % n);
    my(Q = ellmul(E, G, k_true));
    my(xQ = lift(Q[1]));
    my(recovered = 0);
    for(i = 1, fb_size,
      my(rts = s3_roots_x2(fb_int_vec[i], xQ, p));
      for(j = 1, #rts,
        if(mapisdefined(fb_int_map, rts[j]),
          my(b1 = i, b2 = mapget(fb_int_map, rts[j]));
          my(cands = [(b1 + b2) % n, (b1 - b2) % n, (-b1 + b2) % n, (-b1 - b2) % n]);
          for(ci = 1, 4,
            if(cands[ci] == k_true && ellmul(E, G, cands[ci]) == Q,
              recovered = 1;
              break(3);
            );
          );
        );
      );
    );
    planted_ok += recovered;
  );

  /* 2. Real Interval Keys Q = k*G, k in [2^(bits-1), min(2^bits - 1, n - 1)] */
  my(t0 = getwalltime());
  my(lo = 2^(bits - 1), hi = min(2^bits - 1, n - 1));
  my(span = hi - lo + 1);
  my(int_hits = 0, x_hits = 0, int_qr = 0, x_qr = 0, total_evals = 0);
  my(state = 123456789 + bits * 9973 + seed_offset);

  for(t = 1, num_trials,
    state = (state * 6364136223846793005 + 1442695040888963407) % (2^63);
    my(k = lo + (state % span));
    my(Q = ellmul(E, G, k));
    my(xQ = lift(Q[1]));

    for(i = 1, fb_size,
      total_evals++;
      my(r_int = s3_roots_x2(fb_int_vec[i], xQ, p));
      if(#r_int > 0, int_qr++);
      for(j = 1, #r_int,
        if(mapisdefined(fb_int_map, r_int[j]), int_hits++);
      );
      my(r_x = s3_roots_x2(fb_x_vec[i], xQ, p));
      if(#r_x > 0, x_qr++);
      for(j = 1, #r_x,
        if(mapisdefined(fb_x_map, r_x[j]), x_hits++);
      );
    );
  );
  my(elapsed_ms = getwalltime() - t0);

  printf("LAB_EXPA\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",
    bits, p, n, fb_size, num_trials, planted_ok, planted_total,
    int_hits, x_hits, int_qr, x_qr, total_evals, elapsed_ms);
}

run_lab_curves_and_exp_a() =
{
  my(all_bits = [14, 16, 18, 20, 22, 24, 28, 32]);
  my(expa_bits = [14, 16, 18, 20, 22]);
  my(curves = vector(#all_bits));
  for(i = 1, #all_bits,
    my(c = find_secp_toy_curve(all_bits[i]));
    curves[i] = c;
    printf("LAB_CURVE\t%d\t%d\t%d\t%d\t%d\t%d\t%d\n",
      c[1], c[2], c[3], c[4], c[5], c[6], c[7]);
  );
  /* Experiment A across b = 14, 16, 18, 20, 22 with F = min(floor(0.75 * 2^(b/2)), 512) */
  for(i = 1, #expa_bits,
    my(b = expa_bits[i]);
    my(fb = min(floor(0.75 * 2^(b / 2)), 512));
    my(trials = if(b <= 18, 40, if(b == 20, 30, 20)));
    run_exp_a_for_curve(curves[i], fb, trials, 17 * i);
  );
}
