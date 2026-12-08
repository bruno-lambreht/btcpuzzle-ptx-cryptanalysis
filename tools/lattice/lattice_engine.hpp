#pragma once

#include "bigint.hpp"
#include "float_mp.hpp"

#include <quadmath.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace lattice {

using BigMatrix = std::vector<std::vector<BigInt>>;

enum class ReductionMode {
    LLL,
    DeepLLL,
    BKZ,
};

struct ReductionConfig {
    ReductionMode mode = ReductionMode::BKZ;
    int beta = 20;
    double delta = 0.99;
    double eta = 0.501;
    int max_tours = 25;
    uint64_t max_enum_nodes_per_block = 15000000ULL;
    bool prune = false;
    bool verify_unimodular = false;
    bool force_mp = false;
};

struct ReductionStats {
    std::string precision_backend;
    double elapsed_ms = 0.0;
    uint64_t lll_swaps = 0;
    int bkz_tours = 0;
    uint64_t bkz_insertions = 0;
    uint64_t enum_nodes = 0;
    double b0_norm = 0.0;
    double b0_log2_norm = 0.0;
    double shortest_norm = 0.0;
    double shortest_log2_norm = 0.0;
    int shortest_row_index = 0;
    double log_det = 0.0;
    double det_root_d = 0.0;
    double gaussian_heuristic = 0.0;
    double gh_ratio = 0.0;
    double root_hermite_factor = 0.0;
    std::vector<double> gso_log_norms;
    bool verified_unimodular = false;
};

class LatticeState {
public:
    int dim = 0;
    int cols = 0;
    BigMatrix B;
    BigMatrix G;
    BigMatrix U;
    BigMatrix V;
    bool track_unimodular = false;

    uint64_t lll_swaps = 0;
    int bkz_tours = 0;
    uint64_t bkz_insertions = 0;
    uint64_t enum_nodes = 0;

    LatticeState(BigMatrix basis_in, bool track_unim)
        : dim(static_cast<int>(basis_in.size())),
          cols(dim > 0 ? static_cast<int>(basis_in[0].size()) : 0),
          B(std::move(basis_in)),
          track_unimodular(track_unim) {
        if (dim <= 0 || cols <= 0) {
            throw std::invalid_argument("Lattice basis must be non-empty");
        }
        for (int i = 0; i < dim; ++i) {
            if (static_cast<int>(B[i].size()) != cols) {
                throw std::invalid_argument("Inconsistent row length in lattice basis");
            }
        }
        G.assign(dim, std::vector<BigInt>(dim));
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j <= i; ++j) {
                BigInt d = dot_exact(B[i], B[j]);
                G[i][j] = d;
                if (i != j) {
                    G[j][i] = std::move(d);
                }
            }
        }
        if (track_unimodular) {
            U.assign(dim, std::vector<BigInt>(dim));
            V.assign(dim, std::vector<BigInt>(dim));
            for (int i = 0; i < dim; ++i) {
                U[i][i].assign_i64(1);
                V[i][i].assign_i64(1);
            }
        }
    }

    size_t max_basis_bit_length() const {
        size_t max_bits = 0;
        for (int i = 0; i < dim; ++i) {
            for (int c = 0; c < cols; ++c) {
                max_bits = std::max(max_bits, B[i][c].bit_length());
            }
        }
        return max_bits;
    }

    // b_k <- b_k - q * b_j (j != k).
    void row_sub_mul_i64(int k, int j, int64_t q) {
        if (q == 0) {
            return;
        }
        if (q == std::numeric_limits<int64_t>::min()) {
            row_sub_mul_big(k, j, BigInt(q));
            return;
        }
        const int64_t neg_q = -q;
        for (int c = 0; c < cols; ++c) {
            B[k][c].add_mul_i64(B[j][c], neg_q);
        }

        const BigInt g_kj_old = G[k][j];
        for (int l = 0; l < dim; ++l) {
            if (l == k) {
                continue;
            }
            G[k][l].add_mul_i64(G[j][l], neg_q);
            G[l][k] = G[k][l];
        }
        // ||b_k - q b_j||^2 = G[k][k] - q * (G[k][j]_old + G[k][j]_new)
        BigInt sum_kj = g_kj_old + G[k][j];
        G[k][k].add_mul_i64(sum_kj, neg_q);

        if (track_unimodular) {
            for (int c = 0; c < dim; ++c) {
                U[k][c].add_mul_i64(U[j][c], neg_q);
            }
            for (int r = 0; r < dim; ++r) {
                V[r][j].add_mul_i64(V[r][k], q);
            }
        }
    }

    void row_sub_mul_big(int k, int j, const BigInt& q) {
        if (q.is_zero()) {
            return;
        }
        int64_t q64 = 0;
        if (q.fits_i64(q64) && q64 != std::numeric_limits<int64_t>::min()) {
            row_sub_mul_i64(k, j, q64);
            return;
        }
        const BigInt neg_q = -q;
        for (int c = 0; c < cols; ++c) {
            B[k][c].add_mul_big(B[j][c], neg_q);
        }

        const BigInt g_kj_old = G[k][j];
        for (int l = 0; l < dim; ++l) {
            if (l == k) {
                continue;
            }
            G[k][l].add_mul_big(G[j][l], neg_q);
            G[l][k] = G[k][l];
        }
        BigInt sum_kj = g_kj_old + G[k][j];
        G[k][k].add_mul_big(sum_kj, neg_q);

        if (track_unimodular) {
            for (int c = 0; c < dim; ++c) {
                U[k][c].add_mul_big(U[j][c], neg_q);
            }
            for (int r = 0; r < dim; ++r) {
                V[r][j].add_mul_big(V[r][k], q);
            }
        }
    }

    void row_swap(int a, int b) {
        if (a == b) {
            return;
        }
        B[a].swap(B[b]);
        G[a].swap(G[b]);
        for (int r = 0; r < dim; ++r) {
            std::swap(G[r][a], G[r][b]);
        }
        if (track_unimodular) {
            U[a].swap(U[b]);
            for (int r = 0; r < dim; ++r) {
                std::swap(V[r][a], V[r][b]);
            }
        }
    }

    void row_negate(int a) {
        for (int c = 0; c < cols; ++c) {
            B[a][c].negate();
        }
        for (int l = 0; l < dim; ++l) {
            if (l != a) {
                G[a][l].negate();
                G[l][a].negate();
            }
        }
        if (track_unimodular) {
            for (int c = 0; c < dim; ++c) {
                U[a][c].negate();
            }
            for (int r = 0; r < dim; ++r) {
                V[r][a].negate();
            }
        }
    }

    // Unimodularly inserts primitive vector v = sum_{i=0}^{m-1} coeffs[i] * b_{k+i} at position k.
    void insert_unimodular(int k, std::vector<int64_t> coeffs) {
        const int m = static_cast<int>(coeffs.size());
        uint64_t g = 0;
        for (int64_t c : coeffs) {
            uint64_t ac = c < 0 ? (static_cast<uint64_t>(-(c + 1)) + 1ULL) : static_cast<uint64_t>(c);
            g = std::gcd(g, ac);
        }
        if (g == 0) {
            return;
        }
        if (g > 1) {
            if (g == (static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL)) {
                for (int64_t& c : coeffs) {
                    c = (c == 0) ? 0 : -1;
                }
            } else {
                const int64_t g_signed = static_cast<int64_t>(g);
                for (int64_t& c : coeffs) {
                    c /= g_signed;
                }
            }
        }

        // Euclidean unimodular reduction keeping sum(coeffs[i] * b_{k+i}) = v invariant.
        while (true) {
            int nz_count = 0;
            int pivot = -1;
            uint64_t min_abs = std::numeric_limits<uint64_t>::max();
            for (int i = 0; i < m; ++i) {
                if (coeffs[i] == 0) {
                    continue;
                }
                ++nz_count;
                uint64_t ac = coeffs[i] < 0
                                  ? (static_cast<uint64_t>(-(coeffs[i] + 1)) + 1ULL)
                                  : static_cast<uint64_t>(coeffs[i]);
                // Prefer larger index on ties so lower-index short vectors stay undisturbed.
                if (ac <= min_abs) {
                    min_abs = ac;
                    pivot = i;
                }
            }
            if (nz_count <= 1) {
                if (pivot >= 0) {
                    if (coeffs[pivot] < 0) {
                        row_negate(k + pivot);
                    }
                    for (int idx = k + pivot; idx > k; --idx) {
                        row_swap(idx, idx - 1);
                    }
                }
                return;
            }
            const int64_t cp = coeffs[pivot];
            for (int i = 0; i < m; ++i) {
                if (i == pivot || coeffs[i] == 0) {
                    continue;
                }
                if (coeffs[i] == std::numeric_limits<int64_t>::min() && cp == -1) {
                    // Split INT64_MIN / -1 safely via BigInt without signed overflow UB.
                    BigInt q_big;
                    q_big.assign_u64(static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL, false);
                    row_sub_mul_big(k + pivot, k + i, -q_big);
                    coeffs[i] = 0;
                    continue;
                }
                int64_t q = coeffs[i] / cp;
                if (q != 0) {
                    // c_p * (b_p + q * b_i) + (c_i - q * c_p) * b_i == c_p * b_p + c_i * b_i.
                    if (q == std::numeric_limits<int64_t>::min()) {
                        BigInt neg_q;
                        neg_q.assign_u64(static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL, false);
                        row_sub_mul_big(k + pivot, k + i, neg_q);
                    } else {
                        row_sub_mul_i64(k + pivot, k + i, -q);
                    }
                    coeffs[i] -= q * cp;
                }
            }
        }
    }

    // Formal algebraic proof: U * B_orig == B, U * V == I_d (hence |det(U)| == 1), and G == B * B^T.
    bool verify_unimodular(const BigMatrix& orig_B) const {
        if (!track_unimodular) {
            return false;
        }
        // Check U * orig_B == B
        for (int i = 0; i < dim; ++i) {
            for (int c = 0; c < cols; ++c) {
                BigInt acc;
                for (int l = 0; l < dim; ++l) {
                    if (!U[i][l].is_zero() && !orig_B[l][c].is_zero()) {
                        acc.add_mul_big(orig_B[l][c], U[i][l]);
                    }
                }
                if (acc != B[i][c]) {
                    return false;
                }
            }
        }
        // Check U * V == I_d
        const BigInt one(1);
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
                BigInt acc;
                for (int l = 0; l < dim; ++l) {
                    if (!U[i][l].is_zero() && !V[l][j].is_zero()) {
                        acc.add_mul_big(V[l][j], U[i][l]);
                    }
                }
                if (i == j) {
                    if (acc != one) {
                        return false;
                    }
                } else if (!acc.is_zero()) {
                    return false;
                }
            }
        }
        // Check Gram matrix consistency
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j <= i; ++j) {
                if (G[i][j] != dot_exact(B[i], B[j])) {
                    return false;
                }
            }
        }
        return true;
    }
};

template <typename FloatT>
class CholeskyGSO {
public:
    using Traits = FloatTraits<FloatT>;

    int dim = 0;
    int valid_rows = 0;
    std::vector<std::vector<FloatT>> r;
    std::vector<std::vector<FloatT>> mu;
    std::vector<FloatT> B_sq;
    std::vector<FloatT> inv_B_sq;

    explicit CholeskyGSO(int d)
        : dim(d),
          valid_rows(0),
          r(d, std::vector<FloatT>(d, Traits::zero())),
          mu(d, std::vector<FloatT>(d, Traits::zero())),
          B_sq(d, Traits::zero()),
          inv_B_sq(d, Traits::zero()) {}

    void invalidate_from(int idx) {
        if (idx < valid_rows) {
            valid_rows = idx;
        }
    }

    bool compute_row_mu(int i, const LatticeState& st) {
        for (int j = 0; j < i; ++j) {
            FloatT s = Traits::from_bigint(st.G[i][j]);
            for (int l = 0; l < j; ++l) {
                s = s - mu[j][l] * r[i][l];
            }
            r[i][j] = s;
            mu[i][j] = s * inv_B_sq[j];
        }
        return true;
    }

    bool update_to(int target_row, const LatticeState& st) {
        const FloatT one = Traits::from_double(1.0);
        for (int i = valid_rows; i <= target_row; ++i) {
            const FloatT g_ii = Traits::from_bigint(st.G[i][i]);
            compute_row_mu(i, st);
            FloatT diag = g_ii;
            for (int l = 0; l < i; ++l) {
                diag = diag - mu[i][l] * r[i][l];
            }
            if (Traits::has_cancellation(diag, g_ii)) {
                return false;
            }
            r[i][i] = diag;
            B_sq[i] = diag;
            inv_B_sq[i] = Traits::inv(diag);
            mu[i][i] = one;
            valid_rows = i + 1;
        }
        return true;
    }

    bool size_reduce_row(int k, LatticeState& st, double eta) {
        const FloatT eta_f = Traits::from_double(eta);
        constexpr int MAX_PASSES = 64;

        for (int pass = 0; pass < MAX_PASSES; ++pass) {
            if (valid_rows < k) {
                if (!update_to(k - 1, st)) {
                    return false;
                }
            }
            bool row_k_valid = (valid_rows > k) || update_to(k, st);
            if (!row_k_valid) {
                // Row k suffered severe cancellation against rows 0..k-1 (e.g. near-parallel
                // vectors); mu[k][0..k-1] is still valid, so try exact BigInt size-reduction first.
                compute_row_mu(k, st);
                bool reduced_any = false;
                for (int j = k - 1; j >= 0; --j) {
                    if (Traits::abs_val(mu[k][j]) > eta_f) {
                        BigInt q;
                        try {
                            q = Traits::round_to_bigint(mu[k][j]);
                        } catch (const std::exception&) {
                            return false;
                        }
                        if (q.is_zero()) {
                            continue;
                        }
                        st.row_sub_mul_big(k, j, q);
                        reduced_any = true;
                        const FloatT qf = Traits::from_bigint(q);
                        mu[k][j] = mu[k][j] - qf;
                        for (int l = 0; l < j; ++l) {
                            mu[k][l] = mu[k][l] - qf * mu[j][l];
                        }
                    }
                }
                if (!reduced_any) {
                    return false;
                }
                invalidate_from(k);
                continue;
            }
            bool needs_reduce = false;
            for (int j = k - 1; j >= 0; --j) {
                if (Traits::abs_val(mu[k][j]) > eta_f) {
                    needs_reduce = true;
                    break;
                }
            }
            if (!needs_reduce) {
                return true;
            }

            bool drift_risk = false;
            int ops_this_pass = 0;
            for (int j = k - 1; j >= 0; --j) {
                if (Traits::abs_val(mu[k][j]) > eta_f) {
                    BigInt q;
                    try {
                        q = Traits::round_to_bigint(mu[k][j]);
                    } catch (const std::exception&) {
                        return false;
                    }
                    if (q.is_zero()) {
                        continue;
                    }
                    if (q.bit_length() > 8) {
                        drift_risk = true;
                    }
                    st.row_sub_mul_big(k, j, q);
                    ++ops_this_pass;
                    const FloatT qf = Traits::from_bigint(q);
                    mu[k][j] = mu[k][j] - qf;
                    for (int l = 0; l < j; ++l) {
                        mu[k][l] = mu[k][l] - qf * mu[j][l];
                    }
                }
            }
            if (ops_this_pass == 0) {
                return true;
            }
            // Refresh row k from exact Gram matrix after large shifts or multiple updates to eliminate drift.
            if (drift_risk || ops_this_pass >= 4 || pass > 0) {
                invalidate_from(k);
                if (!update_to(k, st)) {
                    // Retry size-reduction if another cancellation pass is needed.
                    continue;
                }
            }
        }
        return valid_rows > k || update_to(k, st);
    }

    bool run_lll(LatticeState& st, int k_start, int k_end, double delta, double eta, bool deep) {
        const FloatT delta_f = Traits::from_double(delta);
        int k = std::max(1, k_start);
        if (!update_to(0, st)) {
            return false;
        }

        while (k <= k_end) {
            if (!size_reduce_row(k, st, eta)) {
                return false;
            }
            if (valid_rows <= k) {
                if (!update_to(k, st)) {
                    return false;
                }
            }
            if (!deep) {
                const FloatT mu_prev = mu[k][k - 1];
                const FloatT rhs = (delta_f - mu_prev * mu_prev) * B_sq[k - 1];
                if (B_sq[k] >= rhs) {
                    ++k;
                } else {
                    st.row_swap(k - 1, k);
                    ++st.lll_swaps;
                    invalidate_from(k - 1);
                    k = std::max(k - 1, 1);
                }
            } else {
                // Compute projected norms backwards additively from B_sq[k] so every term is
                // non-negative and catastrophic subtractive cancellation is impossible.
                std::vector<FloatT> proj(k + 1, Traits::zero());
                proj[k] = B_sq[k];
                for (int i = k - 1; i >= 0; --i) {
                    proj[i] = proj[i + 1] + (mu[k][i] * mu[k][i]) * B_sq[i];
                }
                bool inserted = false;
                for (int i = 0; i < k; ++i) {
                    // Standard Schnorr-Euchner restricted deep insertion window avoids exponential stalls.
                    bool allowed_depth = (i < 16) || (k - i <= 16);
                    if (allowed_depth && proj[i] < delta_f * B_sq[i]) {
                        for (int idx = k; idx > i; --idx) {
                            st.row_swap(idx, idx - 1);
                            ++st.lll_swaps;
                        }
                        invalidate_from(i);
                        k = std::max(i, 1);
                        inserted = true;
                        break;
                    }
                }
                if (!inserted) {
                    ++k;
                }
            }
        }
        return update_to(k_end, st);
    }

    // Exact Schnorr-Euchner depth-first SVP enumeration on projected block [k, l].
    // Inner tree search uses scale-normalized IEEE 754 double; winning vector is
    // strictly verified in FloatT before unimodular insertion.
    bool enumerate_block(int k,
                         int l,
                         const ReductionConfig& cfg,
                         LatticeState& st,
                         std::vector<int64_t>& best_coeffs) {
        const int m = l - k + 1;
        if (m <= 1) {
            return false;
        }

        std::vector<double> b_loc(m);
        std::vector<double> mu_loc(m * m, 0.0);
        const FloatT inv_bk = inv_B_sq[k];
        for (int i = 0; i < m; ++i) {
            b_loc[i] = Traits::to_double(B_sq[k + i] * inv_bk);
            if (!std::isfinite(b_loc[i]) || b_loc[i] <= 0.0) {
                return false;
            }
            for (int j = 0; j < i; ++j) {
                mu_loc[i * m + j] = Traits::to_double(mu[k + i][k + j]);
            }
        }

        std::vector<double> prune(m, 1.0);
        if (cfg.prune && m > 12) {
            // Conservative Gama-Nguyen-Regev linear bounding profile keeping high success probability.
            for (int t = 0; t < m; ++t) {
                double frac = static_cast<double>(m - t) / static_cast<double>(m);
                prune[t] = std::min(1.0, 0.20 + 1.05 * frac);
            }
        }

        std::vector<double> rho(m + 1, 0.0);
        std::vector<double> center(m, 0.0);
        std::vector<int64_t> v(m, 0);
        std::vector<int64_t> step(m, 0);
        std::vector<int64_t> best_v(m, 0);

        v[0] = 1;
        double bound = 1.0 - 1e-6;
        int last_nonzero = 0;
        int t = 0;
        bool found = false;
        uint64_t nodes = 0;
        const uint64_t node_limit = cfg.max_enum_nodes_per_block;

        constexpr double MAX_EXACT_ENUM_COORD_F64 = 4503599627370496.0;  // 2^52
        constexpr int64_t MAX_EXACT_ENUM_COORD_I64 = 4503599627370496LL;

        while (nodes < node_limit) {
            ++nodes;
            const double diff = static_cast<double>(v[t]) - center[t];
            rho[t] = rho[t + 1] + diff * diff * b_loc[t];
            if (rho[t] < bound * prune[t]) {
                if (t == 0) {
                    bound = rho[0] * (1.0 - 1e-9);
                    best_v = v;
                    found = true;
                } else {
                    double c = 0.0;
                    for (int i = t; i < m; ++i) {
                        if (v[i] != 0) {
                            c -= static_cast<double>(v[i]) * mu_loc[i * m + (t - 1)];
                        }
                    }
                    if (std::isfinite(c) && std::fabs(c) < MAX_EXACT_ENUM_COORD_F64) {
                        --t;
                        center[t] = c;
                        v[t] = static_cast<int64_t>(std::llround(c));
                        step[t] = 1;
                        continue;
                    }
                }
            }
            ++t;
            if (t == m) {
                break;
            }
            if (t >= last_nonzero) {
                if (v[t] >= MAX_EXACT_ENUM_COORD_I64) {
                    break;
                }
                last_nonzero = t;
                ++v[t];
            } else {
                const int64_t s = step[t];
                if (s >= MAX_EXACT_ENUM_COORD_I64) {
                    break;
                }
                if (static_cast<double>(v[t]) > center[t]) {
                    v[t] -= s;
                } else {
                    v[t] += s;
                }
                ++step[t];
            }
        }
        st.enum_nodes += nodes;

        if (!found) {
            return false;
        }

        // Exact FloatT verification of projected norm ||pi_k(v)||^2 < (1 - 1e-5) * B_sq[k].
        FloatT proj_sq = Traits::zero();
        for (int j = 0; j < m; ++j) {
            FloatT coord = Traits::from_int64(best_v[j]);
            for (int i = j + 1; i < m; ++i) {
                if (best_v[i] != 0) {
                    coord = coord + Traits::from_int64(best_v[i]) * mu[k + i][k + j];
                }
            }
            proj_sq = proj_sq + (coord * coord) * B_sq[k + j];
        }
        const FloatT accept_thresh = Traits::from_double(1.0 - 1e-5) * B_sq[k];
        if (!(proj_sq < accept_thresh) || !Traits::is_positive(proj_sq)) {
            return false;
        }

        best_coeffs = std::move(best_v);
        return true;
    }

    bool run_bkz(LatticeState& st, const ReductionConfig& cfg) {
        if (!run_lll(st, 1, dim - 1, cfg.delta, cfg.eta, false)) {
            return false;
        }
        const int beta = std::min(cfg.beta, dim);
        if (beta <= 2) {
            return true;
        }

        std::vector<int64_t> coeffs;
        int clean_blocks = 0;
        for (int tour = 0; tour < cfg.max_tours; ++tour) {
            st.bkz_tours = tour + 1;
            bool tour_changed = false;

            for (int k = 0; k < dim - 1; ++k) {
                const int l = std::min(k + beta - 1, dim - 1);
                if (!update_to(l, st)) {
                    return false;
                }
                if (enumerate_block(k, l, cfg, st, coeffs)) {
                    st.insert_unimodular(k, coeffs);
                    ++st.bkz_insertions;
                    invalidate_from(k);
                    const int h = std::min(l + 1, dim - 1);
                    if (!run_lll(st, std::max(k, 1), h, cfg.delta, cfg.eta, false)) {
                        return false;
                    }
                    clean_blocks = 0;
                    tour_changed = true;
                } else {
                    ++clean_blocks;
                    const int h = std::min(l + 1, dim - 1);
                    if (h > l) {
                        if (!run_lll(st, h, h, cfg.delta, cfg.eta, false)) {
                            return false;
                        }
                    }
                }
                if (clean_blocks >= dim - 1) {
                    break;
                }
            }
            if (!tour_changed || clean_blocks >= dim - 1) {
                break;
            }
        }

        // Final full LLL pass guarantees clean size-reduction across all rows.
        return run_lll(st, 1, dim - 1, cfg.delta, cfg.eta, false);
    }
};

class LatticeReducer {
public:
    static ReductionStats reduce(BigMatrix& basis, const ReductionConfig& cfg) {
        const BigMatrix orig_basis = cfg.verify_unimodular ? basis : BigMatrix();
        LatticeState st(std::move(basis), cfg.verify_unimodular);

        const size_t init_bits = st.max_basis_bit_length();
        // Initial LLL uses 1280-bit FloatMP whenever 2*bits exceeds safe __float128 range (>42 bits).
        bool use_mp_initial = cfg.force_mp || (init_bits > 42);
        std::string backend_used;

        auto run_lll_adaptive = [&](bool deep) {
            if (!use_mp_initial) {
                CholeskyGSO<__float128> gso128(st.dim);
                if (gso128.run_lll(st, 1, st.dim - 1, cfg.delta, cfg.eta, deep)) {
                    backend_used = "float128";
                    return;
                }
            }
            CholeskyGSO<FloatMP> gso_mp(st.dim);
            if (!gso_mp.run_lll(st, 1, st.dim - 1, cfg.delta, cfg.eta, deep)) {
                throw std::runtime_error("Linearly dependent basis detected in FloatMP GSO");
            }
            backend_used = FloatTraits<FloatMP>::NAME;
        };

        if (cfg.mode == ReductionMode::LLL) {
            run_lll_adaptive(false);
        } else if (cfg.mode == ReductionMode::DeepLLL) {
            // Warm up with standard LLL first, then execute DeepLLL in fast __float128 with FloatMP fallback.
            run_lll_adaptive(false);
            bool deep_ok = false;
            if (!cfg.force_mp) {
                CholeskyGSO<__float128> gso128(st.dim);
                if (gso128.run_lll(st, 1, st.dim - 1, cfg.delta, cfg.eta, true)) {
                    deep_ok = true;
                    backend_used = (backend_used == FloatTraits<FloatMP>::NAME)
                                       ? (std::string(FloatTraits<FloatMP>::NAME) + "_to_float128")
                                       : "float128";
                }
            }
            if (!deep_ok) {
                CholeskyGSO<FloatMP> gso_mp(st.dim);
                if (!gso_mp.run_lll(st, 1, st.dim - 1, cfg.delta, cfg.eta, true)) {
                    throw std::runtime_error("DeepLLL failed in FloatMP GSO");
                }
                backend_used = FloatTraits<FloatMP>::NAME;
            }
        } else {
            // Phase 1: Initial LLL with adaptive 1280-bit precision when input has high bit width.
            run_lll_adaptive(false);

            // Phase 2: BKZ-beta tries fast __float128 GSO first; transparently escalates to 1280-bit FloatMP on any cancellation.
            bool bkz_ok = false;
            if (!cfg.force_mp) {
                CholeskyGSO<__float128> gso128(st.dim);
                if (gso128.run_bkz(st, cfg)) {
                    bkz_ok = true;
                    backend_used = (backend_used == FloatTraits<FloatMP>::NAME)
                                       ? (std::string(FloatTraits<FloatMP>::NAME) + "_to_float128")
                                       : "float128";
                }
            }
            if (!bkz_ok) {
                CholeskyGSO<FloatMP> gso_mp(st.dim);
                if (!gso_mp.run_bkz(st, cfg)) {
                    throw std::runtime_error("BKZ failed in FloatMP GSO (singular basis)");
                }
                backend_used = FloatTraits<FloatMP>::NAME;
            }
        }

        // Compute exact final GSO metrics directly in FloatMP log-space so >2^8192 norms never overflow.
        CholeskyGSO<FloatMP> final_gso(st.dim);
        if (!final_gso.update_to(st.dim - 1, st)) {
            throw std::runtime_error("Final FloatMP GSO failed");
        }

        ReductionStats stats;
        stats.precision_backend = backend_used;
        stats.lll_swaps = st.lll_swaps;
        stats.bkz_tours = st.bkz_tours;
        stats.bkz_insertions = st.bkz_insertions;
        stats.enum_nodes = st.enum_nodes;

        stats.gso_log_norms.resize(st.dim);
        double log_det = 0.0;
        for (int i = 0; i < st.dim; ++i) {
            const double ln_bi = 0.5 * final_gso.B_sq[i].ln_val();
            stats.gso_log_norms[i] = ln_bi;
            log_det += ln_bi;
        }

        constexpr double LN2 = 0.693147180559945309417232121458176568;
        constexpr double TWO_PI_E = 17.079468445347134130927101736993;
        const double dim_d = static_cast<double>(st.dim);
        const double b0_log2_norm = 0.5 * st.G[0][0].approx_log2();
        const double b0_ln = b0_log2_norm * LN2;

        // Select shortest row using exact arbitrary-precision BigInt comparison.
        int best_idx = 0;
        for (int i = 1; i < st.dim; ++i) {
            if (BigInt::cmp(st.G[i][i], st.G[best_idx][best_idx]) < 0) {
                best_idx = i;
            }
        }
        const double shortest_log2_norm = 0.5 * st.G[best_idx][best_idx].approx_log2();
        const double shortest_ln = shortest_log2_norm * LN2;

        stats.b0_norm = std::exp(b0_ln);
        stats.b0_log2_norm = b0_log2_norm;
        stats.shortest_norm = std::exp(shortest_ln);
        stats.shortest_log2_norm = shortest_log2_norm;
        stats.shortest_row_index = best_idx;
        stats.log_det = log_det;

        const double ln_det_root_d = log_det / dim_d;
        stats.det_root_d = std::exp(ln_det_root_d);

        const double ln_gh = 0.5 * std::log(dim_d / TWO_PI_E) + ln_det_root_d;
        stats.gaussian_heuristic = std::exp(ln_gh);
        stats.gh_ratio = std::exp(b0_ln - ln_gh);

        // Root-Hermite factor delta_0 = (||b_0|| / det(L)^(1/d))^(1/d).
        stats.root_hermite_factor = std::exp((b0_ln - ln_det_root_d) / dim_d);

        if (cfg.verify_unimodular) {
            stats.verified_unimodular = st.verify_unimodular(orig_basis);
        }

        basis = std::move(st.B);
        return stats;
    }
};

}  // namespace lattice
