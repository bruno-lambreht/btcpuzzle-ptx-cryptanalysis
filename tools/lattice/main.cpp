#include "bigint.hpp"
#include "float_mp.hpp"
#include "lattice_engine.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using lattice::BigInt;
using lattice::BigMatrix;
using lattice::FloatMP;
using lattice::LatticeReducer;
using lattice::ReductionConfig;
using lattice::ReductionMode;
using lattice::ReductionStats;

struct CliOptions {
    ReductionConfig cfg;
    bool output_basis = true;
    bool selftest = false;
};

const char* mode_to_string(ReductionMode mode) {
    switch (mode) {
        case ReductionMode::LLL:
            return "lll";
        case ReductionMode::DeepLLL:
            return "deeplll";
        case ReductionMode::BKZ:
            return "bkz";
    }
    return "unknown";
}

CliOptions parse_cli(int argc, char** argv) {
    CliOptions opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto require_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                throw std::invalid_argument("Missing value for flag: " + flag);
            }
            return argv[++i];
        };

        if (arg == "--mode") {
            std::string val = require_value(arg);
            if (val == "lll") {
                opts.cfg.mode = ReductionMode::LLL;
            } else if (val == "deeplll") {
                opts.cfg.mode = ReductionMode::DeepLLL;
            } else if (val == "bkz") {
                opts.cfg.mode = ReductionMode::BKZ;
            } else {
                throw std::invalid_argument("Unknown mode: " + val);
            }
        } else if (arg == "--beta") {
            opts.cfg.beta = std::stoi(require_value(arg));
            if (opts.cfg.beta < 2 || opts.cfg.beta > 60) {
                throw std::invalid_argument("--beta must be in [2, 60]");
            }
        } else if (arg == "--delta") {
            opts.cfg.delta = std::stod(require_value(arg));
            if (!std::isfinite(opts.cfg.delta) || opts.cfg.delta <= 0.25 || opts.cfg.delta >= 1.0) {
                throw std::invalid_argument("--delta must be finite and in (0.25, 1.0)");
            }
        } else if (arg == "--max-tours") {
            opts.cfg.max_tours = std::stoi(require_value(arg));
            if (opts.cfg.max_tours <= 0) {
                throw std::invalid_argument("--max-tours must be >= 1");
            }
        } else if (arg == "--max-nodes") {
            std::string raw_nodes = require_value(arg);
            if (raw_nodes.empty() || raw_nodes[0] == '-') {
                throw std::invalid_argument("--max-nodes must be a positive integer");
            }
            opts.cfg.max_enum_nodes_per_block = std::stoull(raw_nodes);
            if (opts.cfg.max_enum_nodes_per_block == 0ULL) {
                throw std::invalid_argument("--max-nodes must be >= 1");
            }
        } else if (arg == "--prune") {
            opts.cfg.prune = true;
        } else if (arg == "--verify") {
            opts.cfg.verify_unimodular = true;
        } else if (arg == "--force-mp") {
            opts.cfg.force_mp = true;
        } else if (arg == "--no-basis") {
            opts.output_basis = false;
        } else if (arg == "--selftest") {
            opts.selftest = true;
        } else if (arg == "--help" || arg == "-h") {
            std::cout
                << "Usage: bkz_engine [--mode lll|deeplll|bkz] [--beta N] [--delta D] "
                   "[--max-tours T] [--prune] [--verify] [--force-mp] [--no-basis] [--selftest]\n"
                << "Reads 'dim cols' followed by dim*cols signed decimal integers from stdin.\n";
            std::exit(0);
        } else {
            throw std::invalid_argument("Unknown argument: " + arg);
        }
    }
    return opts;
}

BigMatrix read_basis_stdin() {
    int dim = 0;
    int cols = 0;
    if (!(std::cin >> dim >> cols)) {
        throw std::runtime_error("Failed to read 'dim cols' header from stdin");
    }
    if (dim <= 0 || cols <= 0 || dim > 512 || cols > 512) {
        throw std::runtime_error("Invalid lattice dimensions: dim=" + std::to_string(dim) +
                                 ", cols=" + std::to_string(cols));
    }
    BigMatrix basis(dim, std::vector<BigInt>(cols));
    std::string token;
    for (int i = 0; i < dim; ++i) {
        for (int c = 0; c < cols; ++c) {
            if (!(std::cin >> token)) {
                throw std::runtime_error("Unexpected EOF while reading lattice entry (" +
                                         std::to_string(i) + "," + std::to_string(c) + ")");
            }
            basis[i][c] = BigInt::from_string(token);
        }
    }
    return basis;
}

void print_json_double(std::ostream& os, double val) {
    if (!std::isfinite(val)) {
        os << "null";
        return;
    }
    os << std::setprecision(15) << val;
}

void emit_json(const ReductionConfig& cfg,
               const ReductionStats& stats,
               const BigMatrix& basis,
               bool include_basis) {
    const int dim = static_cast<int>(basis.size());
    const int cols = dim > 0 ? static_cast<int>(basis[0].size()) : 0;

    std::cout << "{\n";
    std::cout << "  \"engine\": \"bkz_engine_cpp17\",\n";
    std::cout << "  \"mode\": \"" << mode_to_string(cfg.mode) << "\",\n";
    std::cout << "  \"beta\": " << (cfg.mode == ReductionMode::BKZ ? cfg.beta : 2) << ",\n";
    std::cout << "  \"delta\": ";
    print_json_double(std::cout, cfg.delta);
    std::cout << ",\n";
    std::cout << "  \"pruned\": " << (cfg.prune ? "true" : "false") << ",\n";
    std::cout << "  \"dim\": " << dim << ",\n";
    std::cout << "  \"cols\": " << cols << ",\n";
    std::cout << "  \"precision_backend\": \"" << stats.precision_backend << "\",\n";
    std::cout << "  \"elapsed_ms\": ";
    print_json_double(std::cout, stats.elapsed_ms);
    std::cout << ",\n";
    std::cout << "  \"lll_swaps\": " << stats.lll_swaps << ",\n";
    std::cout << "  \"bkz_tours\": " << stats.bkz_tours << ",\n";
    std::cout << "  \"bkz_insertions\": " << stats.bkz_insertions << ",\n";
    std::cout << "  \"enum_nodes\": " << stats.enum_nodes << ",\n";
    std::cout << "  \"b0_norm\": ";
    print_json_double(std::cout, stats.b0_norm);
    std::cout << ",\n";
    std::cout << "  \"b0_log2_norm\": ";
    print_json_double(std::cout, stats.b0_log2_norm);
    std::cout << ",\n";
    std::cout << "  \"shortest_norm\": ";
    print_json_double(std::cout, stats.shortest_norm);
    std::cout << ",\n";
    std::cout << "  \"shortest_log2_norm\": ";
    print_json_double(std::cout, stats.shortest_log2_norm);
    std::cout << ",\n";
    std::cout << "  \"shortest_row_index\": " << stats.shortest_row_index << ",\n";
    std::cout << "  \"log_det\": ";
    print_json_double(std::cout, stats.log_det);
    std::cout << ",\n";
    std::cout << "  \"det_root_d\": ";
    print_json_double(std::cout, stats.det_root_d);
    std::cout << ",\n";
    std::cout << "  \"gaussian_heuristic\": ";
    print_json_double(std::cout, stats.gaussian_heuristic);
    std::cout << ",\n";
    std::cout << "  \"gh_ratio\": ";
    print_json_double(std::cout, stats.gh_ratio);
    std::cout << ",\n";
    std::cout << "  \"root_hermite_factor\": ";
    print_json_double(std::cout, stats.root_hermite_factor);
    std::cout << ",\n";
    std::cout << "  \"verified_unimodular\": " << (stats.verified_unimodular ? "true" : "false")
              << ",\n";

    std::cout << "  \"gso_log_norms\": [";
    for (size_t i = 0; i < stats.gso_log_norms.size(); ++i) {
        if (i > 0) {
            std::cout << ", ";
        }
        print_json_double(std::cout, stats.gso_log_norms[i]);
    }
    std::cout << "]";

    if (include_basis) {
        std::cout << ",\n  \"basis\": [\n";
        for (int i = 0; i < dim; ++i) {
            std::cout << "    [";
            for (int c = 0; c < cols; ++c) {
                if (c > 0) {
                    std::cout << ", ";
                }
                std::cout << basis[i][c].to_string();
            }
            std::cout << "]" << (i + 1 < dim ? "," : "") << "\n";
        }
        std::cout << "  ]\n";
    } else {
        std::cout << "\n";
    }
    std::cout << "}\n";
}

BigInt random_bigint_bits(std::mt19937_64& rng, int bits) {
    BigInt out;
    if (bits <= 0) {
        return out;
    }
    int words = (bits + 31) / 32;
    out.limbs.resize(words);
    for (int w = 0; w < words; ++w) {
        out.limbs[w] = static_cast<uint32_t>(rng() & 0xFFFFFFFFULL);
    }
    int top_bits = bits % 32;
    if (top_bits == 0) {
        out.limbs.back() |= (1U << 31);
    } else {
        uint32_t mask = (1U << top_bits) - 1U;
        out.limbs.back() = (out.limbs.back() & mask) | (1U << (top_bits - 1));
    }
    out.trim();
    return out;
}

BigMatrix generate_random_qary_hnp_lattice(int dim, int q_bits, uint64_t seed) {
    std::mt19937_64 rng(seed);
    BigInt q = BigInt(1);
    // q = 2^q_bits
    int full_words = q_bits / 32;
    int rem_bits = q_bits % 32;
    q.limbs.assign(full_words + 1, 0U);
    q.limbs[full_words] = 1U << rem_bits;
    q.trim();

    BigMatrix B(dim, std::vector<BigInt>(dim));
    for (int i = 0; i < dim - 1; ++i) {
        B[i][i] = q;
    }
    for (int i = 0; i < dim - 1; ++i) {
        B[dim - 1][i] = random_bigint_bits(rng, q_bits - 1);
    }
    B[dim - 1][dim - 1] = BigInt(1);
    return B;
}

BigMatrix generate_random_knapsack_lattice(int dim, int key_bits, uint64_t seed) {
    std::mt19937_64 rng(seed);
    BigMatrix B(dim, std::vector<BigInt>(dim + 1));
    for (int i = 0; i < dim; ++i) {
        B[i][i] = BigInt(1);
        B[i][dim] = random_bigint_bits(rng, key_bits);
    }
    return B;
}

int run_selftest() {
    // 1. Exact BigInt & FloatMP arithmetic sanity tests (including 256-bit integers)
    BigInt a = BigInt::from_string(
        "115792089237316195423570985008687907852837564279074904382605163141518161494337");
    BigInt b = BigInt::from_string(
        "-57896044618658097711785492504343953926418782139537452191302581570759080747168");
    BigInt c = a + b + b;
    if (c.to_string() != "1") {
        std::cerr << "SELFTEST FAIL: 256-bit BigInt add/sub mismatch: " << c.to_string() << "\n";
        return 1;
    }
    FloatMP fa = FloatMP::from_bigint(a);
    FloatMP fb = FloatMP::from_bigint(-b);
    FloatMP ratio = fa / fb;
    BigInt q_round = ratio.round_to_bigint();
    if (q_round.to_string() != "2") {
        std::cerr << "SELFTEST FAIL: FloatMP 256-bit division mismatch: " << q_round.to_string()
                  << "\n";
        return 1;
    }
    // Check 1280-bit cancellation test: (a^2 + 1) - a^2 == 1 and Sterbenz 2^1280 - (2^1280 - 1) == 1
    BigInt a_sq = a * a;
    BigInt a_sq_p1 = a_sq + BigInt(1);
    FloatMP diff_mp = FloatMP::from_bigint(a_sq_p1) - FloatMP::from_bigint(a_sq);
    if (std::fabs(diff_mp.to_double() - 1.0) > 1e-12) {
        std::cerr << "SELFTEST FAIL: FloatMP 512-bit cancellation test failed: "
                  << diff_mp.to_double() << "\n";
        return 1;
    }
    FloatMP two_pow_mp = FloatMP::from_int64(1);
    two_pow_mp.exp = FloatMP::BITS + 1;
    FloatMP one_mp = FloatMP::from_int64(1);
    FloatMP two_pow_minus_1 = two_pow_mp - one_mp;
    FloatMP sterbenz = two_pow_mp - two_pow_minus_1;
    if (std::fabs(sterbenz.to_double() - 1.0) > 1e-12) {
        std::cerr << "SELFTEST FAIL: FloatMP Sterbenz guard-bit subtraction failed: "
                  << sterbenz.to_double() << "\n";
        return 1;
    }
    // High-cancellation rank-2 basis (>760-bit cancellation) and extreme >2^8200 NaN/Inf escalation guard
    BigInt pow385(1);
    pow385.limbs.assign(13, 0U);
    pow385.limbs[12] = 2U;  // 2^385
    BigInt big_v = pow385 + BigInt(7);
    BigMatrix cancel_basis = {{big_v, BigInt(0)}, {big_v, BigInt(1)}};
    ReductionConfig cfg_cancel;
    cfg_cancel.mode = ReductionMode::BKZ;
    cfg_cancel.beta = 2;
    cfg_cancel.verify_unimodular = true;
    ReductionStats s_cancel = LatticeReducer::reduce(cancel_basis, cfg_cancel);
    if (!s_cancel.verified_unimodular || std::fabs(s_cancel.b0_norm - 1.0) > 1e-9) {
        std::cerr << "SELFTEST FAIL: 770-bit cancellation unimodular reduction failed (b0="
                  << s_cancel.b0_norm << ")\n";
        return 1;
    }
    BigInt pow8200(1);
    pow8200.limbs.assign(257, 0U);
    pow8200.limbs[256] = 256U;  // 2^8200
    BigInt huge_v = pow8200 + BigInt(7);
    BigMatrix huge_basis = {{huge_v, BigInt(0)}, {huge_v, BigInt(1)}};
    ReductionStats s_huge = LatticeReducer::reduce(huge_basis, cfg_cancel);
    if (!s_huge.verified_unimodular || !std::isfinite(s_huge.b0_log2_norm) ||
        !std::isfinite(s_huge.gh_ratio)) {
        std::cerr << "SELFTEST FAIL: >2^8200 NaN/Inf escalation or log-metric test failed\n";
        return 1;
    }
    std::cout << "[PASS] BigInt 256-bit, FloatMP 1280-bit Sterbenz, 770-bit cancellation & >2^8200 escalation\n";

    // 2. Benchmark & unimodularity verification on d=40, 60, 82 (both q-ary HNP & high-bit knapsack)
    struct BenchCase {
        const char* name;
        int dim;
        int bits;
        bool qary;
        bool verify;
    };
    const std::vector<BenchCase> cases = {
        {"qary_d40_69bit", 40, 69, true, true},
        {"knapsack_d40_128bit", 40, 128, false, true},
        {"knapsack_d60_128bit", 60, 128, false, true},
        {"qary_d60_80bit", 60, 80, true, false},
        {"knapsack_d82_130bit", 82, 130, false, true},
        {"qary_d82_100bit", 82, 100, true, false},
    };

    for (size_t idx = 0; idx < cases.size(); ++idx) {
        const auto& tc = cases[idx];
        BigMatrix orig = tc.qary
                             ? generate_random_qary_hnp_lattice(tc.dim, tc.bits, 1337ULL + idx)
                             : generate_random_knapsack_lattice(tc.dim, tc.bits, 4242ULL + idx);

        BigMatrix b_lll = orig;
        ReductionConfig cfg_lll;
        cfg_lll.mode = ReductionMode::LLL;
        cfg_lll.delta = 0.99;
        cfg_lll.verify_unimodular = tc.verify;
        auto t0 = std::chrono::steady_clock::now();
        ReductionStats s_lll = LatticeReducer::reduce(b_lll, cfg_lll);
        auto t1 = std::chrono::steady_clock::now();
        s_lll.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        BigMatrix b_bkz = orig;
        ReductionConfig cfg_bkz;
        cfg_bkz.mode = ReductionMode::BKZ;
        cfg_bkz.beta = 20;
        cfg_bkz.delta = 0.99;
        cfg_bkz.max_tours = 20;
        cfg_bkz.verify_unimodular = tc.verify;
        auto t2 = std::chrono::steady_clock::now();
        ReductionStats s_bkz = LatticeReducer::reduce(b_bkz, cfg_bkz);
        auto t3 = std::chrono::steady_clock::now();
        s_bkz.elapsed_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();

        if (tc.verify && (!s_lll.verified_unimodular || !s_bkz.verified_unimodular)) {
            std::cerr << "SELFTEST FAIL: Unimodularity verification failed on " << tc.name << "\n";
            return 1;
        }
        if (s_bkz.b0_norm > s_lll.b0_norm * 1.0001) {
            std::cerr << "SELFTEST FAIL: BKZ-20 worse than LLL on " << tc.name << "\n";
            return 1;
        }

        std::cout << std::fixed << std::setprecision(4)
                  << "[PASS] " << tc.name
                  << " | LLL: ||b0||=" << std::setprecision(4) << s_lll.b0_norm
                  << " delta0=" << std::setprecision(6) << s_lll.root_hermite_factor
                  << " (" << std::setprecision(1) << s_lll.elapsed_ms << "ms)"
                  << " | BKZ-20: ||b0||=" << std::setprecision(4) << s_bkz.b0_norm
                  << " delta0=" << std::setprecision(6) << s_bkz.root_hermite_factor
                  << " (" << std::setprecision(1) << s_bkz.elapsed_ms << "ms, "
                  << s_bkz.bkz_tours << " tours, " << s_bkz.bkz_insertions << " ins, "
                  << s_bkz.enum_nodes << " nodes)"
                  << " | unimod=" << (tc.verify ? "VERIFIED" : "n/a")
                  << " | backend=" << s_bkz.precision_backend << "\n";
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);
    try {
        CliOptions opts = parse_cli(argc, argv);
        if (opts.selftest) {
            return run_selftest();
        }
        BigMatrix basis = read_basis_stdin();
        auto t0 = std::chrono::steady_clock::now();
        ReductionStats stats = LatticeReducer::reduce(basis, opts.cfg);
        auto t1 = std::chrono::steady_clock::now();
        stats.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        emit_json(opts.cfg, stats, basis, opts.output_basis);
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "ERROR: " << exc.what() << "\n";
        return 1;
    }
}
