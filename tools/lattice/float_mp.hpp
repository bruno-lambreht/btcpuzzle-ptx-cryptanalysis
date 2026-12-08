#pragma once

#include "bigint.hpp"

#include <quadmath.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace lattice {

// Stack-allocated 1280-bit normalized binary floating-point number (~385 decimal digits).
// Handles Coppersmith m=2/d=25 high-cancellation bases (>760 bits dynamic range) where
// both 113-bit __float128 and 640-bit mantissas suffer catastrophic cancellation.
class FloatMP {
public:
    static constexpr int LIMBS = 20;
    static constexpr int BITS = LIMBS * 64;

    uint64_t m[LIMBS]{};
    int64_t exp = 0;
    bool neg = false;
    bool zero = true;

    FloatMP() = default;

    static FloatMP make_zero() { return FloatMP(); }

    static FloatMP from_double(double x) {
        FloatMP out;
        if (x == 0.0 || !std::isfinite(x)) {
            return out;
        }
        out.zero = false;
        out.neg = std::signbit(x);
        int e = 0;
        double f = std::frexp(std::fabs(x), &e);
        uint64_t sig53 = static_cast<uint64_t>(std::ldexp(f, 53));
        out.m[LIMBS - 1] = sig53 << 11;
        out.exp = static_cast<int64_t>(e);
        return out;
    }

    static FloatMP from_int64(int64_t x) {
        if (x == 0) {
            return make_zero();
        }
        FloatMP out;
        out.zero = false;
        uint64_t mag = 0;
        if (x < 0) {
            out.neg = true;
            mag = static_cast<uint64_t>(-(x + 1)) + 1ULL;
        } else {
            mag = static_cast<uint64_t>(x);
        }
        int lz = __builtin_clzll(mag);
        out.m[LIMBS - 1] = mag << lz;
        out.exp = 64 - lz;
        return out;
    }

    static FloatMP from_bigint(const BigInt& v) {
        if (v.is_zero()) {
            return make_zero();
        }
        FloatMP out;
        out.zero = false;
        out.neg = v.neg;
        const int64_t bl = static_cast<int64_t>(v.bit_length());
        out.exp = bl;

        auto limb_or_zero = [&](int64_t idx) -> uint32_t {
            if (idx < 0 || idx >= static_cast<int64_t>(v.limbs.size())) {
                return 0U;
            }
            return v.limbs[static_cast<size_t>(idx)];
        };

        for (int k = 0; k < LIMBS; ++k) {
            int64_t low_bit = bl - static_cast<int64_t>(k + 1) * 64;
            if (low_bit + 64 <= 0) {
                out.m[LIMBS - 1 - k] = 0ULL;
                continue;
            }
            int64_t w_idx = (low_bit >= 0) ? (low_bit / 32) : -((-low_bit + 31) / 32);
            int b_off = static_cast<int>(low_bit - w_idx * 32);
            uint64_t w0 = limb_or_zero(w_idx);
            uint64_t w1 = limb_or_zero(w_idx + 1);
            uint64_t lo64 = (w1 << 32) | w0;
            if (b_off == 0) {
                out.m[LIMBS - 1 - k] = lo64;
            } else {
                uint64_t w2 = limb_or_zero(w_idx + 2);
                out.m[LIMBS - 1 - k] = (lo64 >> b_off) | (w2 << (64 - b_off));
            }
        }
        return out;
    }

    static FloatMP half() {
        FloatMP out;
        out.zero = false;
        out.neg = false;
        out.exp = 0;
        out.m[LIMBS - 1] = 1ULL << 63;
        return out;
    }

    FloatMP abs_val() const {
        FloatMP out = *this;
        out.neg = false;
        return out;
    }

    FloatMP operator-() const {
        FloatMP out = *this;
        if (!out.zero) {
            out.neg = !out.neg;
        }
        return out;
    }

    __float128 to_float128() const {
        if (zero) {
            return static_cast<__float128>(0.0);
        }
        unsigned __int128 top128 =
            (static_cast<unsigned __int128>(m[LIMBS - 1]) << 64) | m[LIMBS - 2];
        __float128 val = ldexpq(static_cast<__float128>(top128), static_cast<int>(exp - 128));
        return neg ? -val : val;
    }

    double to_double() const {
        if (zero) {
            return 0.0;
        }
        double top = std::ldexp(static_cast<double>(m[LIMBS - 1]), static_cast<int>(exp - 64));
        return neg ? -top : top;
    }

    double log2_val() const {
        if (zero || neg) {
            return -std::numeric_limits<double>::infinity();
        }
        return std::log2(static_cast<double>(m[LIMBS - 1])) + static_cast<double>(exp - 64);
    }

    double ln_val() const {
        constexpr double LN2 = 0.693147180559945309417232121458176568;
        return log2_val() * LN2;
    }

    static int cmp_abs(const FloatMP& a, const FloatMP& b) {
        if (a.zero && b.zero) {
            return 0;
        }
        if (a.zero) {
            return -1;
        }
        if (b.zero) {
            return 1;
        }
        if (a.exp != b.exp) {
            return a.exp < b.exp ? -1 : 1;
        }
        for (int i = LIMBS - 1; i >= 0; --i) {
            if (a.m[i] != b.m[i]) {
                return a.m[i] < b.m[i] ? -1 : 1;
            }
        }
        return 0;
    }

    static int cmp(const FloatMP& a, const FloatMP& b) {
        if (a.zero && b.zero) {
            return 0;
        }
        if (a.zero) {
            return b.neg ? 1 : -1;
        }
        if (b.zero) {
            return a.neg ? -1 : 1;
        }
        if (a.neg != b.neg) {
            return a.neg ? -1 : 1;
        }
        int c = cmp_abs(a, b);
        return a.neg ? -c : c;
    }

    bool operator<(const FloatMP& rhs) const { return cmp(*this, rhs) < 0; }
    bool operator<=(const FloatMP& rhs) const { return cmp(*this, rhs) <= 0; }
    bool operator>(const FloatMP& rhs) const { return cmp(*this, rhs) > 0; }
    bool operator>=(const FloatMP& rhs) const { return cmp(*this, rhs) >= 0; }

    static FloatMP add_signed(const FloatMP& a, const FloatMP& b) {
        if (a.zero) {
            return b;
        }
        if (b.zero) {
            return a;
        }
        int c = cmp_abs(a, b);
        if (c == 0 && a.neg != b.neg) {
            return make_zero();
        }
        const FloatMP& hi = (c >= 0) ? a : b;
        const FloatMP& lo = (c >= 0) ? b : a;
        int64_t shift = hi.exp - lo.exp;
        if (shift >= BITS + 1) {
            return hi;
        }

        uint64_t lo_shifted[LIMBS]{};
        int w_shift = static_cast<int>(shift / 64);
        int b_shift = static_cast<int>(shift % 64);
        // Retain 1 guard bit below bit 0 so opposite-sign cancellation obeys Sterbenz's lemma exactly.
        uint64_t guard = 0ULL;
        if (shift > 0 && shift <= BITS) {
            int g_w = static_cast<int>((shift - 1) / 64);
            int g_b = static_cast<int>((shift - 1) % 64);
            if (g_w < LIMBS) {
                guard = (lo.m[g_w] >> g_b) & 1ULL;
            }
        }
        if (w_shift < LIMBS) {
            for (int i = 0; i < LIMBS - w_shift; ++i) {
                uint64_t cur = lo.m[i + w_shift];
                if (b_shift == 0) {
                    lo_shifted[i] = cur;
                } else {
                    uint64_t next = (i + w_shift + 1 < LIMBS) ? lo.m[i + w_shift + 1] : 0ULL;
                    lo_shifted[i] = (cur >> b_shift) | (next << (64 - b_shift));
                }
            }
        }

        FloatMP out;
        out.zero = false;
        out.neg = hi.neg;
        out.exp = hi.exp;

        if (hi.neg == lo.neg) {
            unsigned __int128 carry = 0;
            for (int i = 0; i < LIMBS; ++i) {
                unsigned __int128 sum = static_cast<unsigned __int128>(hi.m[i]) +
                                        static_cast<unsigned __int128>(lo_shifted[i]) + carry;
                out.m[i] = static_cast<uint64_t>(sum);
                carry = sum >> 64;
            }
            if (carry) {
                for (int i = 0; i < LIMBS - 1; ++i) {
                    out.m[i] = (out.m[i] >> 1) | (out.m[i + 1] << 63);
                }
                out.m[LIMBS - 1] = (out.m[LIMBS - 1] >> 1) | (1ULL << 63);
                out.exp += 1;
            }
            return out;
        }

        // Subtract magnitudes with guard bit: (hi * 2) - (lo_shifted * 2 + guard).
        unsigned __int128 borrow = guard;
        for (int i = 0; i < LIMBS; ++i) {
            unsigned __int128 sub = static_cast<unsigned __int128>(lo_shifted[i]) + borrow;
            if (hi.m[i] >= sub) {
                out.m[i] = static_cast<uint64_t>(hi.m[i] - sub);
                borrow = 0;
            } else {
                out.m[i] = static_cast<uint64_t>((static_cast<unsigned __int128>(1) << 64) +
                                                 hi.m[i] - sub);
                borrow = 1;
            }
        }
        out.normalize_with_guard(guard);
        return out;
    }

    void normalize_with_guard(uint64_t guard_bit) {
        int top_limb = LIMBS - 1;
        while (top_limb >= 0 && m[top_limb] == 0ULL) {
            --top_limb;
        }
        if (top_limb < 0) {
            if (guard_bit != 0ULL) {
                m[LIMBS - 1] = 1ULL << 63;
                exp -= BITS;
                return;
            }
            zero = true;
            neg = false;
            exp = 0;
            return;
        }
        int limb_shift = (LIMBS - 1) - top_limb;
        int bit_shift = __builtin_clzll(m[top_limb]);
        int total_shift = limb_shift * 64 + bit_shift;
        if (total_shift == 0) {
            return;
        }
        if (limb_shift > 0) {
            for (int i = LIMBS - 1; i >= limb_shift; --i) {
                m[i] = m[i - limb_shift];
            }
            for (int i = 0; i < limb_shift; ++i) {
                m[i] = 0ULL;
            }
        }
        if (bit_shift > 0) {
            for (int i = LIMBS - 1; i > 0; --i) {
                m[i] = (m[i] << bit_shift) | (m[i - 1] >> (64 - bit_shift));
            }
            m[0] <<= bit_shift;
        }
        if (guard_bit != 0ULL) {
            int g_pos = total_shift - 1;
            m[g_pos / 64] |= (1ULL << (g_pos % 64));
        }
        exp -= total_shift;
    }

    void normalize() { normalize_with_guard(0ULL); }

    friend FloatMP operator+(const FloatMP& a, const FloatMP& b) { return add_signed(a, b); }
    friend FloatMP operator-(const FloatMP& a, const FloatMP& b) { return add_signed(a, -b); }

    FloatMP& operator+=(const FloatMP& rhs) {
        *this = *this + rhs;
        return *this;
    }
    FloatMP& operator-=(const FloatMP& rhs) {
        *this = *this - rhs;
        return *this;
    }

    friend FloatMP operator*(const FloatMP& a, const FloatMP& b) {
        if (a.zero || b.zero) {
            return make_zero();
        }
        uint64_t prod[2 * LIMBS]{};
        for (int i = 0; i < LIMBS; ++i) {
            if (a.m[i] == 0ULL) {
                continue;
            }
            unsigned __int128 carry = 0;
            unsigned __int128 ai = a.m[i];
            for (int j = 0; j < LIMBS; ++j) {
                unsigned __int128 cur = ai * b.m[j] + prod[i + j] + carry;
                prod[i + j] = static_cast<uint64_t>(cur);
                carry = cur >> 64;
            }
            prod[i + LIMBS] = static_cast<uint64_t>(carry);
        }

        FloatMP out;
        out.zero = false;
        out.neg = (a.neg != b.neg);
        out.exp = a.exp + b.exp;

        if ((prod[2 * LIMBS - 1] & (1ULL << 63)) != 0ULL) {
            for (int i = 0; i < LIMBS; ++i) {
                out.m[i] = prod[LIMBS + i];
            }
            // Round to nearest using bit 63 of prod[LIMBS - 1].
            if (prod[LIMBS - 1] & (1ULL << 63)) {
                unsigned __int128 carry = 1;
                for (int i = 0; i < LIMBS && carry; ++i) {
                    unsigned __int128 s = static_cast<unsigned __int128>(out.m[i]) + carry;
                    out.m[i] = static_cast<uint64_t>(s);
                    carry = s >> 64;
                }
                if (carry) {
                    for (int i = 0; i < LIMBS - 1; ++i) {
                        out.m[i] = (out.m[i] >> 1) | (out.m[i + 1] << 63);
                    }
                    out.m[LIMBS - 1] = (out.m[LIMBS - 1] >> 1) | (1ULL << 63);
                    out.exp += 1;
                }
            }
        } else {
            // Product is in [0.25, 0.5): left-shift by 1 bit and decrement exp.
            for (int i = 0; i < LIMBS; ++i) {
                out.m[i] = (prod[LIMBS + i] << 1) | (prod[LIMBS + i - 1] >> 63);
            }
            out.exp -= 1;
            if (prod[LIMBS - 1] & (1ULL << 62)) {
                unsigned __int128 carry = 1;
                for (int i = 0; i < LIMBS && carry; ++i) {
                    unsigned __int128 s = static_cast<unsigned __int128>(out.m[i]) + carry;
                    out.m[i] = static_cast<uint64_t>(s);
                    carry = s >> 64;
                }
                if (carry) {
                    for (int i = 0; i < LIMBS - 1; ++i) {
                        out.m[i] = (out.m[i] >> 1) | (out.m[i + 1] << 63);
                    }
                    out.m[LIMBS - 1] = (out.m[LIMBS - 1] >> 1) | (1ULL << 63);
                    out.exp += 1;
                }
            }
        }
        return out;
    }

    static FloatMP reciprocal(const FloatMP& b) {
        if (b.zero) {
            throw std::runtime_error("FloatMP division by zero");
        }
        FloatMP b_norm = b.abs_val();
        b_norm.exp = 0;
        FloatMP r = FloatMP::from_double(1.0 / b_norm.to_double());
        const FloatMP two = FloatMP::from_int64(2);
        // 5 Newton-Raphson iterations expand precision: 53 -> 106 -> 212 -> 424 -> 848 -> 1696 bits (> 1280).
        for (int iter = 0; iter < 5; ++iter) {
            r = r * (two - b_norm * r);
        }
        r.exp -= b.exp;
        r.neg = b.neg;
        return r;
    }

    friend FloatMP operator/(const FloatMP& a, const FloatMP& b) {
        if (a.zero) {
            return make_zero();
        }
        return a * reciprocal(b);
    }

    BigInt round_to_bigint() const {
        if (zero) {
            return BigInt();
        }
        FloatMP mag = abs_val() + half();
        if (mag.zero || mag.exp <= 0) {
            return BigInt();
        }
        const int64_t int_bits = mag.exp;
        const size_t num_u32 = static_cast<size_t>((int_bits + 31) / 32);
        BigInt out;
        out.neg = neg;
        out.limbs.assign(num_u32, 0U);

        // Extract bit positions [0, int_bits) from mag.m where bit (int_bits - 1) is bit (BITS - 1) of mag.m.
        for (size_t w = 0; w < num_u32; ++w) {
            int64_t bit_lo = static_cast<int64_t>(w) * 32;
            // Corresponding bit position in mag.m (0..BITS-1):
            int64_t m_bit_lo = static_cast<int64_t>(BITS) - int_bits + bit_lo;
            if (m_bit_lo + 32 <= 0) {
                continue;
            }
            uint32_t word = 0U;
            for (int b = 0; b < 32; ++b) {
                int64_t mb = m_bit_lo + b;
                if (mb >= 0 && mb < BITS) {
                    int limb_idx = static_cast<int>(mb / 64);
                    int bit_idx = static_cast<int>(mb % 64);
                    if ((mag.m[limb_idx] >> bit_idx) & 1ULL) {
                        word |= (1U << b);
                    }
                }
            }
            out.limbs[w] = word;
        }
        out.trim();
        return out;
    }
};

template <typename FloatT>
struct FloatTraits;

template <>
struct FloatTraits<__float128> {
    static constexpr const char* NAME = "float128";
    static __float128 zero() { return static_cast<__float128>(0.0); }
    static __float128 from_double(double x) { return static_cast<__float128>(x); }
    static __float128 from_int64(int64_t x) { return static_cast<__float128>(x); }
    static __float128 from_bigint(const BigInt& x) { return x.to_float128(); }
    static __float128 abs_val(__float128 x) { return fabsq(x); }
    static __float128 inv(__float128 x) { return static_cast<__float128>(1.0) / x; }
    static double to_double(__float128 x) { return static_cast<double>(x); }
    static __float128 to_float128(__float128 x) { return x; }
    static BigInt round_to_bigint(__float128 x) { return BigInt::from_float128_round(x); }
    static bool is_positive(__float128 x) { return finiteq(x) && x > static_cast<__float128>(0.0); }
    // Escalate to 1280-bit FloatMP on non-finite values or >73 bits cancelled out of 113-bit mantissa.
    static bool has_cancellation(__float128 b_norm_sq, __float128 g_diag) {
        if (!finiteq(b_norm_sq) || !finiteq(g_diag) || b_norm_sq <= static_cast<__float128>(0.0)) {
            return true;
        }
        return b_norm_sq < g_diag * static_cast<__float128>(1e-21);
    }
};

template <>
struct FloatTraits<FloatMP> {
    static constexpr const char* NAME = "float1280";
    static constexpr int64_t MAX_SAFE_CANCEL_BITS = FloatMP::BITS - 80;
    static FloatMP zero() { return FloatMP::make_zero(); }
    static FloatMP from_double(double x) { return FloatMP::from_double(x); }
    static FloatMP from_int64(int64_t x) { return FloatMP::from_int64(x); }
    static FloatMP from_bigint(const BigInt& x) { return FloatMP::from_bigint(x); }
    static FloatMP abs_val(const FloatMP& x) { return x.abs_val(); }
    static FloatMP inv(const FloatMP& x) { return FloatMP::reciprocal(x); }
    static double to_double(const FloatMP& x) { return x.to_double(); }
    static __float128 to_float128(const FloatMP& x) { return x.to_float128(); }
    static BigInt round_to_bigint(const FloatMP& x) { return x.round_to_bigint(); }
    static bool is_positive(const FloatMP& x) { return !x.zero && !x.neg; }
    static bool has_cancellation(const FloatMP& b_norm_sq, const FloatMP& g_diag) {
        if (b_norm_sq.zero || b_norm_sq.neg) {
            return true;
        }
        if (!g_diag.zero && (g_diag.exp - b_norm_sq.exp) > MAX_SAFE_CANCEL_BITS) {
            return true;
        }
        return false;
    }
};

}  // namespace lattice
