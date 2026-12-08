#pragma once

#include <quadmath.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace lattice {

// Arbitrary-precision signed integer in base 2^32 (little-endian limbs).
// Guarantees exact lattice vector preservation for 256-bit/512-bit+ keys.
class BigInt {
public:
    static constexpr uint64_t BASE = 1ULL << 32;
    static constexpr uint64_t LIMB_MASK = 0xFFFFFFFFULL;

    std::vector<uint32_t> limbs;
    bool neg = false;

    BigInt() = default;

    explicit BigInt(int64_t value) { assign_i64(value); }

    void assign_i64(int64_t value) {
        limbs.clear();
        if (value == 0) {
            neg = false;
            return;
        }
        uint64_t mag = 0;
        if (value < 0) {
            neg = true;
            mag = static_cast<uint64_t>(-(value + 1)) + 1ULL;
        } else {
            neg = false;
            mag = static_cast<uint64_t>(value);
        }
        limbs.push_back(static_cast<uint32_t>(mag & LIMB_MASK));
        if (mag >> 32) {
            limbs.push_back(static_cast<uint32_t>(mag >> 32));
        }
    }

    void assign_u64(uint64_t mag, bool is_neg = false) {
        limbs.clear();
        if (mag == 0) {
            neg = false;
            return;
        }
        neg = is_neg;
        limbs.push_back(static_cast<uint32_t>(mag & LIMB_MASK));
        if (mag >> 32) {
            limbs.push_back(static_cast<uint32_t>(mag >> 32));
        }
    }

    static BigInt from_string(const std::string& raw) {
        size_t pos = 0;
        while (pos < raw.size() && std::isspace(static_cast<unsigned char>(raw[pos]))) {
            ++pos;
        }
        if (pos == raw.size()) {
            throw std::invalid_argument("Empty BigInt string");
        }
        bool is_neg = false;
        if (raw[pos] == '-') {
            is_neg = true;
            ++pos;
        } else if (raw[pos] == '+') {
            ++pos;
        }
        if (pos == raw.size() || !std::isdigit(static_cast<unsigned char>(raw[pos]))) {
            throw std::invalid_argument("Invalid BigInt string: " + raw);
        }

        BigInt result;
        constexpr uint32_t CHUNK_BASE = 1000000000U;
        constexpr size_t CHUNK_DIGITS = 9;
        while (pos < raw.size() && !std::isspace(static_cast<unsigned char>(raw[pos]))) {
            uint32_t chunk = 0;
            uint32_t mul = 1;
            size_t count = 0;
            while (pos < raw.size() && count < CHUNK_DIGITS &&
                   std::isdigit(static_cast<unsigned char>(raw[pos]))) {
                chunk = chunk * 10U + static_cast<uint32_t>(raw[pos] - '0');
                mul *= 10U;
                ++pos;
                ++count;
            }
            if (count == 0) {
                throw std::invalid_argument("Malformed BigInt digit in: " + raw);
            }
            result.mul_add_u32(count == CHUNK_DIGITS ? CHUNK_BASE : mul, chunk);
        }
        if (!result.is_zero()) {
            result.neg = is_neg;
        }
        return result;
    }

    bool is_zero() const { return limbs.empty(); }

    void trim() {
        while (!limbs.empty() && limbs.back() == 0) {
            limbs.pop_back();
        }
        if (limbs.empty()) {
            neg = false;
        }
    }

    void negate() {
        if (!is_zero()) {
            neg = !neg;
        }
    }

    BigInt operator-() const {
        BigInt out = *this;
        out.negate();
        return out;
    }

    size_t bit_length() const {
        if (limbs.empty()) {
            return 0;
        }
        uint32_t top = limbs.back();
        return (limbs.size() - 1) * 32 + (32 - static_cast<size_t>(__builtin_clz(top)));
    }

    bool fits_i64(int64_t& out) const {
        if (limbs.empty()) {
            out = 0;
            return true;
        }
        if (limbs.size() > 2) {
            return false;
        }
        uint64_t mag = limbs[0];
        if (limbs.size() == 2) {
            mag |= (static_cast<uint64_t>(limbs[1]) << 32);
        }
        if (!neg) {
            if (mag > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                return false;
            }
            out = static_cast<int64_t>(mag);
            return true;
        }
        constexpr uint64_t MAX_NEG_MAG =
            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1ULL;
        if (mag > MAX_NEG_MAG) {
            return false;
        }
        if (mag == MAX_NEG_MAG) {
            out = std::numeric_limits<int64_t>::min();
            return true;
        }
        out = -static_cast<int64_t>(mag);
        return true;
    }

    static int cmp_abs(const BigInt& a, const BigInt& b) {
        if (a.limbs.size() != b.limbs.size()) {
            return a.limbs.size() < b.limbs.size() ? -1 : 1;
        }
        for (size_t i = a.limbs.size(); i-- > 0;) {
            if (a.limbs[i] != b.limbs[i]) {
                return a.limbs[i] < b.limbs[i] ? -1 : 1;
            }
        }
        return 0;
    }

    static int cmp(const BigInt& a, const BigInt& b) {
        if (a.neg != b.neg) {
            return a.neg ? -1 : 1;
        }
        int mag = cmp_abs(a, b);
        return a.neg ? -mag : mag;
    }

    bool operator==(const BigInt& other) const {
        return neg == other.neg && limbs == other.limbs;
    }
    bool operator!=(const BigInt& other) const { return !(*this == other); }
    bool operator<(const BigInt& other) const { return cmp(*this, other) < 0; }

    static void add_abs_into(std::vector<uint32_t>& dst, const std::vector<uint32_t>& src) {
        const size_t n = std::max(dst.size(), src.size());
        dst.resize(n, 0);
        uint64_t carry = 0;
        for (size_t i = 0; i < n; ++i) {
            uint64_t sum = carry + dst[i] + (i < src.size() ? src[i] : 0ULL);
            dst[i] = static_cast<uint32_t>(sum & LIMB_MASK);
            carry = sum >> 32;
        }
        if (carry) {
            dst.push_back(static_cast<uint32_t>(carry));
        }
    }

    // Assumes |a| >= |b|.
    static void sub_abs_into(std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        int64_t borrow = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            int64_t diff = static_cast<int64_t>(a[i]) -
                           (i < b.size() ? static_cast<int64_t>(b[i]) : 0LL) - borrow;
            if (diff < 0) {
                diff += static_cast<int64_t>(BASE);
                borrow = 1;
            } else {
                borrow = 0;
            }
            a[i] = static_cast<uint32_t>(diff);
        }
    }

    BigInt& operator+=(const BigInt& rhs) {
        if (rhs.is_zero()) {
            return *this;
        }
        if (is_zero()) {
            *this = rhs;
            return *this;
        }
        if (neg == rhs.neg) {
            add_abs_into(limbs, rhs.limbs);
            return *this;
        }
        int c = cmp_abs(*this, rhs);
        if (c == 0) {
            limbs.clear();
            neg = false;
            return *this;
        }
        if (c > 0) {
            sub_abs_into(limbs, rhs.limbs);
            trim();
        } else {
            std::vector<uint32_t> tmp = rhs.limbs;
            sub_abs_into(tmp, limbs);
            limbs.swap(tmp);
            neg = rhs.neg;
            trim();
        }
        return *this;
    }

    BigInt& operator-=(const BigInt& rhs) {
        if (rhs.is_zero()) {
            return *this;
        }
        if (this == &rhs) {
            limbs.clear();
            neg = false;
            return *this;
        }
        if (is_zero()) {
            *this = rhs;
            neg = !rhs.neg;
            return *this;
        }
        if (neg != rhs.neg) {
            add_abs_into(limbs, rhs.limbs);
            return *this;
        }
        int c = cmp_abs(*this, rhs);
        if (c == 0) {
            limbs.clear();
            neg = false;
            return *this;
        }
        if (c > 0) {
            sub_abs_into(limbs, rhs.limbs);
            trim();
        } else {
            std::vector<uint32_t> tmp = rhs.limbs;
            sub_abs_into(tmp, limbs);
            limbs.swap(tmp);
            neg = !rhs.neg;
            trim();
        }
        return *this;
    }

    friend BigInt operator+(BigInt lhs, const BigInt& rhs) {
        lhs += rhs;
        return lhs;
    }

    friend BigInt operator-(BigInt lhs, const BigInt& rhs) {
        lhs -= rhs;
        return lhs;
    }

    void mul_add_u32(uint32_t factor, uint32_t addend) {
        uint64_t carry = addend;
        for (uint32_t& limb : limbs) {
            uint64_t prod = static_cast<uint64_t>(limb) * factor + carry;
            limb = static_cast<uint32_t>(prod & LIMB_MASK);
            carry = prod >> 32;
        }
        if (carry) {
            limbs.push_back(static_cast<uint32_t>(carry));
        }
        trim();
    }

    static BigInt mul_u64_mag(const BigInt& a, uint64_t factor, bool out_neg) {
        if (a.is_zero() || factor == 0) {
            return BigInt();
        }
        BigInt out;
        out.neg = out_neg;
        if (factor <= LIMB_MASK) {
            uint32_t f32 = static_cast<uint32_t>(factor);
            out.limbs.resize(a.limbs.size() + 1, 0);
            uint64_t carry = 0;
            for (size_t i = 0; i < a.limbs.size(); ++i) {
                uint64_t prod = static_cast<uint64_t>(a.limbs[i]) * f32 + carry;
                out.limbs[i] = static_cast<uint32_t>(prod & LIMB_MASK);
                carry = prod >> 32;
            }
            out.limbs[a.limbs.size()] = static_cast<uint32_t>(carry);
            out.trim();
            return out;
        }
        uint64_t f_lo = factor & LIMB_MASK;
        uint64_t f_hi = factor >> 32;
        out.limbs.assign(a.limbs.size() + 2, 0);
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            uint64_t al = a.limbs[i];
            uint64_t p0 = al * f_lo + out.limbs[i];
            out.limbs[i] = static_cast<uint32_t>(p0 & LIMB_MASK);
            uint64_t carry = p0 >> 32;

            uint64_t p1 = al * f_hi + out.limbs[i + 1] + carry;
            out.limbs[i + 1] = static_cast<uint32_t>(p1 & LIMB_MASK);
            uint64_t carry2 = p1 >> 32;

            size_t idx = i + 2;
            while (carry2) {
                uint64_t s = out.limbs[idx] + carry2;
                out.limbs[idx] = static_cast<uint32_t>(s & LIMB_MASK);
                carry2 = s >> 32;
                ++idx;
            }
        }
        out.trim();
        return out;
    }

    friend BigInt operator*(const BigInt& a, const BigInt& b) {
        if (a.is_zero() || b.is_zero()) {
            return BigInt();
        }
        BigInt out;
        out.neg = (a.neg != b.neg);
        out.limbs.assign(a.limbs.size() + b.limbs.size(), 0);
        for (size_t i = 0; i < a.limbs.size(); ++i) {
            uint64_t carry = 0;
            uint64_t ai = a.limbs[i];
            for (size_t j = 0; j < b.limbs.size(); ++j) {
                uint64_t prod = ai * b.limbs[j] + out.limbs[i + j] + carry;
                out.limbs[i + j] = static_cast<uint32_t>(prod & LIMB_MASK);
                carry = prod >> 32;
            }
            out.limbs[i + b.limbs.size()] = static_cast<uint32_t>(carry);
        }
        out.trim();
        return out;
    }

    // Fast in-place fused multiply-add: *this += v * q (zero extra BigInt copies when |q| <= 1).
    void add_mul_i64(const BigInt& v, int64_t q) {
        if (q == 0 || v.is_zero()) {
            return;
        }
        if (q == 1) {
            *this += v;
            return;
        }
        if (q == -1) {
            *this -= v;
            return;
        }
        bool q_neg = q < 0;
        uint64_t q_mag = q_neg ? (static_cast<uint64_t>(-(q + 1)) + 1ULL) : static_cast<uint64_t>(q);
        BigInt term = mul_u64_mag(v, q_mag, v.neg != q_neg);
        *this += term;
    }

    void add_mul_big(const BigInt& v, const BigInt& q) {
        if (q.is_zero() || v.is_zero()) {
            return;
        }
        int64_t q64 = 0;
        if (q.fits_i64(q64)) {
            add_mul_i64(v, q64);
            return;
        }
        *this += (v * q);
    }

    __float128 to_float128() const {
        if (limbs.empty()) {
            return static_cast<__float128>(0.0);
        }
        const size_t n = limbs.size();
        // Take up to 5 32-bit limbs so the top 113 significand bits are always preserved
        // even when the most significant limb only has 1 bit set.
        const size_t take = std::min<size_t>(n, 5);
        __float128 val = static_cast<__float128>(0.0);
        const __float128 scale = static_cast<__float128>(4294967296.0);
        for (size_t i = 0; i < take; ++i) {
            val = val * scale + static_cast<__float128>(limbs[n - 1 - i]);
        }
        if (n > take) {
            val = ldexpq(val, static_cast<int>((n - take) * 32));
        }
        return neg ? -val : val;
    }

    double approx_log2() const {
        if (limbs.empty()) {
            return -std::numeric_limits<double>::infinity();
        }
        const size_t n = limbs.size();
        const size_t take = std::min<size_t>(n, 3);
        double top = 0.0;
        for (size_t i = 0; i < take; ++i) {
            top = top * 4294967296.0 + static_cast<double>(limbs[n - 1 - i]);
        }
        return std::log2(top) + static_cast<double>((n - take) * 32);
    }

    double to_double() const { return static_cast<double>(to_float128()); }

    static BigInt from_float128_round(__float128 x) {
        if (!finiteq(x)) {
            throw std::runtime_error("Non-finite __float128 passed to BigInt::from_float128_round");
        }
        if (x == static_cast<__float128>(0.0)) {
            return BigInt();
        }
        __float128 rounded = rintq(x);
        if (rounded == static_cast<__float128>(0.0)) {
            return BigInt();
        }
        bool is_neg = rounded < static_cast<__float128>(0.0);
        __float128 mag = is_neg ? -rounded : rounded;
        if (mag < static_cast<__float128>(9223372036854775808.0)) {
            uint64_t u = static_cast<uint64_t>(mag);
            BigInt out;
            out.assign_u64(u, is_neg);
            return out;
        }
        int exp2 = 0;
        __float128 frac = frexpq(mag, &exp2);
        constexpr int MAX_CONVERTIBLE_EXP = 65536;
        if (exp2 > MAX_CONVERTIBLE_EXP) {
            throw std::runtime_error("Exponent overflow in BigInt::from_float128_round");
        }
        // Extract up to 113 significant bits and place them at bit position exp2 - 113.
        constexpr int MANT_BITS = 113;
        __float128 scaled = ldexpq(frac, MANT_BITS);
        unsigned __int128 hi_bits = static_cast<unsigned __int128>(scaled);
        int shift = exp2 - MANT_BITS;
        BigInt out;
        out.neg = is_neg;
        if (shift <= 0) {
            hi_bits >>= (-shift);
            while (hi_bits > 0) {
                out.limbs.push_back(static_cast<uint32_t>(hi_bits & LIMB_MASK));
                hi_bits >>= 32;
            }
            out.trim();
            return out;
        }
        size_t word_shift = static_cast<size_t>(shift / 32);
        int bit_shift = shift % 32;
        out.limbs.assign(word_shift, 0);
        uint64_t carry = 0;
        while (hi_bits > 0 || carry > 0) {
            uint64_t low_word = static_cast<uint64_t>(hi_bits & LIMB_MASK);
            uint64_t combined = (low_word << bit_shift) | carry;
            out.limbs.push_back(static_cast<uint32_t>(combined & LIMB_MASK));
            carry = combined >> 32;
            hi_bits >>= 32;
        }
        out.trim();
        return out;
    }

    std::string to_string() const {
        if (is_zero()) {
            return "0";
        }
        std::vector<uint32_t> tmp = limbs;
        std::vector<uint32_t> chunks;
        constexpr uint32_t CHUNK_BASE = 1000000000U;
        while (!tmp.empty()) {
            uint64_t rem = 0;
            for (size_t i = tmp.size(); i-- > 0;) {
                uint64_t cur = (rem << 32) | tmp[i];
                tmp[i] = static_cast<uint32_t>(cur / CHUNK_BASE);
                rem = cur % CHUNK_BASE;
            }
            chunks.push_back(static_cast<uint32_t>(rem));
            while (!tmp.empty() && tmp.back() == 0) {
                tmp.pop_back();
            }
        }
        std::string out;
        if (neg) {
            out.push_back('-');
        }
        out += std::to_string(chunks.back());
        for (size_t i = chunks.size() - 1; i-- > 0;) {
            std::string part = std::to_string(chunks[i]);
            if (part.size() < 9) {
                out.append(9 - part.size(), '0');
            }
            out += part;
        }
        return out;
    }
};

inline BigInt dot_exact(const std::vector<BigInt>& a, const std::vector<BigInt>& b) {
    BigInt acc;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!a[i].is_zero() && !b[i].is_zero()) {
            acc.add_mul_big(a[i], b[i]);
        }
    }
    return acc;
}

}  // namespace lattice
