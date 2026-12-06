use std::cmp::Ordering;

pub const SECP256K1_P: [u64; 4] = [
    0xFFFF_FFFE_FFFF_FC2F,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
    0xFFFF_FFFF_FFFF_FFFF,
];

// 2^256 ≡ 2^32 + 977 (mod p)
pub const SECP256K1_REDUCE_K: u64 = 0x1_0000_03D1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FieldElement {
    pub limbs: [u64; 4],
}

impl FieldElement {
    pub const ZERO: Self = Self { limbs: [0, 0, 0, 0] };
    pub const ONE: Self = Self { limbs: [1, 0, 0, 0] };
    pub const SEVEN: Self = Self { limbs: [7, 0, 0, 0] };

    pub const fn from_limbs(limbs: [u64; 4]) -> Self {
        Self { limbs }
    }

    pub fn from_be_bytes(bytes: &[u8; 32]) -> Result<Self, String> {
        let l3 = u64::from_be_bytes(bytes[0..8].try_into().unwrap());
        let l2 = u64::from_be_bytes(bytes[8..16].try_into().unwrap());
        let l1 = u64::from_be_bytes(bytes[16..24].try_into().unwrap());
        let l0 = u64::from_be_bytes(bytes[24..32].try_into().unwrap());
        let candidate = Self {
            limbs: [l0, l1, l2, l3],
        };
        if cmp_limbs(&candidate.limbs, &SECP256K1_P) != Ordering::Less {
            return Err("Field element >= secp256k1 prime p".to_string());
        }
        Ok(candidate)
    }

    pub fn to_be_bytes(&self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..8].copy_from_slice(&self.limbs[3].to_be_bytes());
        out[8..16].copy_from_slice(&self.limbs[2].to_be_bytes());
        out[16..24].copy_from_slice(&self.limbs[1].to_be_bytes());
        out[24..32].copy_from_slice(&self.limbs[0].to_be_bytes());
        out
    }

    pub fn to_u32_limbs(&self) -> [u32; 8] {
        [
            self.limbs[0] as u32,
            (self.limbs[0] >> 32) as u32,
            self.limbs[1] as u32,
            (self.limbs[1] >> 32) as u32,
            self.limbs[2] as u32,
            (self.limbs[2] >> 32) as u32,
            self.limbs[3] as u32,
            (self.limbs[3] >> 32) as u32,
        ]
    }

    pub fn from_u32_limbs(w: [u32; 8]) -> Self {
        Self {
            limbs: [
                (w[0] as u64) | ((w[1] as u64) << 32),
                (w[2] as u64) | ((w[3] as u64) << 32),
                (w[4] as u64) | ((w[5] as u64) << 32),
                (w[6] as u64) | ((w[7] as u64) << 32),
            ],
        }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        (self.limbs[0] | self.limbs[1] | self.limbs[2] | self.limbs[3]) == 0
    }

    #[inline]
    pub fn is_odd(&self) -> bool {
        (self.limbs[0] & 1) == 1
    }

    #[inline]
    pub fn add(&self, rhs: &Self) -> Self {
        let (r0, c0) = self.limbs[0].overflowing_add(rhs.limbs[0]);
        let (t1, c1a) = self.limbs[1].overflowing_add(rhs.limbs[1]);
        let (r1, c1b) = t1.overflowing_add(c0 as u64);
        let (t2, c2a) = self.limbs[2].overflowing_add(rhs.limbs[2]);
        let (r2, c2b) = t2.overflowing_add((c1a | c1b) as u64);
        let (t3, c3a) = self.limbs[3].overflowing_add(rhs.limbs[3]);
        let (r3, c3b) = t3.overflowing_add((c2a | c2b) as u64);
        let carry = c3a | c3b;

        let mut res = [r0, r1, r2, r3];
        if carry || cmp_limbs(&res, &SECP256K1_P) != Ordering::Less {
            res = sub_limbs_wrapping(&res, &SECP256K1_P);
        }
        Self { limbs: res }
    }

    #[inline]
    pub fn sub(&self, rhs: &Self) -> Self {
        let (r0, b0) = self.limbs[0].overflowing_sub(rhs.limbs[0]);
        let (t1, b1a) = self.limbs[1].overflowing_sub(rhs.limbs[1]);
        let (r1, b1b) = t1.overflowing_sub(b0 as u64);
        let (t2, b2a) = self.limbs[2].overflowing_sub(rhs.limbs[2]);
        let (r2, b2b) = t2.overflowing_sub((b1a | b1b) as u64);
        let (t3, b3a) = self.limbs[3].overflowing_sub(rhs.limbs[3]);
        let (r3, b3b) = t3.overflowing_sub((b2a | b2b) as u64);
        let borrow = b3a | b3b;

        let mut res = [r0, r1, r2, r3];
        if borrow {
            res = add_limbs_wrapping(&res, &SECP256K1_P);
        }
        Self { limbs: res }
    }

    #[inline]
    pub fn neg(&self) -> Self {
        if self.is_zero() {
            return Self::ZERO;
        }
        Self {
            limbs: sub_limbs_wrapping(&SECP256K1_P, &self.limbs),
        }
    }

    #[inline]
    pub fn mul(&self, rhs: &Self) -> Self {
        let mut prod = [0u64; 8];
        for i in 0..4 {
            let mut carry: u128 = 0;
            let a = self.limbs[i] as u128;
            for j in 0..4 {
                let acc = (prod[i + j] as u128) + a * (rhs.limbs[j] as u128) + carry;
                prod[i + j] = acc as u64;
                carry = acc >> 64;
            }
            prod[i + 4] = carry as u64;
        }
        reduce_512(&prod)
    }

    #[inline]
    pub fn sqr(&self) -> Self {
        self.mul(self)
    }

    pub fn sqr_n(&self, count: u32) -> Self {
        let mut acc = *self;
        for _ in 0..count {
            acc = acc.sqr();
        }
        acc
    }

    /// Modular inverse via secp256k1 optimal Fermat addition chain for a^(p - 2) mod p.
    pub fn inv(&self) -> Self {
        if self.is_zero() {
            return Self::ZERO;
        }
        let x2 = self.sqr().mul(self);
        let x3 = x2.sqr().mul(self);
        let x6 = x3.sqr_n(3).mul(&x3);
        let x9 = x6.sqr_n(3).mul(&x3);
        let x11 = x9.sqr_n(2).mul(&x2);
        let x22 = x11.sqr_n(11).mul(&x11);
        let x44 = x22.sqr_n(22).mul(&x22);
        let x88 = x44.sqr_n(44).mul(&x44);
        let x176 = x88.sqr_n(88).mul(&x88);
        let x220 = x176.sqr_n(44).mul(&x44);
        let x223 = x220.sqr_n(3).mul(&x3);

        let t = x223.sqr_n(23).mul(&x22);
        let t = t.sqr_n(5).mul(self);
        let t = t.sqr_n(3).mul(&x2);
        t.sqr_n(2).mul(self)
    }

    /// Square root in F_p using Euler criterion p ≡ 3 (mod 4): y = a^((p + 1) / 4) mod p.
    pub fn sqrt(&self) -> Option<Self> {
        let x2 = self.sqr().mul(self);
        let x3 = x2.sqr().mul(self);
        let x6 = x3.sqr_n(3).mul(&x3);
        let x9 = x6.sqr_n(3).mul(&x3);
        let x11 = x9.sqr_n(2).mul(&x2);
        let x22 = x11.sqr_n(11).mul(&x11);
        let x44 = x22.sqr_n(22).mul(&x22);
        let x88 = x44.sqr_n(44).mul(&x44);
        let x176 = x88.sqr_n(88).mul(&x88);
        let x220 = x176.sqr_n(44).mul(&x44);
        let x223 = x220.sqr_n(3).mul(&x3);

        // (p + 1) / 4 = 0x3FFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_FFFFFFFF_BFFFFF0C
        let t = x223.sqr_n(23).mul(&x22);
        let t = t.sqr_n(6).mul(&x2);
        let candidate = t.sqr_n(2);
        if candidate.sqr() == *self {
            Some(candidate)
        } else {
            None
        }
    }

    /// Montgomery batch inversion: inverts all non-zero elements in `values` with a single `inv()`.
    pub fn batch_inv_in_place(values: &mut [FieldElement], prefix_scratch: &mut [FieldElement]) {
        let count = values.len();
        if count == 0 {
            return;
        }
        let mut running = FieldElement::ONE;
        for i in 0..count {
            prefix_scratch[i] = running;
            if !values[i].is_zero() {
                running = running.mul(&values[i]);
            }
        }
        let mut inv_running = running.inv();
        for i in (0..count).rev() {
            if !values[i].is_zero() {
                let original = values[i];
                values[i] = inv_running.mul(&prefix_scratch[i]);
                inv_running = inv_running.mul(&original);
            }
        }
    }
}

#[inline]
fn reduce_512(t: &[u64; 8]) -> FieldElement {
    let k = SECP256K1_REDUCE_K as u128;
    let mut acc = [0u64; 5];
    let mut carry: u128 = 0;

    for i in 0..4 {
        let sum = (t[i] as u128) + (t[i + 4] as u128) * k + carry;
        acc[i] = sum as u64;
        carry = sum >> 64;
    }
    acc[4] = carry as u64;

    // Fold top overflow limb acc[4] (<= 2^33) back via acc[4] * K
    let top_mul = (acc[4] as u128) * k;
    let mut c2 = top_mul;
    let mut res = [0u64; 4];
    for i in 0..4 {
        let sum = (acc[i] as u128) + (c2 & 0xFFFF_FFFF_FFFF_FFFF);
        res[i] = sum as u64;
        c2 = (c2 >> 64) + (sum >> 64);
    }

    if c2 != 0 {
        let mut c3 = c2 * k;
        for item in &mut res {
            let sum = (*item as u128) + (c3 & 0xFFFF_FFFF_FFFF_FFFF);
            *item = sum as u64;
            c3 = (c3 >> 64) + (sum >> 64);
        }
    }

    if cmp_limbs(&res, &SECP256K1_P) != Ordering::Less {
        res = sub_limbs_wrapping(&res, &SECP256K1_P);
    }
    FieldElement { limbs: res }
}

#[inline]
fn cmp_limbs(a: &[u64; 4], b: &[u64; 4]) -> Ordering {
    for i in (0..4).rev() {
        if a[i] < b[i] {
            return Ordering::Less;
        }
        if a[i] > b[i] {
            return Ordering::Greater;
        }
    }
    Ordering::Equal
}

#[inline]
fn sub_limbs_wrapping(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (r0, b0) = a[0].overflowing_sub(b[0]);
    let (t1, b1a) = a[1].overflowing_sub(b[1]);
    let (r1, b1b) = t1.overflowing_sub(b0 as u64);
    let (t2, b2a) = a[2].overflowing_sub(b[2]);
    let (r2, b2b) = t2.overflowing_sub((b1a | b1b) as u64);
    let (t3, _) = a[3].overflowing_sub(b[3]);
    let (r3, _) = t3.overflowing_sub((b2a | b2b) as u64);
    [r0, r1, r2, r3]
}

#[inline]
fn add_limbs_wrapping(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (r0, c0) = a[0].overflowing_add(b[0]);
    let (t1, c1a) = a[1].overflowing_add(b[1]);
    let (r1, c1b) = t1.overflowing_add(c0 as u64);
    let (t2, c2a) = a[2].overflowing_add(b[2]);
    let (r2, c2b) = t2.overflowing_add((c1a | c1b) as u64);
    let (t3, _) = a[3].overflowing_add(b[3]);
    let (r3, _) = t3.overflowing_add((c2a | c2b) as u64);
    [r0, r1, r2, r3]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mul_inv_and_batch_inv() {
        let a = FieldElement::from_limbs([
            0x1234_5678_9ABC_DEF0,
            0xFEDC_BA98_7654_3210,
            0xDEAD_BEEF_CAFE_BABE,
            0x0123_4567_89AB_CDEF,
        ]);
        let a_inv = a.inv();
        assert_eq!(a.mul(&a_inv), FieldElement::ONE);

        let mut vals = [
            a,
            a.sqr(),
            a.add(&FieldElement::SEVEN),
            FieldElement::from_limbs([0xFFFF_FFFE_FFFF_FC2E, u64::MAX, u64::MAX, u64::MAX]),
        ];
        let originals = vals;
        let mut scratch = [FieldElement::ZERO; 4];
        FieldElement::batch_inv_in_place(&mut vals, &mut scratch);
        for (orig, inv) in originals.iter().zip(vals.iter()) {
            assert_eq!(orig.mul(inv), FieldElement::ONE);
        }
    }

    #[test]
    fn test_sqrt_on_generator_x() {
        let gx = FieldElement::from_limbs([
            0x59F2_815B_16F8_1798,
            0x029B_FCDB_2DCE_28D9,
            0x55A0_6295_CE87_0B07,
            0x79BE_667E_F9DC_BBAC,
        ]);
        let gy = FieldElement::from_limbs([
            0x9C47_D08F_FB10_D4B8,
            0xFD17_B448_A685_5419,
            0x5DA4_FBFC_0E11_08A8,
            0x483A_DA77_26A3_C465,
        ]);
        let rhs = gx.sqr().mul(&gx).add(&FieldElement::SEVEN);
        let root = rhs.sqrt().expect("G.x^3 + 7 must be quadratic residue");
        assert!(root == gy || root == gy.neg());
    }
}
