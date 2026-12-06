use crate::field::FieldElement;

pub const GEN_X: FieldElement = FieldElement::from_limbs([
    0x59F2_815B_16F8_1798,
    0x029B_FCDB_2DCE_28D9,
    0x55A0_6295_CE87_0B07,
    0x79BE_667E_F9DC_BBAC,
]);

pub const GEN_Y: FieldElement = FieldElement::from_limbs([
    0x9C47_D08F_FB10_D4B8,
    0xFD17_B448_A685_5419,
    0x5DA4_FBFC_0E11_08A8,
    0x483A_DA77_26A3_C465,
]);

const COMPRESSED_EVEN_PREFIX: u8 = 0x02;
const COMPRESSED_ODD_PREFIX: u8 = 0x03;
const COMPRESSED_PUBKEY_HEX_LEN: usize = 66;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffinePoint {
    pub x: FieldElement,
    pub y: FieldElement,
    pub infinity: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct JacobianPoint {
    pub x: FieldElement,
    pub y: FieldElement,
    pub z: FieldElement,
}

impl AffinePoint {
    pub const INFINITY: Self = Self {
        x: FieldElement::ZERO,
        y: FieldElement::ZERO,
        infinity: true,
    };

    pub const GENERATOR: Self = Self {
        x: GEN_X,
        y: GEN_Y,
        infinity: false,
    };

    pub fn neg(&self) -> Self {
        if self.infinity {
            return *self;
        }
        Self {
            x: self.x,
            y: self.y.neg(),
            infinity: false,
        }
    }

    pub fn to_jacobian(&self) -> JacobianPoint {
        if self.infinity {
            return JacobianPoint::INFINITY;
        }
        JacobianPoint {
            x: self.x,
            y: self.y,
            z: FieldElement::ONE,
        }
    }

    #[cfg(test)]
    pub fn to_compressed_hex(&self) -> String {
        if self.infinity {
            return "infinity".to_string();
        }
        let prefix = if self.y.is_odd() {
            COMPRESSED_ODD_PREFIX
        } else {
            COMPRESSED_EVEN_PREFIX
        };
        let x_bytes = self.x.to_be_bytes();
        let mut hex = String::with_capacity(COMPRESSED_PUBKEY_HEX_LEN);
        hex.push_str(&format!("{prefix:02x}"));
        for b in x_bytes {
            hex.push_str(&format!("{b:02x}"));
        }
        hex
    }

    pub fn from_compressed_hex(hex_str: &str) -> Result<Self, String> {
        let trimmed = hex_str.trim();
        if trimmed.len() != COMPRESSED_PUBKEY_HEX_LEN {
            return Err(format!(
                "Expected 66-char compressed pubkey hex, got len {}",
                trimmed.len()
            ));
        }
        let prefix = u8::from_str_radix(&trimmed[0..2], 16)
            .map_err(|e| format!("Invalid pubkey prefix hex: {e}"))?;
        if prefix != COMPRESSED_EVEN_PREFIX && prefix != COMPRESSED_ODD_PREFIX {
            return Err(format!("Invalid compressed pubkey prefix: 0x{prefix:02x}"));
        }

        let mut x_bytes = [0u8; 32];
        for i in 0..32 {
            let offset = 2 + i * 2;
            x_bytes[i] = u8::from_str_radix(&trimmed[offset..offset + 2], 16)
                .map_err(|e| format!("Invalid pubkey hex at byte {i}: {e}"))?;
        }
        let x = FieldElement::from_be_bytes(&x_bytes)?;
        let rhs = x.sqr().mul(&x).add(&FieldElement::SEVEN);
        let y_root = rhs
            .sqrt()
            .ok_or_else(|| "X coordinate is not on secp256k1".to_string())?;
        let want_odd = prefix == COMPRESSED_ODD_PREFIX;
        let y = if y_root.is_odd() == want_odd {
            y_root
        } else {
            y_root.neg()
        };
        Ok(Self {
            x,
            y,
            infinity: false,
        })
    }

    /// Affine point addition given pre-inverted dx = (other.x - self.x)^(-1).
    #[inline]
    pub fn add_with_inv_dx(&self, other: &Self, inv_dx: &FieldElement) -> Self {
        let dy = other.y.sub(&self.y);
        let lambda = dy.mul(inv_dx);
        let rx = lambda.sqr().sub(&self.x).sub(&other.x);
        let ry = lambda.mul(&self.x.sub(&rx)).sub(&self.y);
        Self {
            x: rx,
            y: ry,
            infinity: false,
        }
    }

    pub fn add(&self, other: &Self) -> Self {
        if self.infinity {
            return *other;
        }
        if other.infinity {
            return *self;
        }
        if self.x == other.x {
            if self.y == other.y {
                return self.to_jacobian().double().to_affine();
            }
            return Self::INFINITY;
        }
        let inv_dx = other.x.sub(&self.x).inv();
        self.add_with_inv_dx(other, &inv_dx)
    }
}

impl JacobianPoint {
    pub const INFINITY: Self = Self {
        x: FieldElement::ZERO,
        y: FieldElement::ONE,
        z: FieldElement::ZERO,
    };

    pub fn is_infinity(&self) -> bool {
        self.z.is_zero()
    }

    /// secp256k1 doubling (a = 0): dbl-2009-l formula (2M + 5S).
    pub fn double(&self) -> Self {
        if self.is_infinity() || self.y.is_zero() {
            return Self::INFINITY;
        }
        let a = self.x.sqr();
        let b = self.y.sqr();
        let c = b.sqr();

        let x_plus_b = self.x.add(&b);
        let d_half = x_plus_b.sqr().sub(&a).sub(&c);
        let d = d_half.add(&d_half);
        let e = a.add(&a).add(&a);
        let f = e.sqr();

        let x3 = f.sub(&d).sub(&d);
        let eight_c = c.add(&c);
        let eight_c = eight_c.add(&eight_c);
        let eight_c = eight_c.add(&eight_c);
        let y3 = e.mul(&d.sub(&x3)).sub(&eight_c);
        let yz = self.y.mul(&self.z);
        let z3 = yz.add(&yz);

        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Mixed addition: Jacobian + Affine (madd-2007-bl).
    pub fn add_affine(&self, other: &AffinePoint) -> Self {
        if other.infinity {
            return *self;
        }
        if self.is_infinity() {
            return other.to_jacobian();
        }
        let z1z1 = self.z.sqr();
        let u2 = other.x.mul(&z1z1);
        let s2 = other.y.mul(&self.z).mul(&z1z1);

        if self.x == u2 {
            if self.y == s2 {
                return self.double();
            }
            return Self::INFINITY;
        }

        let h = u2.sub(&self.x);
        let hh = h.sqr();
        let i = hh.add(&hh);
        let i = i.add(&i);
        let j = h.mul(&i);
        let r = s2.sub(&self.y);
        let r = r.add(&r);
        let v = self.x.mul(&i);

        let x3 = r.sqr().sub(&j).sub(&v).sub(&v);
        let y1j = self.y.mul(&j);
        let y3 = r.mul(&v.sub(&x3)).sub(&y1j).sub(&y1j);
        let z3 = self.z.add(&h).sqr().sub(&z1z1).sub(&hh);

        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    pub fn to_affine(&self) -> AffinePoint {
        if self.is_infinity() {
            return AffinePoint::INFINITY;
        }
        let z_inv = self.z.inv();
        let z_inv2 = z_inv.sqr();
        let z_inv3 = z_inv2.mul(&z_inv);
        AffinePoint {
            x: self.x.mul(&z_inv2),
            y: self.y.mul(&z_inv3),
            infinity: false,
        }
    }
}

pub fn scalar_mul_u128(base: &AffinePoint, scalar: u128) -> AffinePoint {
    if scalar == 0 || base.infinity {
        return AffinePoint::INFINITY;
    }
    let mut acc = JacobianPoint::INFINITY;
    let highest_bit = 127 - scalar.leading_zeros();
    for bit in (0..=highest_bit).rev() {
        acc = acc.double();
        if ((scalar >> bit) & 1) == 1 {
            acc = acc.add_affine(base);
        }
    }
    acc.to_affine()
}

pub fn scalar_mul_gen(scalar: u128) -> AffinePoint {
    scalar_mul_u128(&AffinePoint::GENERATOR, scalar)
}

pub fn scalar_mul_i128(base: &AffinePoint, scalar: i128) -> AffinePoint {
    if scalar == 0 {
        return AffinePoint::INFINITY;
    }
    if scalar > 0 {
        return scalar_mul_u128(base, scalar as u128);
    }
    scalar_mul_u128(&base.neg(), scalar.unsigned_abs())
}

pub fn scalar_mul_gen_u128(scalar: u128) -> AffinePoint {
    scalar_mul_u128(&AffinePoint::GENERATOR, scalar)
}

/// Lazily precomputed 8-bit fixed-base generator table: 32 byte windows x 256 multiples.
/// Reduces 256-bit `k * G` from 256 doublings + 128 adds to at most 32 mixed additions.
fn generator_window_table() -> &'static Vec<[AffinePoint; 256]> {
    static TABLE: std::sync::OnceLock<Vec<[AffinePoint; 256]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut windows = vec![[AffinePoint::INFINITY; 256]; 32];
        let mut base = AffinePoint::GENERATOR.to_jacobian();
        for w in 0..32 {
            let base_aff = base.to_affine();
            let mut jac_pts = Vec::with_capacity(255);
            let mut cur = base;
            for _ in 1..256 {
                jac_pts.push(cur);
                cur = cur.add_affine(&base_aff);
            }
            // Advance base to 256 * base = 2^(8*(w+1)) * G.
            base = cur;

            let mut zs: Vec<FieldElement> = jac_pts.iter().map(|p| p.z).collect();
            let mut scratch = vec![FieldElement::ZERO; zs.len()];
            FieldElement::batch_inv_in_place(&mut zs, &mut scratch);
            for (idx, (jp, z_inv)) in jac_pts.iter().zip(zs.iter()).enumerate() {
                let z2 = z_inv.sqr();
                let z3 = z2.mul(z_inv);
                windows[w][idx + 1] = AffinePoint {
                    x: jp.x.mul(&z2),
                    y: jp.y.mul(&z3),
                    infinity: false,
                };
            }
        }
        windows
    })
}

/// Computes `scalar * G` in Jacobian coordinates using the precomputed 8-bit fixed-base table.
pub fn scalar_mul_gen_u256_jacobian(scalar_limbs: [u64; 4]) -> JacobianPoint {
    let table = generator_window_table();
    let mut acc = JacobianPoint::INFINITY;
    for limb_idx in 0..4 {
        let limb = scalar_limbs[limb_idx];
        if limb == 0 {
            continue;
        }
        for byte_idx in 0..8 {
            let byte = ((limb >> (byte_idx * 8)) & 0xFF) as usize;
            if byte != 0 {
                acc = acc.add_affine(&table[limb_idx * 8 + byte_idx][byte]);
            }
        }
    }
    acc
}

/// Computes `scalar * G` as an affine point for any 256-bit scalar (little-endian limbs).
pub fn scalar_mul_gen_u256(scalar_limbs: [u64; 4]) -> AffinePoint {
    scalar_mul_gen_u256_jacobian(scalar_limbs).to_affine()
}

/// Batch-computes `base + scalars[i] * G` with Montgomery batch inversion on Jacobian Z.
pub fn batch_add_base_mul_gen(base: &AffinePoint, scalars: &[[u64; 4]]) -> Vec<AffinePoint> {
    if scalars.is_empty() {
        return Vec::new();
    }
    let jac: Vec<JacobianPoint> = scalars
        .iter()
        .map(|s| scalar_mul_gen_u256_jacobian(*s).add_affine(base))
        .collect();
    let mut zs: Vec<FieldElement> = jac
        .iter()
        .map(|p| if p.is_infinity() { FieldElement::ONE } else { p.z })
        .collect();
    let mut scratch = vec![FieldElement::ZERO; zs.len()];
    FieldElement::batch_inv_in_place(&mut zs, &mut scratch);
    jac.iter()
        .zip(zs.iter())
        .map(|(p, z_inv)| {
            if p.is_infinity() {
                AffinePoint::INFINITY
            } else {
                let z2 = z_inv.sqr();
                let z3 = z2.mul(z_inv);
                AffinePoint {
                    x: p.x.mul(&z2),
                    y: p.y.mul(&z3),
                    infinity: false,
                }
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_puzzle_keys_match_verified_pubkeys() {
        // Puzzle #1: k = 0x1
        let p1 = scalar_mul_gen_u128(0x1);
        assert_eq!(
            p1.to_compressed_hex(),
            "0279be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
        );

        // Puzzle #70: k = 0x349b84b6431a6c4ef1
        let p70 = scalar_mul_gen_u128(0x349b84b6431a6c4ef1u128);
        assert_eq!(
            p70.to_compressed_hex(),
            "0290e6900a58d33393bc1097b5aed31f2e4e7cbd3e5466af958665bc0121248483"
        );

        let parsed = AffinePoint::from_compressed_hex(
            "0290e6900a58d33393bc1097b5aed31f2e4e7cbd3e5466af958665bc0121248483",
        )
        .expect("Valid puzzle #70 pubkey");
        assert_eq!(parsed, p70);
    }
}
