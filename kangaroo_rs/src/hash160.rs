//! Pure-Rust exact Bitcoin P2PKH primitives: SHA-256, RIPEMD-160, HASH160,
//! Base58Check address decoding/encoding, and compressed WIF export.

use crate::point::AffinePoint;

const BASE58_ALPHABET: &[u8; 58] = b"123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const MAINNET_P2PKH_VERSION: u8 = 0x00;
const MAINNET_WIF_VERSION: u8 = 0x80;
const WIF_COMPRESSED_FLAG: u8 = 0x01;

const SHA256_IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
    0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

const RMD160_IV: [u32; 5] = [
    0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0,
];

const RMD160_RL: [usize; 80] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8,
    3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12,
    1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2,
    4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13,
];

const RMD160_RR: [usize; 80] = [
    5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12,
    6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2,
    15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13,
    8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14,
    12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11,
];

const RMD160_SL: [u32; 80] = [
    11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8,
    7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12,
    11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5,
    11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12,
    9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6,
];

const RMD160_SR: [u32; 80] = [
    8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6,
    9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11,
    9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5,
    15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8,
    8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11,
];

const RMD160_KL: [u32; 5] = [0x00000000, 0x5a827999, 0x6ed9eba1, 0x8f1bbcdc, 0xa953fd4e];
const RMD160_KR: [u32; 5] = [0x50a28be6, 0x5c4dd124, 0x6d703ef3, 0x7a6d76e9, 0x00000000];

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut state = SHA256_IV;
    let bit_len = (data.len() as u64) * 8;
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for block in padded.chunks_exact(64) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        state[0] = state[0].wrapping_add(a);
        state[1] = state[1].wrapping_add(b);
        state[2] = state[2].wrapping_add(c);
        state[3] = state[3].wrapping_add(d);
        state[4] = state[4].wrapping_add(e);
        state[5] = state[5].wrapping_add(f);
        state[6] = state[6].wrapping_add(g);
        state[7] = state[7].wrapping_add(h);
    }

    let mut out = [0u8; 32];
    for (i, word) in state.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[inline]
fn rmd_f(round: usize, x: u32, y: u32, z: u32) -> u32 {
    match round {
        0 => x ^ y ^ z,
        1 => (x & y) | ((!x) & z),
        2 => (x | (!y)) ^ z,
        3 => (x & z) | (y & (!z)),
        _ => x ^ (y | (!z)),
    }
}

pub fn ripemd160(data: &[u8]) -> [u8; 20] {
    let mut state = RMD160_IV;
    let bit_len = (data.len() as u64) * 8;
    let mut padded = Vec::with_capacity(((data.len() + 9 + 63) / 64) * 64);
    padded.extend_from_slice(data);
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0x00);
    }
    padded.extend_from_slice(&bit_len.to_le_bytes());

    for block in padded.chunks_exact(64) {
        let mut x = [0u32; 16];
        for i in 0..16 {
            x[i] = u32::from_le_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }

        let [mut al, mut bl, mut cl, mut dl, mut el] = state;
        let [mut ar, mut br, mut cr, mut dr, mut er] = state;

        for j in 0..80 {
            let grp = j / 16;
            let tl = al
                .wrapping_add(rmd_f(grp, bl, cl, dl))
                .wrapping_add(x[RMD160_RL[j]])
                .wrapping_add(RMD160_KL[grp])
                .rotate_left(RMD160_SL[j])
                .wrapping_add(el);
            al = el;
            el = dl;
            dl = cl.rotate_left(10);
            cl = bl;
            bl = tl;

            let tr = ar
                .wrapping_add(rmd_f(4 - grp, br, cr, dr))
                .wrapping_add(x[RMD160_RR[j]])
                .wrapping_add(RMD160_KR[grp])
                .rotate_left(RMD160_SR[j])
                .wrapping_add(er);
            ar = er;
            er = dr;
            dr = cr.rotate_left(10);
            cr = br;
            br = tr;
        }

        let t = state[1].wrapping_add(cl).wrapping_add(dr);
        state[1] = state[2].wrapping_add(dl).wrapping_add(er);
        state[2] = state[3].wrapping_add(el).wrapping_add(ar);
        state[3] = state[4].wrapping_add(al).wrapping_add(br);
        state[4] = state[0].wrapping_add(bl).wrapping_add(cr);
        state[0] = t;
    }

    let mut out = [0u8; 20];
    for (i, word) in state.iter().enumerate() {
        out[4 * i..4 * i + 4].copy_from_slice(&word.to_le_bytes());
    }
    out
}

pub fn compressed_pubkey_bytes(point: &AffinePoint) -> [u8; 33] {
    let mut out = [0u8; 33];
    out[0] = if point.y.is_odd() { 0x03 } else { 0x02 };
    let x_be = point.x.to_be_bytes();
    out[1..33].copy_from_slice(&x_be);
    out
}

pub fn hash160_compressed_pubkey(point: &AffinePoint) -> [u8; 20] {
    let pubkey = compressed_pubkey_bytes(point);
    ripemd160(&sha256(&pubkey))
}

pub fn hash160_bytes_to_le_words(hash160: &[u8; 20]) -> [u32; 5] {
    [
        u32::from_le_bytes([hash160[0], hash160[1], hash160[2], hash160[3]]),
        u32::from_le_bytes([hash160[4], hash160[5], hash160[6], hash160[7]]),
        u32::from_le_bytes([hash160[8], hash160[9], hash160[10], hash160[11]]),
        u32::from_le_bytes([hash160[12], hash160[13], hash160[14], hash160[15]]),
        u32::from_le_bytes([hash160[16], hash160[17], hash160[18], hash160[19]]),
    ]
}

fn base58_encode_check(payload: &[u8]) -> String {
    let checksum = sha256(&sha256(payload));
    let mut raw = Vec::with_capacity(payload.len() + 4);
    raw.extend_from_slice(payload);
    raw.extend_from_slice(&checksum[..4]);

    let leading_zeros = raw.iter().take_while(|&&b| b == 0).count();
    let mut digits = vec![0u8];
    for &byte in &raw {
        let mut carry = byte as u32;
        for d in &mut digits {
            carry += (*d as u32) << 8;
            *d = (carry % 58) as u8;
            carry /= 58;
        }
        while carry > 0 {
            digits.push((carry % 58) as u8);
            carry /= 58;
        }
    }

    let mut out = String::with_capacity(leading_zeros + digits.len());
    for _ in 0..leading_zeros {
        out.push('1');
    }
    for &d in digits.iter().rev() {
        out.push(BASE58_ALPHABET[d as usize] as char);
    }
    out
}

fn base58_decode_check(addr: &str) -> Result<Vec<u8>, String> {
    if addr.is_empty() {
        return Err("Empty Base58Check string".to_string());
    }
    let leading_ones = addr.bytes().take_while(|&b| b == b'1').count();
    let mut bytes = vec![0u8];

    for ch in addr.bytes() {
        let val = BASE58_ALPHABET
            .iter()
            .position(|&b| b == ch)
            .ok_or_else(|| format!("Invalid Base58 character: {:?}", ch as char))? as u32;
        let mut carry = val;
        for b in &mut bytes {
            carry += (*b as u32) * 58;
            *b = (carry & 0xFF) as u8;
            carry >>= 8;
        }
        while carry > 0 {
            bytes.push((carry & 0xFF) as u8);
            carry >>= 8;
        }
    }

    while bytes.last() == Some(&0) {
        bytes.pop();
    }
    let mut decoded = vec![0u8; leading_ones];
    decoded.extend(bytes.into_iter().rev());

    if decoded.len() < 5 {
        return Err(format!("Decoded Base58Check payload too short ({} B)", decoded.len()));
    }
    let split = decoded.len() - 4;
    let (payload, checksum) = decoded.split_at(split);
    let expected = sha256(&sha256(payload));
    if checksum != &expected[..4] {
        return Err(format!("Base58Check checksum mismatch for '{addr}'"));
    }
    Ok(payload.to_vec())
}

pub fn decode_p2pkh_address(address: &str) -> Result<[u8; 20], String> {
    let payload = base58_decode_check(address)?;
    if payload.len() != 21 || payload[0] != MAINNET_P2PKH_VERSION {
        return Err(format!(
            "Address '{address}' is not a mainnet P2PKH address (len={}, version=0x{:02x})",
            payload.len(),
            payload.first().copied().unwrap_or(0xFF)
        ));
    }
    let mut hash160 = [0u8; 20];
    hash160.copy_from_slice(&payload[1..21]);
    Ok(hash160)
}

#[cfg(test)]
pub fn encode_p2pkh_address(hash160: &[u8; 20]) -> String {
    let mut payload = [0u8; 21];
    payload[0] = MAINNET_P2PKH_VERSION;
    payload[1..21].copy_from_slice(hash160);
    base58_encode_check(&payload)
}

pub fn private_key_to_compressed_wif(key: u128) -> String {
    let mut payload = [0u8; 34];
    payload[0] = MAINNET_WIF_VERSION;
    payload[17..33].copy_from_slice(&key.to_be_bytes());
    payload[33] = WIF_COMPRESSED_FLAG;
    base58_encode_check(&payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::point::scalar_mul_gen;

    #[test]
    fn test_real_bitcoin_puzzle_addresses_and_wif() {
        let cases: &[(u128, &str)] = &[
            (0x1, "1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH"),
            (0xdc2a04, "1rSnXMr63jdCuegJFuidJqWxUPV7AtUf7"),
            (0xb862a62e, "1FRoHA9xewq7DjrZ1psWJVeTer8gHRqEvR"),
            (0xe9ae4933d6, "1EeAxcprB2PpCnr34VfZdFrkUWuxyiNEFv"),
        ];
        for &(key, expected_addr) in cases {
            let pt = scalar_mul_gen(key);
            let h160 = hash160_compressed_pubkey(&pt);
            assert_eq!(encode_p2pkh_address(&h160), expected_addr);
            assert_eq!(decode_p2pkh_address(expected_addr).unwrap(), h160);
        }
        // Puzzle #71 mainnet address must decode cleanly to its 20-byte HASH160
        let h71 = decode_p2pkh_address("1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU").unwrap();
        assert_eq!(encode_p2pkh_address(&h71), "1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU");
        assert!(private_key_to_compressed_wif(1).starts_with("KwDi"));
        // All-'1' Base58Check input must not inject an extra trailing zero byte
        assert!(decode_p2pkh_address("1111111111111111111111111").is_err());
    }
}
