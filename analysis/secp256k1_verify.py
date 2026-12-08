from __future__ import annotations

import hashlib
import re
import struct
from typing import Optional

SECP256K1_PRIME = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
SECP256K1_ORDER = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
SECP256K1_CURVE_B = 7
SECP256K1_GEN_X = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
SECP256K1_GEN_Y = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8

COMPRESSED_EVEN_PREFIX = 0x02
COMPRESSED_ODD_PREFIX = 0x03
COMPRESSED_PUBKEY_BYTES = 33
UNCOMPRESSED_PUBKEY_BYTES = 65
COMPRESSED_PUBKEY_HEX_LEN = COMPRESSED_PUBKEY_BYTES * 2
COMPRESSED_HEX_RE = re.compile(r"^[0-9a-fA-F]{66}$")
MAINNET_P2PKH_VERSION = b"\x00"
BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
BASE58_RADIX = 58
CHECKSUM_LENGTH = 4

# Pure-Python RIPEMD-160 constants (OpenSSL 3 disables ripemd160 by default in hashlib)
RIPEMD160_INIT = (0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0)
RIPEMD160_RL = (
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    7, 4, 13, 1, 10, 6, 15, 3, 12, 0, 9, 5, 2, 14, 11, 8,
    3, 10, 14, 4, 9, 15, 8, 1, 2, 7, 0, 6, 13, 11, 5, 12,
    1, 9, 11, 10, 0, 8, 12, 4, 13, 3, 7, 15, 14, 5, 6, 2,
    4, 0, 5, 9, 7, 12, 2, 10, 14, 1, 3, 8, 11, 6, 15, 13,
)
RIPEMD160_RR = (
    5, 14, 7, 0, 9, 2, 11, 4, 13, 6, 15, 8, 1, 10, 3, 12,
    6, 11, 3, 7, 0, 13, 5, 10, 14, 15, 8, 12, 4, 9, 1, 2,
    15, 5, 1, 3, 7, 14, 6, 9, 11, 8, 12, 2, 10, 0, 4, 13,
    8, 6, 4, 1, 3, 11, 15, 0, 5, 12, 2, 13, 9, 7, 10, 14,
    12, 15, 10, 4, 1, 5, 8, 7, 6, 2, 13, 14, 0, 3, 9, 11,
)
RIPEMD160_SL = (
    11, 14, 15, 12, 5, 8, 7, 9, 11, 13, 14, 15, 6, 7, 9, 8,
    7, 6, 8, 13, 11, 9, 7, 15, 7, 12, 15, 9, 11, 7, 13, 12,
    11, 13, 6, 7, 14, 9, 13, 15, 14, 8, 13, 6, 5, 12, 7, 5,
    11, 12, 14, 15, 14, 15, 9, 8, 9, 14, 5, 6, 8, 6, 5, 12,
    9, 15, 5, 11, 6, 8, 13, 12, 5, 12, 13, 14, 11, 8, 5, 6,
)
RIPEMD160_SR = (
    8, 9, 9, 11, 13, 15, 15, 5, 7, 7, 8, 11, 14, 14, 12, 6,
    9, 13, 15, 7, 12, 8, 9, 11, 7, 7, 12, 7, 6, 15, 13, 11,
    9, 7, 15, 11, 8, 6, 6, 14, 12, 13, 5, 14, 13, 13, 7, 5,
    15, 5, 8, 11, 14, 14, 6, 14, 6, 9, 12, 9, 12, 5, 15, 8,
    8, 5, 12, 9, 12, 5, 14, 6, 8, 13, 6, 5, 15, 13, 11, 11,
)
RIPEMD160_KL = (0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E)
RIPEMD160_KR = (0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000)
UINT32_MASK = 0xFFFFFFFF

Point = Optional[tuple[int, int]]


def _rol32(value: int, shift: int) -> int:
    return ((value << shift) | (value >> (32 - shift))) & UINT32_MASK


def _ripemd160_f(round_idx: int, x: int, y: int, z: int) -> int:
    if round_idx < 16:
        return x ^ y ^ z
    if round_idx < 32:
        return (x & y) | (~x & z)
    if round_idx < 48:
        return (x | ~y) ^ z
    if round_idx < 64:
        return (x & z) | (y & ~z)
    return x ^ (y | ~z)


def ripemd160_digest(data: bytes) -> bytes:
    message_bit_len = len(data) * 8
    padded = bytearray(data)
    padded.append(0x80)
    while (len(padded) % 64) != 56:
        padded.append(0x00)
    padded.extend(struct.pack("<Q", message_bit_len))

    h0, h1, h2, h3, h4 = RIPEMD160_INIT
    for block_start in range(0, len(padded), 64):
        words = struct.unpack("<16I", padded[block_start : block_start + 64])
        al, bl, cl, dl, el = h0, h1, h2, h3, h4
        ar, br, cr, dr, er = h0, h1, h2, h3, h4

        for j in range(80):
            stage = j // 16
            t = (
                al
                + _ripemd160_f(j, bl, cl, dl)
                + words[RIPEMD160_RL[j]]
                + RIPEMD160_KL[stage]
            ) & UINT32_MASK
            t = (_rol32(t, RIPEMD160_SL[j]) + el) & UINT32_MASK
            al, el, dl, cl, bl = el, dl, _rol32(cl, 10), bl, t

            t = (
                ar
                + _ripemd160_f(79 - j, br, cr, dr)
                + words[RIPEMD160_RR[j]]
                + RIPEMD160_KR[stage]
            ) & UINT32_MASK
            t = (_rol32(t, RIPEMD160_SR[j]) + er) & UINT32_MASK
            ar, er, dr, cr, br = er, dr, _rol32(cr, 10), br, t

        t = (h1 + cl + dr) & UINT32_MASK
        h1 = (h2 + dl + er) & UINT32_MASK
        h2 = (h3 + el + ar) & UINT32_MASK
        h3 = (h4 + al + br) & UINT32_MASK
        h4 = (h0 + bl + cr) & UINT32_MASK
        h0 = t

    return struct.pack("<5I", h0, h1, h2, h3, h4)


def point_add(point_a: Point, point_b: Point) -> Point:
    if point_a is None:
        return point_b
    if point_b is None:
        return point_a

    ax, ay = point_a
    bx, by = point_b
    if ax == bx:
        if (ay + by) % SECP256K1_PRIME == 0:
            return None
        slope = (3 * ax * ax * pow(2 * ay, -1, SECP256K1_PRIME)) % SECP256K1_PRIME
    else:
        slope = ((by - ay) * pow(bx - ax, -1, SECP256K1_PRIME)) % SECP256K1_PRIME

    rx = (slope * slope - ax - bx) % SECP256K1_PRIME
    ry = (slope * (ax - rx) - ay) % SECP256K1_PRIME
    return (rx, ry)


def scalar_multiply(scalar: int, base_point: Point = (SECP256K1_GEN_X, SECP256K1_GEN_Y)) -> Point:
    if scalar <= 0 or scalar >= SECP256K1_ORDER:
        raise ValueError(f"Scalar out of secp256k1 range: {scalar}")
    accumulator: Point = None
    addend = base_point
    remaining = scalar
    while remaining > 0:
        if remaining & 1:
            accumulator = point_add(accumulator, addend)
        addend = point_add(addend, addend)
        remaining >>= 1
    return accumulator


def serialize_compressed_pubkey(point: Point) -> bytes:
    if point is None:
        raise ValueError("Cannot serialize point at infinity")
    x_coord, y_coord = point
    if not (0 <= x_coord < SECP256K1_PRIME and 0 <= y_coord < SECP256K1_PRIME):
        raise ValueError("Point coordinates out of secp256k1 prime field range")
    prefix = COMPRESSED_EVEN_PREFIX if (y_coord & 1) == 0 else COMPRESSED_ODD_PREFIX
    return bytes([prefix]) + x_coord.to_bytes(32, "big")


def verify_compressed_pubkey_on_curve(pubkey_hex: str) -> bool:
    if not isinstance(pubkey_hex, str) or len(pubkey_hex) != COMPRESSED_PUBKEY_HEX_LEN:
        return False
    if not COMPRESSED_HEX_RE.match(pubkey_hex):
        return False
    raw = bytes.fromhex(pubkey_hex)
    if len(raw) != COMPRESSED_PUBKEY_BYTES or raw[0] not in (COMPRESSED_EVEN_PREFIX, COMPRESSED_ODD_PREFIX):
        return False
    x_coord = int.from_bytes(raw[1:], "big")
    if x_coord >= SECP256K1_PRIME:
        return False
    rhs = (pow(x_coord, 3, SECP256K1_PRIME) + SECP256K1_CURVE_B) % SECP256K1_PRIME
    # p ≡ 3 (mod 4) allows direct Euler square root check via y = rhs^((p+1)/4) mod p
    y_candidate = pow(rhs, (SECP256K1_PRIME + 1) // 4, SECP256K1_PRIME)
    return pow(y_candidate, 2, SECP256K1_PRIME) == rhs


def base58check_encode(payload: bytes) -> str:
    checksum = hashlib.sha256(hashlib.sha256(payload).digest()).digest()[:CHECKSUM_LENGTH]
    full_bytes = payload + checksum
    leading_zeros = 0
    for byte_val in full_bytes:
        if byte_val != 0:
            break
        leading_zeros += 1

    numeric = int.from_bytes(full_bytes, "big")
    chars: list[str] = []
    while numeric > 0:
        numeric, remainder = divmod(numeric, BASE58_RADIX)
        chars.append(BASE58_ALPHABET[remainder])
    return ("1" * leading_zeros) + "".join(reversed(chars))


def pubkey_bytes_to_p2pkh_address(pubkey_bytes: bytes) -> str:
    if len(pubkey_bytes) not in (COMPRESSED_PUBKEY_BYTES, UNCOMPRESSED_PUBKEY_BYTES):
        raise ValueError(
            f"Invalid public key length {len(pubkey_bytes)} (expected {COMPRESSED_PUBKEY_BYTES} or {UNCOMPRESSED_PUBKEY_BYTES})"
        )
    sha256_hash = hashlib.sha256(pubkey_bytes).digest()
    hash160 = ripemd160_digest(sha256_hash)
    return base58check_encode(MAINNET_P2PKH_VERSION + hash160)


def private_key_to_compressed_pubkey_and_address(private_key_int: int) -> tuple[str, str]:
    point = scalar_multiply(private_key_int)
    pubkey_bytes = serialize_compressed_pubkey(point)
    address = pubkey_bytes_to_p2pkh_address(pubkey_bytes)
    return pubkey_bytes.hex(), address
