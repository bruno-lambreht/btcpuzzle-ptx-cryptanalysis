from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import httpx

from analysis.config import (
    EXPECTED_PUZZLE_COUNT,
    PUZZLES_API_PATH,
    VERIFIED_DATASET_PATH,
    AppConfig,
    load_config,
)
from analysis.secp256k1_verify import (
    private_key_to_compressed_pubkey_and_address,
    pubkey_bytes_to_p2pkh_address,
    verify_compressed_pubkey_on_curve,
)

MAX_HTTP_RETRIES = 3
RETRY_BASE_DELAY_SECONDS = 1.5
HEX_DIGITS_RE = re.compile(r"^[0-9a-fA-F]+$")

LOGGER = logging.getLogger(__name__)


async def fetch_raw_puzzles(config: AppConfig) -> list[dict[str, Any]]:
    endpoint = f"{config.puzzle_source_url}{PUZZLES_API_PATH}"
    headers = {"User-Agent": config.http_user_agent}
    payload: Any = None
    last_exc: Exception | None = None
    async with httpx.AsyncClient(
        timeout=config.http_timeout_seconds,
        headers=headers,
        follow_redirects=False,
    ) as client:
        for attempt in range(1, MAX_HTTP_RETRIES + 1):
            try:
                response = await client.get(endpoint)
                if response.status_code in (408, 429) or response.status_code >= 500:
                    if attempt < MAX_HTTP_RETRIES:
                        LOGGER.warning(
                            "Transient HTTP %d fetching %s (attempt %d/%d)",
                            response.status_code,
                            endpoint,
                            attempt,
                            MAX_HTTP_RETRIES,
                        )
                        await asyncio.sleep(RETRY_BASE_DELAY_SECONDS * attempt)
                        continue
                response.raise_for_status()
                payload = response.json()
                break
            except httpx.HTTPError as exc:
                last_exc = exc
                LOGGER.warning(
                    "Network failure fetching %s (attempt %d/%d): %s",
                    endpoint,
                    attempt,
                    MAX_HTTP_RETRIES,
                    exc,
                )
                if attempt < MAX_HTTP_RETRIES:
                    await asyncio.sleep(RETRY_BASE_DELAY_SECONDS * attempt)
            except json.JSONDecodeError as exc:
                LOGGER.error("Invalid JSON received from %s: %s", endpoint, exc)
                raise
        else:
            if last_exc is not None:
                LOGGER.error("Exhausted retries fetching %s: %s", endpoint, last_exc)
                raise last_exc

    puzzles = payload.get("puzzles") if isinstance(payload, dict) else None
    if not isinstance(puzzles, list) or len(puzzles) != EXPECTED_PUZZLE_COUNT:
        actual = len(puzzles) if isinstance(puzzles, list) else type(puzzles).__name__
        raise ValueError(f"Expected {EXPECTED_PUZZLE_COUNT} puzzles, received {actual}")
    return puzzles


def _clean_optional_hex(raw: Any, field_name: str, bits: int) -> str | None:
    if raw is None:
        return None
    cleaned = str(raw).strip().lower().removeprefix("0x")
    if not cleaned:
        return None
    if not HEX_DIGITS_RE.match(cleaned):
        raise ValueError(f"Puzzle #{bits} has non-hex {field_name}: {raw!r}")
    return cleaned


def validate_and_normalize_puzzle(raw_entry: dict[str, Any]) -> dict[str, Any]:
    bits = int(raw_entry["bits"])
    if bits < 1 or bits > EXPECTED_PUZZLE_COUNT:
        raise ValueError(f"Puzzle bits out of range 1..{EXPECTED_PUZZLE_COUNT}: {bits}")
    address = str(raw_entry["address"]).strip()
    if not address:
        raise ValueError(f"Puzzle #{bits} has empty address")
    range_start = 1 << (bits - 1)
    range_end = (1 << bits) - 1

    private_key_hex = _clean_optional_hex(raw_entry.get("privateKey"), "privateKey", bits)
    public_key_hex = _clean_optional_hex(raw_entry.get("publicKey"), "publicKey", bits)

    verified_private_key = False
    verified_public_key = False
    normalized_position: float | None = None

    if private_key_hex is not None:
        key_int = int(private_key_hex, 16)
        if not (range_start <= key_int <= range_end):
            raise ValueError(f"Puzzle #{bits} key {private_key_hex} outside [{hex(range_start)}, {hex(range_end)}]")

        derived_pubkey, derived_address = private_key_to_compressed_pubkey_and_address(key_int)
        if derived_address != address:
            raise ValueError(
                f"Puzzle #{bits} address mismatch: derived={derived_address}, expected={address}"
            )
        if public_key_hex is not None and derived_pubkey.lower() != public_key_hex:
            raise ValueError(
                f"Puzzle #{bits} pubkey mismatch: derived={derived_pubkey}, api={public_key_hex}"
            )
        public_key_hex = derived_pubkey.lower()
        private_key_hex = format(key_int, "x")
        verified_private_key = True
        verified_public_key = True
        normalized_position = (key_int - range_start) / float(1 << (bits - 1)) if bits > 1 else 0.0

    elif public_key_hex is not None:
        if not verify_compressed_pubkey_on_curve(public_key_hex):
            raise ValueError(f"Puzzle #{bits} public key is not a valid secp256k1 point: {public_key_hex}")
        derived_address = pubkey_bytes_to_p2pkh_address(bytes.fromhex(public_key_hex))
        if derived_address != address:
            raise ValueError(
                f"Puzzle #{bits} pubkey->address mismatch: derived={derived_address}, expected={address}"
            )
        verified_public_key = True

    return {
        "bits": bits,
        "address": address,
        "range_start_hex": format(range_start, "x"),
        "range_end_hex": format(range_end, "x"),
        "solved": bool(raw_entry.get("solved")),
        "solved_date": raw_entry.get("solvedDate"),
        "private_key_hex": private_key_hex,
        "public_key_hex": public_key_hex,
        "verified_private_key": verified_private_key,
        "verified_public_key": verified_public_key,
        "normalized_position": normalized_position,
    }


def save_verified_dataset(records: list[dict[str, Any]], output_path: Path) -> None:
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = output_path.with_name(f"{output_path.name}.{os.getpid()}.tmp")
        with tmp_path.open("w", encoding="utf-8") as fh:
            fh.write(json.dumps(records, indent=2))
            fh.flush()
            os.fsync(fh.fileno())
        tmp_path.replace(output_path)
    except OSError as exc:
        LOGGER.error("Failed writing verified dataset to %s: %s", output_path, exc)
        raise


async def run_fetch_and_verify() -> list[dict[str, Any]]:
    config = load_config()
    raw_puzzles = await fetch_raw_puzzles(config)
    verified_records = [validate_and_normalize_puzzle(entry) for entry in raw_puzzles]
    verified_records.sort(key=lambda item: item["bits"])
    observed_bits = [item["bits"] for item in verified_records]
    expected_bits = list(range(1, EXPECTED_PUZZLE_COUNT + 1))
    if observed_bits != expected_bits:
        raise ValueError(
            f"Puzzle bit indices are not contiguous 1..{EXPECTED_PUZZLE_COUNT} (duplicate or missing bits)"
        )
    save_verified_dataset(verified_records, VERIFIED_DATASET_PATH)

    verified_priv_count = sum(1 for item in verified_records if item["verified_private_key"])
    verified_pub_count = sum(1 for item in verified_records if item["verified_public_key"])
    LOGGER.info(
        "Cryptographic verification 100%% PASSED: %d puzzles, %d verified private keys, %d verified public keys -> %s",
        len(verified_records),
        verified_priv_count,
        verified_pub_count,
        VERIFIED_DATASET_PATH,
    )
    return verified_records


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    try:
        asyncio.run(run_fetch_and_verify())
        return 0
    except Exception as exc:
        LOGGER.error("Dataset fetch/verification aborted: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
