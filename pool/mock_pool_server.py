"""End-to-end integration test for `pool.pool_client` + RTX 4070 CUDA PTX `p71-range`.

Exercises BOTH HTTP pool adapters (`generic_rest` and `btcpuzzle_info`) via `httpx.MockTransport`
paired with REAL RTX 4070 GPU execution on Puzzle #24's exact keyspace `[0x800000..0xffffff]`,
verifying:
  1. RTX 4070 PTX recovers Puzzle #24's real address + 2 planted PoW addresses simultaneously.
  2. ONLY the 2 PoW private keys are transmitted over HTTP; the real target key `dc2a04` is NEVER
     included in any outbound HTTP request.
  3. The real target private key + compressed WIF + MARA Slipstream notice are saved locally.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any

import httpx

from analysis.secp256k1_verify import private_key_to_compressed_pubkey_and_address
from pool.pool_client import (
    DEFAULT_ENGINE_BINARY,
    DEFAULT_LEDGER_PATH,
    PoolConfig,
    compute_btcpuzzle_hashed_proof_key,
    run_worker_loop,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
LOGGER = logging.getLogger(__name__)

TEST_TARGET_KEY = 0xDC2A04
TEST_TARGET_ADDR = "1rSnXMr63jdCuegJFuidJqWxUPV7AtUf7"
TEST_POW_KEYS = (0x812345, 0xFEDCBA)
TEST_RANGE_START_HEX = "800000"
TEST_RANGE_END_HEX = "ffffff"
MOCK_BASE_URL = "https://mock-pool.invalid/api"


async def _verify_provider(provider: str, expected_proofs: dict[str, str], tmpdir: Path) -> None:
    submissions: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if provider == "generic_rest":
            if request.method == "GET" and request.url.path.endswith("/v1/work"):
                return httpx.Response(
                    200,
                    json={
                        "assignment_id": "mock-generic-p24",
                        "range_start_hex": TEST_RANGE_START_HEX,
                        "range_end_hex": TEST_RANGE_END_HEX,
                        "target_address": TEST_TARGET_ADDR,
                        "proof_addresses": list(expected_proofs.keys()),
                    },
                )
            if request.method == "POST" and request.url.path.endswith("/v1/submit"):
                body = json.loads(request.content.decode("utf-8"))
                submissions.append(body)
                ok = body.get("proof_keys") == expected_proofs
                return httpx.Response(200 if ok else 400, json={"accepted": ok})
        else:
            if request.headers.get("UserToken") != "test-token-128":
                return httpx.Response(401, json={"error": "missing token"})
            if request.method == "GET" and request.url.path.endswith("/puzzle/24/range"):
                return httpx.Response(
                    200,
                    json={
                        "hex": "8",
                        "puzzleCode": 24,
                        "workloadStart": "00000",
                        "workloadEnd": "7fffff",
                        "targetAddress": TEST_TARGET_ADDR,
                        "proofOfWorkAddresses": list(expected_proofs.keys()),
                    },
                )
            if request.method == "PUT" and request.url.path.endswith("/puzzle/24/range"):
                expected_hash = compute_btcpuzzle_hashed_proof_key(
                    tuple(expected_proofs.keys()),
                    expected_proofs,
                )
                got_hash = request.headers.get("HashedProofKey", "")
                got_hex = request.headers.get("HEX", "")
                ok = got_hash == expected_hash and got_hex == "8"
                submissions.append(
                    {
                        "hex": got_hex,
                        "hashed_proof_key": got_hash,
                        "proof_keys": expected_proofs if ok else {},
                        "gkeys_per_second": 0.0,
                    }
                )
                return httpx.Response(200 if ok else 400, json={"isSuccess": ok})
        return httpx.Response(404, json={"error": f"Unhandled {request.method} {request.url}"})

    found_out = tmpdir / f"found_{provider}.txt"
    cfg = PoolConfig(
        provider=provider,
        api_base_url=MOCK_BASE_URL,
        user_token="test-token-128",
        worker_name="rtx4070-e2e-test",
        puzzle_bits=24,
        timeout_seconds=30.0,
        user_agent="BTCPuzzlePTXTest/1.0",
        ledger_path=DEFAULT_LEDGER_PATH,
        engine_binary=DEFAULT_ENGINE_BINARY,
        found_key_path=found_out,
        local_chunk_bits=23,
    )
    transport = httpx.MockTransport(handler)
    rc = await run_worker_loop(cfg, max_ranges=1, transport=transport)
    if rc != 0:
        raise RuntimeError(f"Worker loop failed for provider={provider} (rc={rc})")
    if len(submissions) != 1:
        raise RuntimeError(f"Expected 1 HTTP submission for {provider}, got {len(submissions)}")

    raw_http = json.dumps(submissions[0]).lower()
    if f"{TEST_TARGET_KEY:x}" in raw_http:
        raise RuntimeError(f"SECURITY VIOLATION ({provider}): real target key leaked in HTTP payload!")
    if submissions[0].get("proof_keys") != expected_proofs:
        raise RuntimeError(f"PoW mismatch ({provider}): {submissions[0].get('proof_keys')}")

    saved = found_out.read_text(encoding="utf-8")
    if f"{TEST_TARGET_KEY:064x}" not in saved or "MARA Slipstream" not in saved:
        raise RuntimeError(f"Local key persistence check failed for {provider}")

    LOGGER.info(
        "PASSED provider=%-14s | proofs=2/2 verified | real_key_leaked_http=False | local_key_saved=True | %.3f Gkeys/s",
        provider,
        float(submissions[0]["gkeys_per_second"]),
    )


async def run_integration_test() -> int:
    expected_proofs = {
        private_key_to_compressed_pubkey_and_address(k)[1]: f"{k:x}" for k in TEST_POW_KEYS
    }
    try:
        with tempfile.TemporaryDirectory() as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            await _verify_provider("generic_rest", expected_proofs, tmpdir)
            await _verify_provider("btcpuzzle_info", expected_proofs, tmpdir)
        return 0
    except Exception as exc:
        LOGGER.error("E2E integration test FAILED: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(asyncio.run(run_integration_test()))
