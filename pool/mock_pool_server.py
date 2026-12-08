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

from analysis.secp256k1_verify import (
    base58check_encode,
    private_key_to_compressed_pubkey_and_address,
)
from pool.pool_client import (
    DEFAULT_ENGINE_BINARY,
    PoolConfig,
    compute_btcpuzzle_hashed_proof_key,
    run_worker_loop,
)

LOGGER = logging.getLogger(__name__)

TEST_TARGET_KEY = 0xDC2A04
TEST_TARGET_ADDR = "1rSnXMr63jdCuegJFuidJqWxUPV7AtUf7"
TEST_POW_KEYS = (0x812345, 0xFEDCBA)
TEST_RANGE_START_HEX = "800000"
TEST_RANGE_END_HEX = "ffffff"
MOCK_BASE_URL = "https://mock-pool.invalid/api"
MAINNET_WIF_PREFIX = b"\x80"
WIF_COMPRESSED_SUFFIX = b"\x01"


def _compressed_wif(key_int: int) -> str:
    return base58check_encode(
        MAINNET_WIF_PREFIX + key_int.to_bytes(32, "big") + WIF_COMPRESSED_SUFFIX
    )


async def _verify_provider(
    provider: str,
    expected_proofs: dict[str, str],
    tmpdir: Path,
    *,
    submit_on_target_hit: bool = True,
) -> None:
    submissions: list[dict[str, Any]] = []
    captured_requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        raw_req = json.dumps(
            {
                "method": request.method,
                "url": str(request.url),
                "headers": dict(request.headers),
                "body": request.content.decode("utf-8", errors="replace"),
            }
        )
        captured_requests.append(raw_req)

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

    found_out = tmpdir / f"found_{provider}_{int(submit_on_target_hit)}.txt"
    cfg = PoolConfig(
        provider=provider,
        api_base_url=MOCK_BASE_URL,
        user_token="test-token-128",
        worker_name="rtx4070-e2e-test",
        puzzle_bits=24,
        timeout_seconds=30.0,
        user_agent="BTCPuzzlePTXTest/1.0",
        ledger_path=tmpdir / f"ledger_{provider}.json",
        engine_binary=DEFAULT_ENGINE_BINARY,
        found_key_path=found_out,
        local_chunk_bits=23,
        expected_target_address=TEST_TARGET_ADDR,
        submit_on_target_hit=submit_on_target_hit,
    )
    transport = httpx.MockTransport(handler)
    rc = await run_worker_loop(cfg, max_ranges=1, transport=transport)
    if rc != 0:
        raise RuntimeError(f"Worker loop failed for provider={provider} (rc={rc})")

    expected_subs = 1 if submit_on_target_hit else 0
    if len(submissions) != expected_subs:
        raise RuntimeError(
            f"Expected {expected_subs} HTTP submission(s) for {provider}, got {len(submissions)}"
        )

    all_wire_lower = "\n".join(captured_requests).lower()
    target_wif_lower = _compressed_wif(TEST_TARGET_KEY).lower()
    if f"{TEST_TARGET_KEY:x}" in all_wire_lower or target_wif_lower in all_wire_lower:
        raise RuntimeError(
            f"SECURITY VIOLATION ({provider}): real target key or WIF leaked in outbound HTTP!"
        )
    if "target_found_locally" in all_wire_lower:
        raise RuntimeError(
            f"SECURITY VIOLATION ({provider}): target_found_locally signal leaked in outbound HTTP!"
        )
    if submit_on_target_hit and submissions[0].get("proof_keys") != expected_proofs:
        raise RuntimeError(f"PoW mismatch ({provider}): {submissions[0].get('proof_keys')}")

    saved = found_out.read_text(encoding="utf-8")
    if f"{TEST_TARGET_KEY:064x}" not in saved or "MARA Slipstream" not in saved:
        raise RuntimeError(f"Local key persistence check failed for {provider}")

    gkeys = float(submissions[0]["gkeys_per_second"]) if submissions else 0.0
    LOGGER.info(
        "PASSED provider=%-14s (submit=%s) | real_key_leaked_http=False | local_key_saved=True | %.3f Gkeys/s",
        provider,
        submit_on_target_hit,
        gkeys,
    )


async def _verify_spoofed_target_rejected(tmpdir: Path) -> None:
    def spoof_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "assignment_id": "spoof-attempt",
                "range_start_hex": TEST_RANGE_START_HEX,
                "range_end_hex": TEST_RANGE_END_HEX,
                "target_address": "1BgGZ9tcN4rm9KBzDn7KprQz87SZ26SAMH",
                "proof_addresses": [TEST_TARGET_ADDR],
            },
        )

    cfg = PoolConfig(
        provider="generic_rest",
        api_base_url=MOCK_BASE_URL,
        user_token="test-token-128",
        worker_name="rtx4070-spoof-test",
        puzzle_bits=24,
        timeout_seconds=30.0,
        user_agent="BTCPuzzlePTXTest/1.0",
        ledger_path=tmpdir / "spoof_ledger.json",
        engine_binary=DEFAULT_ENGINE_BINARY,
        found_key_path=tmpdir / "spoof_found.txt",
        local_chunk_bits=23,
        expected_target_address=TEST_TARGET_ADDR,
    )
    try:
        await run_worker_loop(cfg, max_ranges=1, transport=httpx.MockTransport(spoof_handler))
    except ValueError as exc:
        if "Security violation" not in str(exc):
            raise
        LOGGER.info("PASSED target-address spoofing defense (%s)", exc)
        return
    raise RuntimeError("SECURITY FAILURE: spoofed assignment placing target in proof_addresses was NOT rejected!")


async def run_integration_test() -> int:
    expected_proofs = {
        private_key_to_compressed_pubkey_and_address(k)[1]: f"{k:x}" for k in TEST_POW_KEYS
    }
    try:
        with tempfile.TemporaryDirectory() as tmpdir_str:
            tmpdir = Path(tmpdir_str)
            await _verify_spoofed_target_rejected(tmpdir)
            await _verify_provider("generic_rest", expected_proofs, tmpdir, submit_on_target_hit=False)
            await _verify_provider("generic_rest", expected_proofs, tmpdir, submit_on_target_hit=True)
            await _verify_provider("btcpuzzle_info", expected_proofs, tmpdir, submit_on_target_hit=True)
        return 0
    except Exception as exc:
        LOGGER.error("E2E integration test FAILED: %s", exc)
        return 1


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    return asyncio.run(run_integration_test())


if __name__ == "__main__":
    sys.exit(main())
