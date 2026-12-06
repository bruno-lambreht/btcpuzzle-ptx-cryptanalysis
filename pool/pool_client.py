from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import secrets
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENGINE_BINARY = PROJECT_ROOT / "kangaroo_rs" / "target" / "release" / "kangaroo_rs.exe"
DEFAULT_LEDGER_PATH = PROJECT_ROOT / "data" / "scanned_ranges_p71.json"
DEFAULT_FOUND_KEY_PATH = PROJECT_ROOT / "reports" / "p71_found_key.txt"

PUZZLE_71_ADDRESS = "1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU"
PUZZLE_71_RANGE_START = 1 << 70
PUZZLE_71_RANGE_END = (1 << 71) - 1

DEFAULT_POOL_PROVIDER = "local_ledger"
DEFAULT_POOL_API_BASE_URL = "https://btcpuzzle.info/api"
DEFAULT_WORKER_NAME = "rtx4070-ptx"
DEFAULT_PUZZLE_BITS = 71
DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_HTTP_USER_AGENT = "BTCPuzzlePTXWorker/1.0"
DEFAULT_LOCAL_CHUNK_BITS = 33
MAX_HTTP_RETRIES = 3
RETRY_BASE_DELAY_SECONDS = 1.5
MAX_ERROR_BODY_CHARS = 400
MAX_SIMULTANEOUS_TARGETS = 16

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class PoolConfig:
    provider: str
    api_base_url: str
    user_token: str
    worker_name: str
    puzzle_bits: int
    timeout_seconds: float
    user_agent: str
    ledger_path: Path
    engine_binary: Path
    found_key_path: Path
    local_chunk_bits: int
    device_spec: str | None = None


@dataclass(frozen=True)
class WorkAssignment:
    assignment_id: str
    hex_prefix: str
    range_start: int
    range_end: int
    target_address: str
    proof_addresses: tuple[str, ...]

    @property
    def range_start_hex(self) -> str:
        return f"{self.range_start:x}"

    @property
    def range_end_hex(self) -> str:
        return f"{self.range_end:x}"

    def all_addresses(self) -> list[str]:
        combined = [self.target_address]
        for addr in self.proof_addresses:
            if addr and addr != self.target_address and addr not in combined:
                combined.append(addr)
        return combined[:MAX_SIMULTANEOUS_TARGETS]


@dataclass(frozen=True)
class ScanOutcome:
    device: str
    keys_checked: int
    elapsed_seconds: float
    gkeys_per_second: float
    target_hit: dict[str, Any] | None
    proof_hits: dict[str, str]


def _parse_hex_int(raw: str) -> int:
    cleaned = raw.strip().lower().removeprefix("0x")
    return int(cleaned, 16)


def load_pool_config(args: argparse.Namespace) -> PoolConfig:
    load_dotenv(PROJECT_ROOT / ".env")

    provider = (args.provider or os.getenv("POOL_PROVIDER", DEFAULT_POOL_PROVIDER)).strip().lower()
    api_base_url = (
        args.api_url or os.getenv("POOL_API_BASE_URL", DEFAULT_POOL_API_BASE_URL)
    ).strip().rstrip("/")
    user_token = (os.getenv("POOL_USER_TOKEN") or "").strip()
    worker_name = (args.worker or os.getenv("POOL_WORKER_NAME", DEFAULT_WORKER_NAME)).strip()

    bits_raw = str(args.bits) if args.bits is not None else os.getenv("POOL_PUZZLE_BITS", str(DEFAULT_PUZZLE_BITS))
    timeout_raw = os.getenv("POOL_TIMEOUT_SECONDS", str(DEFAULT_HTTP_TIMEOUT_SECONDS))
    try:
        puzzle_bits = int(bits_raw)
        timeout_seconds = float(timeout_raw)
    except ValueError as exc:
        LOGGER.error("Invalid numeric pool config (bits=%r, timeout=%r): %s", bits_raw, timeout_raw, exc)
        raise

    ledger_raw = os.getenv("POOL_LEDGER_PATH", str(DEFAULT_LEDGER_PATH))
    ledger_path = Path(ledger_raw)
    if not ledger_path.is_absolute():
        ledger_path = PROJECT_ROOT / ledger_path

    found_key_path = Path(args.found_out) if args.found_out else DEFAULT_FOUND_KEY_PATH
    if not found_key_path.is_absolute():
        found_key_path = PROJECT_ROOT / found_key_path

    return PoolConfig(
        provider=provider,
        api_base_url=api_base_url,
        user_token=user_token,
        worker_name=worker_name,
        puzzle_bits=puzzle_bits,
        timeout_seconds=timeout_seconds,
        user_agent=os.getenv("HTTP_USER_AGENT", DEFAULT_HTTP_USER_AGENT),
        ledger_path=ledger_path,
        engine_binary=DEFAULT_ENGINE_BINARY,
        found_key_path=found_key_path,
        local_chunk_bits=args.chunk_bits,
        device_spec=args.device or os.getenv("POOL_CUDA_DEVICES") or None,
    )


def _persist_target_key_locally(found_key_path: Path, target_hit: dict[str, Any]) -> None:
    timestamp = datetime.now(timezone.utc).isoformat()
    key_hex = str(target_hit["private_key_hex"]).zfill(64)
    wif = str(target_hit["wif"])
    address = str(target_hit["address"])
    content = (
        f"FOUND TARGET {address} ({timestamp})\n"
        f"Private Key (hex): {key_hex}\n"
        f"Private Key (WIF): {wif}\n"
        "CRITICAL SECURITY NOTICE: Private key was NEVER sent over HTTP.\n"
        "DO NOT broadcast a standard transaction to the public mempool — submit directly via MARA Slipstream.\n"
    )
    try:
        found_key_path.parent.mkdir(parents=True, exist_ok=True)
        found_key_path.write_text(content, encoding="utf-8")
        LOGGER.critical("TARGET KEY SAVED LOCALLY -> %s (address=%s)", found_key_path, address)
    except OSError as exc:
        LOGGER.error("CRITICAL: Failed persisting found key to %s: %s", found_key_path, exc)
        print(content, flush=True)
        raise


async def execute_ptx_range_scan(
    engine_bin: Path,
    assignment: WorkAssignment,
    device_spec: str | None = None,
) -> ScanOutcome:
    if not engine_bin.is_file():
        raise FileNotFoundError(
            f"Compiled RTX 4070 PTX binary missing: {engine_bin} (run `cargo build --release` in kangaroo_rs/)"
        )

    addresses = assignment.all_addresses()
    addr_csv = ",".join(addresses)
    cmd = [
        str(engine_bin),
        "p71-range",
        assignment.range_start_hex,
        assignment.range_end_hex,
        addr_csv,
    ]
    if device_spec:
        cmd.extend(["--device", device_spec])
    LOGGER.info(
        "Launching RTX 4070 PTX scan | id=%s | range=[0x%s..0x%s] | targets=%d",
        assignment.assignment_id,
        assignment.range_start_hex,
        assignment.range_end_hex,
        len(addresses),
    )

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        assert proc.stdout is not None and proc.stderr is not None

        stderr_lines: list[str] = []

        async def _pump_stderr() -> None:
            while True:
                line = await proc.stderr.readline()
                if not line:
                    break
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    stderr_lines.append(text)
                    LOGGER.info("%s", text)

        stdout_task = asyncio.create_task(proc.stdout.read())
        stderr_task = asyncio.create_task(_pump_stderr())
        stdout_bytes, _ = await asyncio.gather(stdout_task, stderr_task)
        await proc.wait()
    except OSError as exc:
        LOGGER.error("Failed launching PTX worker subprocess %s: %s", cmd[0], exc)
        raise

    stdout_text = stdout_bytes.decode("utf-8", errors="replace").strip()
    stderr_text = "\n".join(stderr_lines)
    if proc.returncode != 0:
        LOGGER.error(
            "PTX worker exited with code %d | stderr=%s | stdout=%s",
            proc.returncode,
            stderr_text[:MAX_ERROR_BODY_CHARS],
            stdout_text[:MAX_ERROR_BODY_CHARS],
        )
        raise RuntimeError(f"p71-range failed with exit code {proc.returncode}: {stderr_text}")

    try:
        payload = json.loads(stdout_text)
    except json.JSONDecodeError as exc:
        LOGGER.error("Invalid JSON output from PTX worker: %s | raw=%s", exc, stdout_text[:MAX_ERROR_BODY_CHARS])
        raise

    target_hit: dict[str, Any] | None = None
    proof_hits: dict[str, str] = {}
    for item in payload.get("found", []):
        addr = str(item["address"])
        key_hex = str(item["private_key_hex"])
        if addr == assignment.target_address:
            target_hit = item
        elif addr in assignment.proof_addresses:
            proof_hits[addr] = key_hex

    return ScanOutcome(
        device=str(payload.get("device", "CUDA GPU")),
        keys_checked=int(payload["keys_checked"]),
        elapsed_seconds=float(payload["elapsed_seconds"]),
        gkeys_per_second=float(payload["gkeys_per_second"]),
        target_hit=target_hit,
        proof_hits=proof_hits,
    )


async def _http_request_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    params: dict[str, Any] | None = None,
    json_body: dict[str, Any] | None = None,
) -> httpx.Response:
    last_exc: Exception | None = None
    for attempt in range(1, MAX_HTTP_RETRIES + 1):
        try:
            response = await client.request(
                method,
                url,
                headers=headers,
                params=params,
                json=json_body,
            )
            if response.status_code >= 500 and attempt < MAX_HTTP_RETRIES:
                LOGGER.warning(
                    "Transient HTTP %d from %s %s (attempt %d/%d): %s",
                    response.status_code,
                    method,
                    url,
                    attempt,
                    MAX_HTTP_RETRIES,
                    response.text[:MAX_ERROR_BODY_CHARS],
                )
                await asyncio.sleep(RETRY_BASE_DELAY_SECONDS * attempt)
                continue
            response.raise_for_status()
            return response
        except httpx.HTTPStatusError as exc:
            LOGGER.error(
                "HTTP status error %d on %s %s: %s",
                exc.response.status_code,
                method,
                url,
                exc.response.text[:MAX_ERROR_BODY_CHARS],
            )
            raise
        except httpx.HTTPError as exc:
            last_exc = exc
            LOGGER.warning(
                "Network error on %s %s (attempt %d/%d): %s",
                method,
                url,
                attempt,
                MAX_HTTP_RETRIES,
                exc,
            )
            if attempt < MAX_HTTP_RETRIES:
                await asyncio.sleep(RETRY_BASE_DELAY_SECONDS * attempt)
    assert last_exc is not None
    LOGGER.error("Exhausted %d retries for %s %s: %s", MAX_HTTP_RETRIES, method, url, last_exc)
    raise last_exc


def compute_btcpuzzle_hashed_proof_key(
    proof_addresses: tuple[str, ...],
    proof_hits: dict[str, str],
) -> str:
    """Computes btcpuzzle.info HashedProofKey: SHA-256(concat(64-char UPPERCASE hex keys)) lowercase."""
    missing = [addr for addr in proof_addresses if addr not in proof_hits]
    if missing:
        raise RuntimeError(
            f"Missing {len(missing)}/{len(proof_addresses)} Proof-of-Work keys for submission: {missing}"
        )
    concat = "".join(f"{int(proof_hits[addr], 16):064X}" for addr in proof_addresses)
    return hashlib.sha256(concat.encode("utf-8")).hexdigest().lower()


class BtcPuzzleInfoAdapter:
    """Adapter for official btcpuzzle.info worker API (`GET/PUT /puzzle/{bits}/range`)."""

    def __init__(self, cfg: PoolConfig) -> None:
        if not cfg.user_token or cfg.user_token == "your_pool_user_token_here":
            raise ValueError(
                "POOL_USER_TOKEN must be set in .env to use provider 'btcpuzzle_info'"
            )
        self._cfg = cfg

    def _base_headers(self) -> dict[str, str]:
        return {
            "UserToken": self._cfg.user_token,
            "WorkerName": self._cfg.worker_name,
            "User-Agent": self._cfg.user_agent,
            "Accept": "application/json",
        }

    async def fetch_work(self, client: httpx.AsyncClient) -> WorkAssignment:
        url = f"{self._cfg.api_base_url}/puzzle/{self._cfg.puzzle_bits}/range"
        response = await _http_request_with_retry(client, "GET", url, headers=self._base_headers())
        data = response.json()

        hex_prefix = str(data["hex"]).strip()
        wl_start = str(data["workloadStart"]).strip()
        wl_end = str(data["workloadEnd"]).strip()
        range_start = _parse_hex_int(f"{hex_prefix}{wl_start}")
        span = _parse_hex_int(wl_end) - _parse_hex_int(wl_start)
        if span < 0:
            raise ValueError(f"Invalid workload bounds: start={wl_start}, end={wl_end}")
        range_end = range_start + span

        target_addr = str(data.get("targetAddress") or PUZZLE_71_ADDRESS)
        proofs_raw = data.get("proofOfWorkAddresses") or []
        assignment_id = f"p{self._cfg.puzzle_bits}:{hex_prefix}"

        return WorkAssignment(
            assignment_id=assignment_id,
            hex_prefix=hex_prefix,
            range_start=range_start,
            range_end=range_end,
            target_address=target_addr,
            proof_addresses=tuple(str(a) for a in proofs_raw),
        )

    async def submit_work(
        self,
        client: httpx.AsyncClient,
        assignment: WorkAssignment,
        outcome: ScanOutcome,
    ) -> dict[str, Any]:
        # Security invariant: ONLY HashedProofKey of PoW addresses is sent via headers; real target key stays local.
        hashed_proof = compute_btcpuzzle_hashed_proof_key(
            assignment.proof_addresses,
            outcome.proof_hits,
        )
        headers = self._base_headers()
        headers["HEX"] = assignment.hex_prefix
        headers["HashedProofKey"] = hashed_proof
        headers["GPUCount"] = "1"
        headers["IsForceContinue"] = "false"

        url = f"{self._cfg.api_base_url}/puzzle/{self._cfg.puzzle_bits}/range"
        response = await _http_request_with_retry(
            client,
            "PUT",
            url,
            headers=headers,
        )
        return response.json() if response.content else {"status": "ok"}


class GenericRestAdapter:
    """Clean open JSON REST pool adapter (`GET /v1/work`, `POST /v1/submit`) for custom pools & rigs."""

    def __init__(self, cfg: PoolConfig) -> None:
        self._cfg = cfg

    def _headers(self) -> dict[str, str]:
        headers = {
            "User-Agent": self._cfg.user_agent,
            "X-Worker-Name": self._cfg.worker_name,
            "Accept": "application/json",
        }
        if self._cfg.user_token and self._cfg.user_token != "your_pool_user_token_here":
            headers["Authorization"] = f"Bearer {self._cfg.user_token}"
        return headers

    async def fetch_work(self, client: httpx.AsyncClient) -> WorkAssignment:
        url = f"{self._cfg.api_base_url}/v1/work"
        response = await _http_request_with_retry(
            client,
            "GET",
            url,
            headers=self._headers(),
            params={"puzzle": self._cfg.puzzle_bits, "worker": self._cfg.worker_name},
        )
        data = response.json()
        return WorkAssignment(
            assignment_id=str(data["assignment_id"]),
            hex_prefix=str(data.get("hex", "")),
            range_start=_parse_hex_int(str(data["range_start_hex"])),
            range_end=_parse_hex_int(str(data["range_end_hex"])),
            target_address=str(data["target_address"]),
            proof_addresses=tuple(str(a) for a in data.get("proof_addresses", [])),
        )

    async def submit_work(
        self,
        client: httpx.AsyncClient,
        assignment: WorkAssignment,
        outcome: ScanOutcome,
    ) -> dict[str, Any]:
        # Security invariant: ONLY proof-of-work keys leave the host; real target private key is NEVER sent.
        url = f"{self._cfg.api_base_url}/v1/submit"
        payload = {
            "assignment_id": assignment.assignment_id,
            "worker": self._cfg.worker_name,
            "range_start_hex": assignment.range_start_hex,
            "range_end_hex": assignment.range_end_hex,
            "proof_keys": outcome.proof_hits,
            "keys_checked": outcome.keys_checked,
            "elapsed_seconds": round(outcome.elapsed_seconds, 4),
            "gkeys_per_second": round(outcome.gkeys_per_second, 4),
            "target_found_locally": outcome.target_hit is not None,
        }
        response = await _http_request_with_retry(
            client,
            "POST",
            url,
            headers=self._headers(),
            json_body=payload,
        )
        return response.json() if response.content else {"status": "ok"}


class LocalLedgerAdapter:
    """Bayesian non-overlapping local range ledger ensuring zero duplicate scans across runs."""

    def __init__(self, cfg: PoolConfig) -> None:
        self._cfg = cfg
        self._scanned: list[tuple[int, int]] = []
        self._load_ledger()

    def _load_ledger(self) -> None:
        if not self._cfg.ledger_path.is_file():
            self._scanned = []
            return
        try:
            raw = json.loads(self._cfg.ledger_path.read_text(encoding="utf-8"))
            self._scanned = [
                (_parse_hex_int(entry["start_hex"]), _parse_hex_int(entry["end_hex"]))
                for entry in raw.get("scanned_ranges", [])
            ]
        except (OSError, json.JSONDecodeError, KeyError, ValueError) as exc:
            LOGGER.error("Failed reading local ledger %s: %s", self._cfg.ledger_path, exc)
            raise

    def _save_ledger(self) -> None:
        merged = self._merge_intervals(self._scanned)
        self._scanned = merged
        total_keys = sum(end - start + 1 for start, end in merged)
        payload = {
            "puzzle_bits": self._cfg.puzzle_bits,
            "target_address": PUZZLE_71_ADDRESS,
            "total_keys_scanned": total_keys,
            "updated_utc": datetime.now(timezone.utc).isoformat(),
            "scanned_ranges": [
                {"start_hex": f"{s:x}", "end_hex": f"{e:x}"} for s, e in merged
            ],
        }
        try:
            self._cfg.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self._cfg.ledger_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            tmp_path.replace(self._cfg.ledger_path)
        except OSError as exc:
            LOGGER.error("Failed saving local ledger %s: %s", self._cfg.ledger_path, exc)
            raise

    @staticmethod
    def _merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
        if not intervals:
            return []
        ordered = sorted(intervals)
        merged = [ordered[0]]
        for start, end in ordered[1:]:
            prev_start, prev_end = merged[-1]
            if start <= prev_end + 1:
                merged[-1] = (prev_start, max(prev_end, end))
            else:
                merged.append((start, end))
        return merged

    def _overlaps_scanned(self, start: int, end: int) -> bool:
        for s, e in self._scanned:
            if start <= e and end >= s:
                return True
        return False

    async def fetch_work(self, _client: httpx.AsyncClient) -> WorkAssignment:
        chunk_size = 1 << self._cfg.local_chunk_bits
        space_start = 1 << (self._cfg.puzzle_bits - 1)
        space_end = (1 << self._cfg.puzzle_bits) - 1
        max_offset = max(1, (space_end - space_start + 1) - chunk_size)

        for _ in range(128):
            offset = secrets.randbelow(max_offset)
            start = space_start + offset
            end = min(space_end, start + chunk_size - 1)
            if not self._overlaps_scanned(start, end):
                return WorkAssignment(
                    assignment_id=f"local-{len(self._scanned):06d}-{start:x}",
                    hex_prefix="",
                    range_start=start,
                    range_end=end,
                    target_address=PUZZLE_71_ADDRESS,
                    proof_addresses=(),
                )
        raise RuntimeError("Could not sample a non-overlapping local chunk after 128 attempts")

    async def submit_work(
        self,
        _client: httpx.AsyncClient,
        assignment: WorkAssignment,
        outcome: ScanOutcome,
    ) -> dict[str, Any]:
        self._scanned.append((assignment.range_start, assignment.range_end))
        self._save_ledger()
        return {
            "status": "recorded_local_ledger",
            "ledger_intervals": len(self._scanned),
            "gkeys_per_second": round(outcome.gkeys_per_second, 4),
        }


def build_adapter(cfg: PoolConfig) -> BtcPuzzleInfoAdapter | GenericRestAdapter | LocalLedgerAdapter:
    if cfg.provider == "btcpuzzle_info":
        return BtcPuzzleInfoAdapter(cfg)
    if cfg.provider == "generic_rest":
        return GenericRestAdapter(cfg)
    if cfg.provider == "local_ledger":
        return LocalLedgerAdapter(cfg)
    raise ValueError(
        f"Unsupported POOL_PROVIDER={cfg.provider!r} (use btcpuzzle_info | generic_rest | local_ledger)"
    )


async def run_worker_loop(
    cfg: PoolConfig,
    max_ranges: int,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    adapter = build_adapter(cfg)
    timeout = httpx.Timeout(cfg.timeout_seconds)
    completed = 0

    async with httpx.AsyncClient(timeout=timeout, transport=transport) as client:
        while max_ranges == 0 or completed < max_ranges:
            assignment = await adapter.fetch_work(client)
            outcome = await execute_ptx_range_scan(cfg.engine_binary, assignment, cfg.device_spec)
            LOGGER.info(
                "Completed %s | %s | %s keys in %.3fs => %.3f Gkeys/s | proofs=%d/%d | target_hit=%s",
                assignment.assignment_id,
                outcome.device,
                f"{outcome.keys_checked:,}",
                outcome.elapsed_seconds,
                outcome.gkeys_per_second,
                len(outcome.proof_hits),
                len(assignment.proof_addresses),
                outcome.target_hit is not None,
            )

            if outcome.target_hit is not None:
                _persist_target_key_locally(cfg.found_key_path, outcome.target_hit)

            ack = await adapter.submit_work(client, assignment, outcome)
            LOGGER.info("Coordinator ack: %s", json.dumps(ack))
            completed += 1

            if outcome.target_hit is not None:
                LOGGER.critical("Stopping worker cleanly after recovering target key!")
                return 0

    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async HTTP Pool Client for RTX 4070 CUDA PTX Puzzle #71 Engine",
    )
    parser.add_argument(
        "--provider",
        choices=("btcpuzzle_info", "generic_rest", "local_ledger"),
        default=None,
        help="Pool protocol adapter (defaults to POOL_PROVIDER in .env)",
    )
    parser.add_argument("--api-url", default=None, help="Override POOL_API_BASE_URL")
    parser.add_argument("--worker", default=None, help="Override POOL_WORKER_NAME")
    parser.add_argument("--bits", type=int, default=None, help="Override POOL_PUZZLE_BITS")
    parser.add_argument(
        "--chunk-bits",
        type=int,
        default=DEFAULT_LOCAL_CHUNK_BITS,
        help="Chunk size 2^chunk_bits for local_ledger mode (default: 33 = 8.59B keys)",
    )
    parser.add_argument(
        "--max-ranges",
        type=int,
        default=1,
        help="Number of ranges to scan before exiting (0 = run continuously)",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="CUDA device selector forwarded to kangaroo_rs p71-range (e.g. 0, 0,1, or all)",
    )
    parser.add_argument(
        "--found-out",
        default=None,
        help="Output path for locally recovered target private key",
    )
    return parser.parse_args(argv)


async def async_main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        cfg = load_pool_config(args)
        return await run_worker_loop(cfg, args.max_ranges)
    except Exception as exc:
        LOGGER.error("Pool worker terminated with error: %s", exc)
        return 1


def main() -> int:
    return asyncio.run(async_main())


if __name__ == "__main__":
    sys.exit(main())
