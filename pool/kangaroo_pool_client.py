from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import re
import secrets
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENGINE_BINARY = PROJECT_ROOT / "kangaroo_rs" / "target" / "release" / "kangaroo_rs.exe"
DEFAULT_CHECKPOINT_DIR = PROJECT_ROOT / "data" / "kangaroo"

DEFAULT_POOL_API_BASE_URL = "https://btcpuzzle.info/api"
DEFAULT_WORKER_NAME = "rtx4070-ptx"
DEFAULT_KANGAROO_BITS = 140
DEFAULT_HTTP_TIMEOUT_SECONDS = 30.0
DEFAULT_HTTP_USER_AGENT = "BTCPuzzlePTXWorker/1.0"
DEFAULT_ROUND_MS = 2000
DEFAULT_CHECKPOINT_INTERVAL_SECONDS = 300.0
MIN_SUBMIT_INTERVAL_SECONDS = 10
MAX_SUBMIT_INTERVAL_SECONDS = 1800
MAX_HTTP_RETRIES = 3
RETRY_BASE_DELAY_SECONDS = 1.5
MAX_RETRY_AFTER_SECONDS = 60.0
RETRY_JITTER_MS = 500
HTTP_RETRYABLE_STATUS_CODES = frozenset({408, 429})
DP_RETRY_BACKOFF_SECONDS = 30.0
MAX_ERROR_BODY_CHARS = 400
EXPECTED_ALGORITHM = "tw-v3"
CHECKPOINT_MAGIC = b"BPKC3\n"
SUBPROCESS_STREAM_LIMIT_BYTES = 16 * 1024 * 1024
CAPACITY_TIMEOUT_SECONDS = 30.0
SUBPROCESS_STARTUP_TIMEOUT_SECONDS = 120.0
SUBPROCESS_CMD_TIMEOUT_SECONDS = 60.0
SUBPROCESS_QUIT_TIMEOUT_SECONDS = 15.0
SUBPROCESS_TERM_TIMEOUT_SECONDS = 5.0
SAFE_WORKER_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+$")

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class KangarooPoolConfig:
    api_base_url: str
    user_token: str
    worker_name: str
    puzzle_bits: int
    device_id: int
    timeout_seconds: float
    user_agent: str
    engine_binary: Path
    checkpoint_dir: Path
    max_seconds: float
    submit_interval_override: int | None


def _validate_worker_name(worker_name: str) -> str:
    cleaned = worker_name.strip()
    if not cleaned or cleaned in (".", "..") or not SAFE_WORKER_NAME_RE.match(cleaned):
        raise ValueError(
            f"Invalid worker_name {worker_name!r}: only [A-Za-z0-9._-] allowed"
        )
    return cleaned


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    tmp_path.replace(path)


def load_config(args: argparse.Namespace) -> KangarooPoolConfig:
    load_dotenv(PROJECT_ROOT / ".env")

    api_base_url = (
        args.api_url or os.getenv("POOL_API_BASE_URL") or DEFAULT_POOL_API_BASE_URL
    ).strip().rstrip("/")
    user_token = (os.getenv("POOL_USER_TOKEN") or "").strip()
    if not user_token or user_token == "your_pool_user_token_here":
        raise ValueError("POOL_USER_TOKEN must be configured in .env for shared Kangaroo pool")

    worker_name = _validate_worker_name(
        args.worker or os.getenv("POOL_WORKER_NAME") or DEFAULT_WORKER_NAME
    )
    timeout_raw = (os.getenv("POOL_TIMEOUT_SECONDS") or str(DEFAULT_HTTP_TIMEOUT_SECONDS)).strip()
    try:
        timeout_seconds = float(timeout_raw)
    except ValueError as exc:
        LOGGER.error("Invalid POOL_TIMEOUT_SECONDS=%r: %s", timeout_raw, exc)
        raise
    if not math.isfinite(timeout_seconds) or timeout_seconds <= 0.0:
        raise ValueError(f"POOL_TIMEOUT_SECONDS must be finite and positive, got {timeout_seconds!r}")
    if args.bits <= 0 or args.device < 0:
        raise ValueError(f"Invalid --bits={args.bits} or --device={args.device}")
    max_seconds = float(args.max_seconds)
    if not math.isfinite(max_seconds) or max_seconds < 0.0:
        raise ValueError(f"Invalid --max-seconds={max_seconds!r}")

    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else DEFAULT_CHECKPOINT_DIR
    if not checkpoint_dir.is_absolute():
        checkpoint_dir = PROJECT_ROOT / checkpoint_dir

    return KangarooPoolConfig(
        api_base_url=api_base_url,
        user_token=user_token,
        worker_name=worker_name,
        puzzle_bits=args.bits,
        device_id=args.device,
        timeout_seconds=timeout_seconds,
        user_agent=(os.getenv("HTTP_USER_AGENT") or DEFAULT_HTTP_USER_AGENT).strip(),
        engine_binary=DEFAULT_ENGINE_BINARY,
        checkpoint_dir=checkpoint_dir,
        max_seconds=max_seconds,
        submit_interval_override=args.submit_interval,
    )


def _load_or_create_security_hash(checkpoint_dir: Path, worker_name: str) -> str:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    sec_path = checkpoint_dir / f"{worker_name}.sechash"
    if sec_path.is_file():
        try:
            existing = sec_path.read_text(encoding="utf-8").strip()
            if len(existing) == 64 and all(c in "0123456789abcdefABCDEF" for c in existing):
                return existing.lower()
        except OSError as exc:
            LOGGER.warning("Could not read security hash %s (%s); regenerating", sec_path, exc)
    raw = f"{worker_name}:{secrets.token_hex(32)}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    try:
        _atomic_write_text(sec_path, digest)
    except OSError as exc:
        LOGGER.error("Failed persisting security hash to %s: %s", sec_path, exc)
        raise
    return digest


def _read_checkpoint_header(checkpoint_path: Path) -> dict[str, Any] | None:
    if not checkpoint_path.is_file():
        return None
    try:
        data = checkpoint_path.read_bytes()
    except OSError as exc:
        LOGGER.warning("Could not read checkpoint %s: %s", checkpoint_path, exc)
        return None
    if len(data) < len(CHECKPOINT_MAGIC) + 32 or not data.startswith(CHECKPOINT_MAGIC):
        return None
    body, checksum = data[:-32], data[-32:]
    if hashlib.sha256(body).digest() != checksum:
        LOGGER.warning("Checkpoint %s failed SHA-256 verification; starting fresh", checkpoint_path)
        return None
    rest = body[len(CHECKPOINT_MAGIC):]
    nl = rest.find(b"\n")
    if nl < 0:
        return None
    try:
        return json.loads(rest[:nl].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        LOGGER.warning("Corrupt checkpoint header in %s: %s", checkpoint_path, exc)
        return None


def _load_journal_sent_x(journal_path: Path, job_id: str) -> set[str]:
    if not journal_path.is_file():
        return set()
    sent: set[str] = set()
    corrupt_lines = 0
    try:
        raw_lines = journal_path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        LOGGER.warning("Failed reading DP journal %s: %s", journal_path, exc)
        return sent
    for line in raw_lines:
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            corrupt_lines += 1
            continue
        if isinstance(item, dict) and item.get("job") == job_id and isinstance(item.get("x"), str):
            sent.add(item["x"])
    if corrupt_lines > 0:
        LOGGER.warning("Skipped %d corrupt line(s) in DP journal %s", corrupt_lines, journal_path)
    return sent


def _append_journal(journal_path: Path, job_id: str, dps: list[dict[str, Any]]) -> None:
    if not dps:
        return
    journal_path.parent.mkdir(parents=True, exist_ok=True)
    now = int(time.time())
    try:
        with journal_path.open("a", encoding="utf-8") as fh:
            for dp in dps:
                rec = {
                    "t": now,
                    "job": job_id,
                    "k": dp["k"],
                    "x": dp["x"],
                    "d": dp["d"],
                    "p": dp["p"],
                }
                fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
    except OSError as exc:
        LOGGER.error("Failed appending accepted DPs to journal %s: %s", journal_path, exc)


def _load_pending_dps(pending_path: Path, job_id: str) -> list[dict[str, Any]]:
    if not pending_path.is_file():
        return []
    try:
        raw = json.loads(pending_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Ignoring corrupt pending DP file %s: %s", pending_path, exc)
        return []
    if not isinstance(raw, dict) or raw.get("jobId") != job_id:
        try:
            pending_path.unlink(missing_ok=True)
        except OSError as exc:
            LOGGER.warning("Could not remove stale pending file %s: %s", pending_path, exc)
        return []
    dps = raw.get("dps")
    return list(dps) if isinstance(dps, list) else []


def _save_pending_dps(pending_path: Path, job_id: str, dps: list[dict[str, Any]]) -> None:
    if not dps:
        try:
            pending_path.unlink(missing_ok=True)
        except OSError as exc:
            LOGGER.warning("Could not clear pending file %s: %s", pending_path, exc)
        return
    payload = {"jobId": job_id, "updatedUtc": datetime.now(timezone.utc).isoformat(), "dps": dps}
    try:
        _atomic_write_text(pending_path, json.dumps(payload, separators=(",", ":")))
    except OSError as exc:
        LOGGER.error("Failed saving %d pending DPs to %s: %s", len(dps), pending_path, exc)


def _retry_delay_seconds(response: httpx.Response | None, attempt: int) -> float:
    base = RETRY_BASE_DELAY_SECONDS * attempt
    if response is not None:
        raw_after = response.headers.get("Retry-After")
        if raw_after is not None:
            try:
                parsed = float(raw_after.strip())
                if math.isfinite(parsed) and parsed > 0.0:
                    base = min(parsed, MAX_RETRY_AFTER_SECONDS)
            except ValueError:
                LOGGER.debug("Ignoring non-numeric Retry-After header: %r", raw_after)
    jitter = secrets.randbelow(RETRY_JITTER_MS) / 1000.0
    return base + jitter


async def _http_json_with_retry(
    client: httpx.AsyncClient,
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    last_exc: Exception | None = None
    for attempt in range(1, MAX_HTTP_RETRIES + 1):
        try:
            response = await client.request(method, url, headers=headers, json=json_body)
            is_retryable = (
                response.status_code >= 500 or response.status_code in HTTP_RETRYABLE_STATUS_CODES
            )
            if is_retryable and attempt < MAX_HTTP_RETRIES:
                delay = _retry_delay_seconds(response, attempt)
                LOGGER.warning(
                    "Transient HTTP %d on %s %s (attempt %d/%d, retry in %.2fs): %s",
                    response.status_code,
                    method,
                    url,
                    attempt,
                    MAX_HTTP_RETRIES,
                    delay,
                    response.text[:MAX_ERROR_BODY_CHARS],
                )
                await asyncio.sleep(delay)
                continue
            response.raise_for_status()
            if not response.content:
                return {}
            try:
                parsed = response.json()
            except json.JSONDecodeError as exc:
                LOGGER.error(
                    "Invalid JSON from %s %s: %s | body=%s",
                    method,
                    url,
                    exc,
                    response.text[:MAX_ERROR_BODY_CHARS],
                )
                raise
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object from {method} {url}, got {type(parsed).__name__}")
            return parsed
        except httpx.HTTPStatusError as exc:
            LOGGER.error(
                "HTTP %d on %s %s: %s",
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
                await asyncio.sleep(_retry_delay_seconds(None, attempt))
    if last_exc is None:
        raise RuntimeError(f"HTTP request failed without exception on {method} {url}")
    LOGGER.error("Exhausted %d retries on %s %s: %s", MAX_HTTP_RETRIES, method, url, last_exc)
    raise last_exc


async def _terminate_subprocess(proc: asyncio.subprocess.Process) -> None:
    if proc.returncode is not None:
        return
    try:
        proc.terminate()
    except ProcessLookupError:
        return
    try:
        await asyncio.wait_for(proc.wait(), timeout=SUBPROCESS_TERM_TIMEOUT_SECONDS)
    except asyncio.TimeoutError:
        try:
            proc.kill()
        except ProcessLookupError:
            return
        await proc.wait()


async def query_gpu_capacity(
    engine_bin: Path,
    device_id: int,
    max_kangaroos: int,
) -> dict[str, Any]:
    if not engine_bin.is_file():
        raise FileNotFoundError(
            f"Compiled RTX 4070 PTX binary missing: {engine_bin} (run `cargo build --release` in kangaroo_rs/)"
        )
    cmd = [
        str(engine_bin),
        "tw-v3-capacity",
        "--device",
        str(device_id),
        "--max-kangaroos",
        str(max_kangaroos),
    ]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            limit=SUBPROCESS_STREAM_LIMIT_BYTES,
        )
    except OSError as exc:
        LOGGER.error("Failed launching tw-v3-capacity subprocess: %s", exc)
        raise
    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(),
            timeout=CAPACITY_TIMEOUT_SECONDS,
        )
    except (asyncio.TimeoutError, asyncio.CancelledError):
        await _terminate_subprocess(proc)
        raise
    if proc.returncode != 0:
        err_text = stderr_b.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"tw-v3-capacity failed (rc={proc.returncode}): {err_text}")
    try:
        return json.loads(stdout_b.decode("utf-8", errors="replace").strip())
    except json.JSONDecodeError as exc:
        LOGGER.error("Invalid JSON from tw-v3-capacity: %s", exc)
        raise


class PersistentTwV3Worker:
    """Async wrapper around the persistent `kangaroo_rs tw-v3-serve` GPU subprocess."""

    def __init__(
        self,
        proc: asyncio.subprocess.Process,
        ready_info: dict[str, Any],
        stderr_task: asyncio.Task[None],
    ) -> None:
        self._proc = proc
        self.ready_info = ready_info
        self._stderr_task = stderr_task

    @staticmethod
    async def _drain_stderr_stream(
        stderr_stream: asyncio.StreamReader | None,
        captured: list[str] | None = None,
    ) -> None:
        if stderr_stream is None:
            return
        while True:
            line = await stderr_stream.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                if captured is not None and len(captured) < 50:
                    captured.append(text)
                LOGGER.info("[gpu] %s", text)

    @classmethod
    async def spawn(
        cls,
        engine_bin: Path,
        params_path: Path,
        job_path: Path,
        checkpoint_path: Path,
        device_id: int,
    ) -> PersistentTwV3Worker:
        cmd = [
            str(engine_bin),
            "tw-v3-serve",
            str(params_path),
            str(job_path),
            str(checkpoint_path),
            "--device",
            str(device_id),
        ]
        extra_kwargs: dict[str, Any] = {}
        if sys.platform == "win32":
            # Isolate child from parent Ctrl+C console signal so graceful BPKC3 checkpointing completes.
            extra_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                limit=SUBPROCESS_STREAM_LIMIT_BYTES,
                **extra_kwargs,
            )
        except OSError as exc:
            LOGGER.error("Failed launching tw-v3-serve subprocess: %s", exc)
            raise

        startup_stderr: list[str] = []
        stderr_task = asyncio.create_task(cls._drain_stderr_stream(proc.stderr, startup_stderr))
        try:
            if proc.stdout is None or proc.stdin is None:
                raise RuntimeError("tw-v3-serve subprocess pipes unavailable")
            ready_line = await asyncio.wait_for(
                proc.stdout.readline(),
                timeout=SUBPROCESS_STARTUP_TIMEOUT_SECONDS,
            )
            if not ready_line:
                await proc.wait()
                await asyncio.gather(stderr_task, return_exceptions=True)
                raise RuntimeError(
                    f"tw-v3-serve exited before ready (rc={proc.returncode}): "
                    f"{' | '.join(startup_stderr)}"
                )
            ready_info = json.loads(ready_line.decode("utf-8", errors="replace").strip())
            if not isinstance(ready_info, dict) or ready_info.get("event") != "ready":
                raise RuntimeError(f"Unexpected tw-v3-serve startup payload: {ready_info}")
            return cls(proc, ready_info, stderr_task)
        except BaseException:
            await _terminate_subprocess(proc)
            stderr_task.cancel()
            await asyncio.gather(stderr_task, return_exceptions=True)
            raise

    async def _send_cmd(
        self,
        payload: dict[str, Any],
        *,
        expected_event: str,
        timeout_seconds: float = SUBPROCESS_CMD_TIMEOUT_SECONDS,
    ) -> dict[str, Any]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("tw-v3-serve pipes closed")
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self._proc.stdin.write(raw)
        await self._proc.stdin.drain()
        try:
            line = await asyncio.wait_for(self._proc.stdout.readline(), timeout=timeout_seconds)
        except asyncio.TimeoutError as exc:
            LOGGER.error("Timed out waiting for tw-v3-serve response to %s", payload.get("cmd"))
            raise RuntimeError(f"tw-v3-serve command {payload.get('cmd')!r} timed out") from exc
        if not line:
            rc = await self._proc.wait()
            raise RuntimeError(f"tw-v3-serve closed stdout unexpectedly (rc={rc})")
        resp = json.loads(line.decode("utf-8", errors="replace").strip())
        if not isinstance(resp, dict) or resp.get("event") != expected_event:
            raise RuntimeError(
                f"Unexpected tw-v3-serve event for {payload.get('cmd')!r}: "
                f"expected {expected_event!r}, got {resp!r}"
            )
        return resp

    async def run_ms(self, ms: int) -> dict[str, Any]:
        cmd_timeout = max(SUBPROCESS_CMD_TIMEOUT_SECONDS, (ms / 1000.0) * 5.0 + 30.0)
        return await self._send_cmd(
            {"cmd": "run_ms", "ms": ms},
            expected_event="step",
            timeout_seconds=cmd_timeout,
        )

    async def reseed(self, indices: list[int]) -> dict[str, Any]:
        return await self._send_cmd({"cmd": "reseed", "indices": indices}, expected_event="reseeded")

    async def checkpoint(self) -> dict[str, Any]:
        return await self._send_cmd({"cmd": "checkpoint"}, expected_event="checkpoint")

    async def quit(self) -> None:
        try:
            await self._send_cmd(
                {"cmd": "quit"},
                expected_event="bye",
                timeout_seconds=SUBPROCESS_QUIT_TIMEOUT_SECONDS,
            )
            await asyncio.wait_for(self._proc.wait(), timeout=SUBPROCESS_TERM_TIMEOUT_SECONDS)
        except Exception as exc:
            LOGGER.warning("Graceful tw-v3-serve quit failed (%s); terminating subprocess", exc)
            await _terminate_subprocess(self._proc)
        finally:
            self._stderr_task.cancel()
            await asyncio.gather(self._stderr_task, return_exceptions=True)


async def _submit_dp_batch(
    client: httpx.AsyncClient,
    cfg: KangarooPoolConfig,
    job_id: str,
    epoch: int,
    delta_steps: int,
    dps: list[dict[str, Any]],
) -> dict[str, Any]:
    url = f"{cfg.api_base_url}/puzzle/{cfg.puzzle_bits}/kangaroo/dp"
    headers = {
        "UserToken": cfg.user_token,
        "WorkerName": cfg.worker_name,
        "JobId": job_id,
        "User-Agent": cfg.user_agent,
        "Accept": "application/json",
    }
    body = {
        "batchId": secrets.token_hex(16),
        "epoch": epoch,
        "steps": str(delta_steps),
        "dps": dps,
    }
    return await _http_json_with_retry(client, "POST", url, headers=headers, json_body=body)


def _install_stop_handlers(
    loop: asyncio.AbstractEventLoop,
    stop_event: asyncio.Event,
) -> list[tuple[signal.Signals, Any]]:
    prev_handlers: list[tuple[signal.Signals, Any]] = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            try:
                prev = signal.getsignal(sig)

                def _on_signal(_signum: int, _frame: Any) -> None:
                    loop.call_soon_threadsafe(stop_event.set)

                signal.signal(sig, _on_signal)
                prev_handlers.append((sig, prev))
            except (ValueError, OSError) as exc:
                LOGGER.debug("Could not register fallback handler for %s: %s", sig, exc)
    return prev_handlers


def _restore_signal_handlers(prev_handlers: list[tuple[signal.Signals, Any]]) -> None:
    for sig, handler in prev_handlers:
        try:
            signal.signal(sig, handler)
        except (ValueError, OSError) as exc:
            LOGGER.debug("Could not restore handler for %s: %s", sig, exc)


def _process_dp_ack(
    resp: dict[str, Any],
    sent_count: int,
    accepted_total: int,
    duplicate_total: int,
    invalid_total: int,
    *,
    is_final: bool = False,
) -> tuple[int, int, int, str, list[int]]:
    acc = int(resp.get("accepted", 0))
    dup = int(resp.get("duplicate", 0))
    inv = int(resp.get("invalid", 0))
    job_acc = int(resp.get("jobAcceptedTotal", accepted_total + acc))
    accepted_total = max(accepted_total + acc, job_acc)
    duplicate_total += dup
    invalid_total += inv
    status = str(resp.get("status", "continue"))
    label = "Final POST /dp flush" if is_final else "POST /dp ack"
    LOGGER.info(
        "%s | sent=%d | accepted=%d | dup=%d | invalid=%d | jobTotal=%d | status=%s | msg=%s",
        label,
        sent_count,
        acc,
        dup,
        inv,
        accepted_total,
        status,
        resp.get("message"),
    )
    dead_indices = [int(k) for k in resp.get("dead", [])]
    return accepted_total, duplicate_total, invalid_total, status, dead_indices


async def run_kangaroo_pool_worker(
    cfg: KangarooPoolConfig,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    prev_sig_handlers = _install_stop_handlers(loop, stop_event)

    try:
        return await _run_kangaroo_pool_session(cfg, stop_event, transport)
    finally:
        _restore_signal_handlers(prev_sig_handlers)


async def _run_kangaroo_pool_session(
    cfg: KangarooPoolConfig,
    stop_event: asyncio.Event,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cfg.checkpoint_dir / f"{cfg.puzzle_bits}-{cfg.worker_name}.checkpoint"
    journal_path = cfg.checkpoint_dir / f"{cfg.puzzle_bits}-{cfg.worker_name}.journal.jsonl"
    pending_path = cfg.checkpoint_dir / f"{cfg.puzzle_bits}-{cfg.worker_name}.pending.json"
    params_path = cfg.checkpoint_dir / f"{cfg.puzzle_bits}-{cfg.worker_name}-params.json"
    job_path = cfg.checkpoint_dir / f"{cfg.puzzle_bits}-{cfg.worker_name}-job.json"
    sec_hash = _load_or_create_security_hash(cfg.checkpoint_dir, cfg.worker_name)

    timeout = httpx.Timeout(cfg.timeout_seconds)
    # Never follow redirects so UserToken header cannot leak cross-origin.
    async with httpx.AsyncClient(
        timeout=timeout,
        follow_redirects=False,
        transport=transport,
    ) as client:
        params_url = f"{cfg.api_base_url}/puzzle/{cfg.puzzle_bits}/kangaroo/params"
        params_data = await _http_json_with_retry(
            client,
            "GET",
            params_url,
            headers={"User-Agent": cfg.user_agent, "Accept": "application/json"},
        )
        if params_data.get("algorithm") != EXPECTED_ALGORITHM:
            raise RuntimeError(
                f"Pool puzzle #{cfg.puzzle_bits} uses unsupported algorithm {params_data.get('algorithm')!r}"
            )
        epoch = int(params_data["epoch"])
        max_k_per_job = int(params_data["maxKangaroosPerJob"])
        LOGGER.info(
            "Loaded Puzzle #%d params | algo=%s | epoch=%d | dpBits=%d | auditBits=%d | jumps=%d",
            cfg.puzzle_bits,
            params_data["algorithm"],
            epoch,
            int(params_data["dpBits"]),
            int(params_data["auditBits"]),
            int(params_data["jumpCount"]),
        )

        cap = await query_gpu_capacity(cfg.engine_binary, cfg.device_id, max_k_per_job)
        wanted_kangaroos = int(cap["kangaroos"])
        gpu_name = str(cap["device_name"])
        LOGGER.info(
            "GPU #%d ready: %s (%d SMs) | L2-sweet-spot geometry=%dx128x%d => %d kangaroos",
            cfg.device_id,
            gpu_name,
            int(cap["sm_count"]),
            int(cap["blocks"]),
            int(cap["batch"]),
            wanted_kangaroos,
        )

        ck_header = _read_checkpoint_header(checkpoint_path)
        resume_job_id = (
            str(ck_header["jobId"])
            if ck_header and int(ck_header.get("epoch", -1)) == epoch
            else None
        )

        job_url = f"{cfg.api_base_url}/puzzle/{cfg.puzzle_bits}/kangaroo/job"
        job_data: dict[str, Any] | None = None
        for attempt_resume in (resume_job_id, None):
            job_headers = {
                "UserToken": cfg.user_token,
                "WorkerName": cfg.worker_name,
                "SecurityHash": sec_hash,
                "GPUName": gpu_name,
                "GPUCount": "1",
                "Kangaroos": str(wanted_kangaroos),
                "User-Agent": cfg.user_agent,
                "Accept": "application/json",
            }
            if attempt_resume:
                job_headers["JobId"] = attempt_resume
            try:
                job_data = await _http_json_with_retry(client, "GET", job_url, headers=job_headers)
                break
            except httpx.HTTPStatusError as exc:
                if attempt_resume and "job_not_resumable" in exc.response.text:
                    LOGGER.warning("Saved job %s is not resumable; requesting a fresh job", attempt_resume)
                    checkpoint_path.unlink(missing_ok=True)
                    continue
                raise

        if job_data is None:
            raise RuntimeError("Coordinator did not return a job payload")
        job_epoch = int(job_data.get("epoch", epoch))
        if job_epoch != epoch:
            raise RuntimeError(
                f"Epoch mismatch between /params ({epoch}) and /job ({job_epoch}); restart to refresh params"
            )
        job_id = str(job_data["jobId"])
        max_batch = max(1, int(job_data.get("maxBatch", 2000)))
        server_interval = int(job_data.get("submitIntervalSeconds", 120))
        submit_interval = cfg.submit_interval_override or server_interval
        submit_interval = max(MIN_SUBMIT_INTERVAL_SECONDS, min(MAX_SUBMIT_INTERVAL_SECONDS, submit_interval))

        _atomic_write_text(params_path, json.dumps(params_data, indent=2))
        _atomic_write_text(job_path, json.dumps(job_data, indent=2))

        LOGGER.info(
            "Assigned job %s | baseIndex=%s | kangaroos=%s | submitInterval=%ds",
            job_id,
            job_data.get("baseIndex"),
            job_data.get("kangaroos"),
            submit_interval,
        )

        worker = await PersistentTwV3Worker.spawn(
            cfg.engine_binary,
            params_path,
            job_path,
            checkpoint_path,
            cfg.device_id,
        )
        LOGGER.info(
            "Persistent RTX GPU session active | kangaroos=%d | restored=%s | init=%.3fs",
            int(worker.ready_info["kangaroos"]),
            worker.ready_info["restored"],
            float(worker.ready_info["init_seconds"]),
        )

        already_sent = _load_journal_sent_x(journal_path, job_id)
        queue: list[dict[str, Any]] = []
        queued_x: set[str] = set()
        for dp in _load_pending_dps(pending_path, job_id):
            x_hex = str(dp.get("x", ""))
            if x_hex and x_hex not in already_sent and x_hex not in queued_x:
                queue.append(dp)
                queued_x.add(x_hex)
        if queue:
            LOGGER.info("Loaded %d unsent pending DPs from previous run", len(queue))

        started_mono = time.monotonic()
        last_submit_mono = started_mono - submit_interval  # Immediate startup ping
        last_ck_mono = started_mono
        steps_total = 0
        steps_reported = 0
        accepted_total = 0
        invalid_total = 0
        duplicate_total = 0
        submitted_batches = 0
        server_ended = False

        try:
            while not stop_event.is_set():
                if cfg.max_seconds > 0 and (time.monotonic() - started_mono) >= cfg.max_seconds:
                    LOGGER.info("Reached --max-seconds=%.1fs; flushing final DP batch and checkpoint", cfg.max_seconds)
                    break

                step_res = await worker.run_ms(DEFAULT_ROUND_MS)
                adds = int(step_res["adds"])
                gops = float(step_res["gops"])
                bad_dps = int(step_res["bad_dps"])
                reseeded = int(step_res["reseeded"])
                steps_total += adds

                if bad_dps > 0:
                    LOGGER.warning("Dropped %d DPs failing local CPU verify_dp/verify_audit!", bad_dps)

                new_dps = 0
                for dp in step_res.get("dps", []):
                    x_hex = str(dp["x"])
                    if x_hex not in already_sent and x_hex not in queued_x:
                        queue.append(dp)
                        queued_x.add(x_hex)
                        new_dps += 1

                if new_dps > 0 or submitted_batches == 0:
                    LOGGER.info(
                        "Walk %.3f Gops/s | total_steps=%s | new_dps=%d | queued=%d | reseeded=%d",
                        gops,
                        f"{steps_total:,}",
                        new_dps,
                        len(queue),
                        reseeded,
                    )

                now_mono = time.monotonic()
                should_submit = (now_mono - last_submit_mono) >= submit_interval or len(queue) >= max_batch
                if should_submit:
                    batch_dps = queue[:max_batch]
                    delta_steps = steps_total - steps_reported
                    try:
                        resp = await _submit_dp_batch(client, cfg, job_id, epoch, delta_steps, batch_dps)
                    except (httpx.HTTPError, json.JSONDecodeError, ValueError) as exc:
                        LOGGER.error(
                            "Transient POST /dp failure (%s); preserving %d queued DPs and retrying in %.0fs",
                            exc,
                            len(queue),
                            DP_RETRY_BACKOFF_SECONDS,
                        )
                        _save_pending_dps(pending_path, job_id, queue)
                        last_submit_mono = now_mono - submit_interval + DP_RETRY_BACKOFF_SECONDS
                    else:
                        submitted_batches += 1
                        last_submit_mono = now_mono
                        steps_reported = steps_total

                        del queue[: len(batch_dps)]
                        for dp in batch_dps:
                            x_hex = str(dp["x"])
                            already_sent.add(x_hex)
                            queued_x.discard(x_hex)
                        _append_journal(journal_path, job_id, batch_dps)
                        _save_pending_dps(pending_path, job_id, queue)

                        accepted_total, duplicate_total, invalid_total, status, dead_indices = (
                            _process_dp_ack(
                                resp,
                                len(batch_dps),
                                accepted_total,
                                duplicate_total,
                                invalid_total,
                            )
                        )
                        if dead_indices:
                            LOGGER.info("Reseeding %d server-reported dead kangaroos", len(dead_indices))
                            await worker.reseed(dead_indices)

                        if status in ("epoch_changed", "done", "solved"):
                            LOGGER.info("Server ended job with status=%s", status)
                            server_ended = True
                            break

                if (now_mono - last_ck_mono) >= DEFAULT_CHECKPOINT_INTERVAL_SECONDS:
                    ck_res = await worker.checkpoint()
                    last_ck_mono = now_mono
                    LOGGER.info("Saved atomic BPKC3 checkpoint (%d kangaroos)", int(ck_res["kangaroos"]))

            # Final flush before shutdown if we accumulated steps or queued DPs and job is still open.
            if not server_ended and (queue or (steps_total > steps_reported)):
                batch_dps = queue[:max_batch]
                delta_steps = steps_total - steps_reported
                try:
                    resp = await _submit_dp_batch(client, cfg, job_id, epoch, delta_steps, batch_dps)
                    del queue[: len(batch_dps)]
                    for dp in batch_dps:
                        x_hex = str(dp["x"])
                        already_sent.add(x_hex)
                        queued_x.discard(x_hex)
                    _append_journal(journal_path, job_id, batch_dps)
                    _save_pending_dps(pending_path, job_id, queue)
                    accepted_total, duplicate_total, invalid_total, _, _ = _process_dp_ack(
                        resp,
                        len(batch_dps),
                        accepted_total,
                        duplicate_total,
                        invalid_total,
                        is_final=True,
                    )
                except Exception as exc:
                    LOGGER.error("Final POST /dp flush failed (%s); preserving %d pending DPs on disk", exc, len(queue))
                    _save_pending_dps(pending_path, job_id, queue)
        finally:
            if queue:
                _save_pending_dps(pending_path, job_id, queue)
            await worker.quit()

        total_elapsed = max(1e-9, time.monotonic() - started_mono)
        LOGGER.info(
            "Session summary | puzzle=#%d | worker=%s | job=%s | elapsed=%.2fs | steps=%s (%.3f Gops/s) | accepted=%d | dup=%d | invalid=%d",
            cfg.puzzle_bits,
            cfg.worker_name,
            job_id,
            total_elapsed,
            f"{steps_total:,}",
            steps_total / total_elapsed / 1e9,
            accepted_total,
            duplicate_total,
            invalid_total,
        )
        return 0 if invalid_total == 0 else 2


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Async btcpuzzle.info tw-v3 Shared Kangaroo Pool Client (RTX 4070 PTX)",
    )
    parser.add_argument("--bits", type=int, default=DEFAULT_KANGAROO_BITS, help="Puzzle number (default: 140)")
    parser.add_argument("--device", type=int, default=0, help="CUDA device index (default: 0)")
    parser.add_argument("--api-url", default=None, help="Override POOL_API_BASE_URL")
    parser.add_argument("--worker", default=None, help="Override POOL_WORKER_NAME")
    parser.add_argument("--checkpoint-dir", default=None, help="Directory for BPKC3 checkpoints and DP journal")
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Stop cleanly after N seconds (0 = run continuously)",
    )
    parser.add_argument(
        "--submit-interval",
        type=int,
        default=None,
        help="Override DP submission interval in seconds (clamped 10..1800)",
    )
    return parser.parse_args(argv)


async def async_main(argv: list[str] | None = None) -> int:
    try:
        args = parse_args(argv)
        cfg = load_config(args)
        return await run_kangaroo_pool_worker(cfg)
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user")
        return 0
    except Exception as exc:
        LOGGER.error("Kangaroo pool client terminated with error: %s", exc)
        return 1


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    try:
        return asyncio.run(async_main())
    except KeyboardInterrupt:
        LOGGER.info("Interrupted by user")
        return 0


if __name__ == "__main__":
    sys.exit(main())
