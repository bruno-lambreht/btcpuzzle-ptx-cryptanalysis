from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import secrets
import signal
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
MAX_ERROR_BODY_CHARS = 400
EXPECTED_ALGORITHM = "tw-v3"
CHECKPOINT_MAGIC = b"BPKC3\n"

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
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


def load_config(args: argparse.Namespace) -> KangarooPoolConfig:
    load_dotenv(PROJECT_ROOT / ".env")

    api_base_url = (
        args.api_url or os.getenv("POOL_API_BASE_URL", DEFAULT_POOL_API_BASE_URL)
    ).strip().rstrip("/")
    user_token = (os.getenv("POOL_USER_TOKEN") or "").strip()
    if not user_token or user_token == "your_pool_user_token_here":
        raise ValueError("POOL_USER_TOKEN must be configured in .env for shared Kangaroo pool")

    worker_name = (args.worker or os.getenv("POOL_WORKER_NAME", DEFAULT_WORKER_NAME)).strip()
    timeout_raw = os.getenv("POOL_TIMEOUT_SECONDS", str(DEFAULT_HTTP_TIMEOUT_SECONDS))
    try:
        timeout_seconds = float(timeout_raw)
    except ValueError as exc:
        LOGGER.error("Invalid POOL_TIMEOUT_SECONDS=%r: %s", timeout_raw, exc)
        raise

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
        user_agent=os.getenv("HTTP_USER_AGENT", DEFAULT_HTTP_USER_AGENT),
        engine_binary=DEFAULT_ENGINE_BINARY,
        checkpoint_dir=checkpoint_dir,
        max_seconds=float(args.max_seconds),
        submit_interval_override=args.submit_interval,
    )


def _load_or_create_security_hash(checkpoint_dir: Path, worker_name: str) -> str:
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    sec_path = checkpoint_dir / f"{worker_name}.sechash"
    if sec_path.is_file():
        existing = sec_path.read_text(encoding="utf-8").strip()
        if len(existing) == 64:
            return existing
    raw = f"{worker_name}:{secrets.token_hex(32)}".encode("utf-8")
    digest = hashlib.sha256(raw).hexdigest()
    try:
        sec_path.write_text(digest, encoding="utf-8")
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
    try:
        for line in journal_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("job") == job_id and isinstance(item.get("x"), str):
                sent.add(item["x"])
    except (OSError, json.JSONDecodeError) as exc:
        LOGGER.warning("Failed reading DP journal %s: %s", journal_path, exc)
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
    if raw.get("jobId") != job_id:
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
    pending_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = pending_path.with_suffix(".tmp")
    payload = {"jobId": job_id, "updatedUtc": datetime.now(timezone.utc).isoformat(), "dps": dps}
    try:
        tmp_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
        tmp_path.replace(pending_path)
    except OSError as exc:
        LOGGER.error("Failed saving %d pending DPs to %s: %s", len(dps), pending_path, exc)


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
            if response.status_code >= 500 and attempt < MAX_HTTP_RETRIES:
                LOGGER.warning(
                    "Transient HTTP %d on %s %s (attempt %d/%d): %s",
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
            return response.json() if response.content else {}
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
                await asyncio.sleep(RETRY_BASE_DELAY_SECONDS * attempt)
    assert last_exc is not None
    LOGGER.error("Exhausted %d retries on %s %s: %s", MAX_HTTP_RETRIES, method, url, last_exc)
    raise last_exc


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
        )
        stdout_b, stderr_b = await proc.communicate()
    except OSError as exc:
        LOGGER.error("Failed launching tw-v3-capacity subprocess: %s", exc)
        raise
    if proc.returncode != 0:
        err_text = stderr_b.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"tw-v3-capacity failed (rc={proc.returncode}): {err_text}")
    return json.loads(stdout_b.decode("utf-8", errors="replace").strip())


class PersistentTwV3Worker:
    """Async wrapper around the persistent `kangaroo_rs tw-v3-serve` GPU subprocess."""

    def __init__(self, proc: asyncio.subprocess.Process, ready_info: dict[str, Any]) -> None:
        self._proc = proc
        self.ready_info = ready_info
        self._stderr_task = asyncio.create_task(self._drain_stderr())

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
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            LOGGER.error("Failed launching tw-v3-serve subprocess: %s", exc)
            raise
        assert proc.stdout is not None and proc.stdin is not None
        ready_line = await proc.stdout.readline()
        if not ready_line:
            stderr_rest = await proc.stderr.read() if proc.stderr is not None else b""
            await proc.wait()
            raise RuntimeError(
                f"tw-v3-serve exited before ready (rc={proc.returncode}): "
                f"{stderr_rest.decode('utf-8', errors='replace').strip()}"
            )
        ready_info = json.loads(ready_line.decode("utf-8", errors="replace").strip())
        if ready_info.get("event") != "ready":
            raise RuntimeError(f"Unexpected tw-v3-serve startup payload: {ready_info}")
        return cls(proc, ready_info)

    async def _drain_stderr(self) -> None:
        assert self._proc.stderr is not None
        while True:
            line = await self._proc.stderr.readline()
            if not line:
                break
            text = line.decode("utf-8", errors="replace").rstrip()
            if text:
                LOGGER.info("[gpu] %s", text)

    async def _send_cmd(self, payload: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        raw = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
        self._proc.stdin.write(raw)
        await self._proc.stdin.drain()
        line = await self._proc.stdout.readline()
        if not line:
            rc = await self._proc.wait()
            raise RuntimeError(f"tw-v3-serve closed stdout unexpectedly (rc={rc})")
        return json.loads(line.decode("utf-8", errors="replace").strip())

    async def run_ms(self, ms: int) -> dict[str, Any]:
        return await self._send_cmd({"cmd": "run_ms", "ms": ms})

    async def reseed(self, indices: list[int]) -> dict[str, Any]:
        return await self._send_cmd({"cmd": "reseed", "indices": indices})

    async def checkpoint(self) -> dict[str, Any]:
        return await self._send_cmd({"cmd": "checkpoint"})

    async def quit(self) -> None:
        try:
            await self._send_cmd({"cmd": "quit"})
        except Exception as exc:
            LOGGER.warning("Graceful tw-v3-serve quit returned error: %s", exc)
        await self._proc.wait()
        self._stderr_task.cancel()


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


async def run_kangaroo_pool_worker(
    cfg: KangarooPoolConfig,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            # Windows ProactorEventLoop does not support add_signal_handler; KeyboardInterrupt handled below.
            pass

    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = cfg.checkpoint_dir / f"{cfg.puzzle_bits}-{cfg.worker_name}.checkpoint"
    journal_path = cfg.checkpoint_dir / f"{cfg.puzzle_bits}-{cfg.worker_name}.journal.jsonl"
    pending_path = cfg.checkpoint_dir / f"{cfg.puzzle_bits}-{cfg.worker_name}.pending.json"
    params_path = cfg.checkpoint_dir / f"{cfg.puzzle_bits}-params.json"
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

        assert job_data is not None
        job_id = str(job_data["jobId"])
        max_batch = int(job_data.get("maxBatch", 2000))
        server_interval = int(job_data.get("submitIntervalSeconds", 120))
        submit_interval = cfg.submit_interval_override or server_interval
        submit_interval = max(MIN_SUBMIT_INTERVAL_SECONDS, min(MAX_SUBMIT_INTERVAL_SECONDS, submit_interval))

        params_path.write_text(json.dumps(params_data, indent=2), encoding="utf-8")
        job_path.write_text(json.dumps(job_data, indent=2), encoding="utf-8")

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
        queue: list[dict[str, Any]] = _load_pending_dps(pending_path, job_id)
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
                    if x_hex not in already_sent:
                        queue.append(dp)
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
                    resp = await _submit_dp_batch(client, cfg, job_id, epoch, delta_steps, batch_dps)
                    submitted_batches += 1
                    last_submit_mono = now_mono
                    steps_reported = steps_total

                    del queue[: len(batch_dps)]
                    for dp in batch_dps:
                        already_sent.add(str(dp["x"]))
                    _append_journal(journal_path, job_id, batch_dps)
                    _save_pending_dps(pending_path, job_id, queue)

                    acc = int(resp.get("accepted", 0))
                    dup = int(resp.get("duplicate", 0))
                    inv = int(resp.get("invalid", 0))
                    job_acc = int(resp.get("jobAcceptedTotal", accepted_total + acc))
                    accepted_total = max(accepted_total + acc, job_acc)
                    duplicate_total += dup
                    invalid_total += inv
                    status = str(resp.get("status", "continue"))
                    LOGGER.info(
                        "POST /dp ack | sent=%d | accepted=%d | dup=%d | invalid=%d | jobTotal=%d | status=%s | msg=%s",
                        len(batch_dps),
                        acc,
                        dup,
                        inv,
                        accepted_total,
                        status,
                        resp.get("message"),
                    )

                    dead_indices = [int(k) for k in resp.get("dead", [])]
                    if dead_indices:
                        LOGGER.info("Reseeding %d server-reported dead kangaroos", len(dead_indices))
                        await worker.reseed(dead_indices)

                    if status in ("epoch_changed", "done", "solved"):
                        LOGGER.info("Server ended job with status=%s", status)
                        break

                if (now_mono - last_ck_mono) >= DEFAULT_CHECKPOINT_INTERVAL_SECONDS:
                    ck_res = await worker.checkpoint()
                    last_ck_mono = now_mono
                    LOGGER.info("Saved atomic BPKC3 checkpoint (%d kangaroos)", int(ck_res["kangaroos"]))

            # Final flush before shutdown if we accumulated steps or queued DPs.
            if queue or (steps_total > steps_reported):
                batch_dps = queue[:max_batch]
                delta_steps = steps_total - steps_reported
                try:
                    resp = await _submit_dp_batch(client, cfg, job_id, epoch, delta_steps, batch_dps)
                    del queue[: len(batch_dps)]
                    _append_journal(journal_path, job_id, batch_dps)
                    _save_pending_dps(pending_path, job_id, queue)
                    acc = int(resp.get("accepted", 0))
                    dup = int(resp.get("duplicate", 0))
                    inv = int(resp.get("invalid", 0))
                    job_acc = int(resp.get("jobAcceptedTotal", accepted_total + acc))
                    accepted_total = max(accepted_total + acc, job_acc)
                    duplicate_total += dup
                    invalid_total += inv
                    LOGGER.info(
                        "Final POST /dp flush | sent=%d | accepted=%d | dup=%d | invalid=%d | jobTotal=%d | status=%s",
                        len(batch_dps),
                        acc,
                        dup,
                        inv,
                        accepted_total,
                        resp.get("status", "continue"),
                    )
                except Exception as exc:
                    LOGGER.error("Final POST /dp flush failed (%s); preserving %d pending DPs on disk", exc, len(queue))
                    _save_pending_dps(pending_path, job_id, queue)
        finally:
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
    return asyncio.run(async_main())


if __name__ == "__main__":
    sys.exit(main())
