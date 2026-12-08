from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
VERIFIED_DATASET_PATH = DATA_DIR / "puzzles_verified.json"
AUDIT_JSON_REPORT_PATH = REPORTS_DIR / "cryptanalysis_audit.json"
AUDIT_MD_REPORT_PATH = REPORTS_DIR / "cryptanalysis_report.md"

DEFAULT_PUZZLE_SOURCE_URL = "https://btcpuzzlesearch.com"
DEFAULT_HTTP_TIMEOUT_SECONDS = 20.0
DEFAULT_HTTP_USER_AGENT = "BTCPuzzleResearch/1.0"
PUZZLES_API_PATH = "/api/puzzles"

EXPECTED_PUZZLE_COUNT = 160
FIVE_STEP_START_BITS = 75
FIVE_STEP_STRIDE = 5


@dataclass(frozen=True)
class AppConfig:
    puzzle_source_url: str
    http_timeout_seconds: float
    http_user_agent: str


def load_config() -> AppConfig:
    load_dotenv(PROJECT_ROOT / ".env")
    puzzle_source_url = (
        os.getenv("PUZZLE_DATA_SOURCE_URL") or DEFAULT_PUZZLE_SOURCE_URL
    ).strip().rstrip("/")
    timeout_raw = (
        os.getenv("HTTP_TIMEOUT_SECONDS") or str(DEFAULT_HTTP_TIMEOUT_SECONDS)
    ).strip()
    try:
        http_timeout_seconds = float(timeout_raw)
    except ValueError as exc:
        raise ValueError(f"Invalid HTTP_TIMEOUT_SECONDS value: {timeout_raw!r}") from exc
    if not math.isfinite(http_timeout_seconds) or http_timeout_seconds <= 0.0:
        raise ValueError(
            f"HTTP_TIMEOUT_SECONDS must be finite and positive, got {http_timeout_seconds!r}"
        )
    http_user_agent = (os.getenv("HTTP_USER_AGENT") or DEFAULT_HTTP_USER_AGENT).strip()
    return AppConfig(
        puzzle_source_url=puzzle_source_url,
        http_timeout_seconds=http_timeout_seconds,
        http_user_agent=http_user_agent,
    )
