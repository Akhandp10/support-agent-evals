"""Central configuration. Everything data-dependent or tunable lives here so the
report can cite one place, and so a reviewer can override via environment."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
GOLDEN_DIR = DATA_DIR / "golden"
CACHE_FILE = DATA_DIR / "cache" / "llm_cache.jsonl"
RESULTS_DIR = ROOT / "results"

# Chosen in Task 2 (brand survey); the decision log records why.
BRAND = os.getenv("BRAND", "SpotifyCares")

GROQ_BASE_URL = "https://api.groq.com/openai/v1"
AGENT_MODEL = os.getenv("AGENT_MODEL", "openai/gpt-oss-120b")
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen/qwen3-32b")  # tentative default; to be verified against the live /models list (Task 7, pending GROQ_API_KEY)

# Escalation thresholds, tuned on the dev slice in Task 14 (never on golden).
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.6"))
RETRIEVAL_THRESHOLD = float(os.getenv("RETRIEVAL_THRESHOLD", "0.15"))
MAX_REPLY_CHARS = 280
TOP_K = 3

SEED = 42
GOLDEN_SIZE = 160
DEV_SIZE = 40
CORPUS_MAX_PAIRS = 8000  # keeps corpus.csv under 10 MB and TF-IDF fit under a few seconds


def brand_dir() -> Path:
    return PROCESSED_DIR / BRAND


def offline() -> bool:
    """True when LLM calls must be served from cache only (grader reproduction path)."""
    return os.getenv("LLM_OFFLINE", "0") == "1"
