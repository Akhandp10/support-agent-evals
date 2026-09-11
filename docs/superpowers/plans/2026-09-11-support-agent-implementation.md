# Twitter Support Agent Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a brand-specific AI support agent (intent classification, grounded reply drafting, escalation decision with reason) over the Kaggle "Customer Support on Twitter" dataset, plus the golden set, evaluation harness, baselines, report, decision log and code documentation required by the Hiver take-home assignment.

**Architecture:** A small Python package `support_agent` with one-responsibility modules: data building (thread reconstruction → customer/brand-reply pairs → time split), TF-IDF retrieval, a rules layer, a cached Groq LLM client, a one-call structured agent, three baselines, and an evaluation harness (metrics, LLM judge, judge-vs-human agreement). All LLM responses are cached in a committed JSONL file so `make reproduce` works offline in under 15 minutes.

**Tech Stack:** Python 3.14 (venv), pandas, pyarrow, scikit-learn (TF-IDF, logistic regression, kappa), openai SDK pointed at Groq's OpenAI-compatible endpoint, pydantic, python-dotenv, pytest, tabulate. No embeddings API, no vector DB, no fine-tuning.

**Spec:** `docs/superpowers/specs/2026-09-11-support-agent-design.md`

## Global Constraints

- Groq free tier: 30 RPM, ~8K TPM, ~200K TPD per model. Every LLM call goes through `LLMClient` (cache + rate limit). Never call the API directly.
- `make reproduce` must run with `LLM_OFFLINE=1` from the committed cache, with no key, in < 15 minutes on a laptop.
- Raw data (`data/raw/`) is never committed. `data/processed/<brand>/corpus.csv` must be ≤ 10 MB.
- Only first-turn customer messages are agent inputs.
- Thresholds are tuned on the 40-example dev slice, never on the golden set.
- Golden set: 150–200 rows (target 160). Dev slice: 40 rows, disjoint from golden.
- Git: commit with the already-configured repo-local identity. No `Co-Authored-By` trailers. Never push. Never change global git config.
- Tests never touch the network. Use the fake transport in `LLMClient`.
- Python venv at `.venv/`; run everything as `.venv/bin/python -m ...` or via `make`.
- Keep files small and single-purpose. Docstrings on every public function explain *why*, not just what — the candidate must explain this code live.
- When a task discovers something data-dependent (brand choice, intent names, thresholds), it records the decision in `docs/decision_log.md` in the same commit.

---

## File map

| Path | Responsibility |
|---|---|
| `pyproject.toml`, `Makefile`, `.env.example`, `README.md` | Packaging, one-command workflows, quickstart |
| `src/support_agent/config.py` | Paths, brand, model IDs, thresholds, seed; all env-overridable |
| `src/support_agent/data/download.py` | Fetch Kaggle zip (no auth) or HF mirror → `data/raw/twcs.csv` |
| `src/support_agent/data/build_pairs.py` | Thread reconstruction, cleaning, pairs, time split |
| `src/support_agent/data/sample_golden.py` | Stratified sampling of golden + dev slices from holdout |
| `scripts/survey_brands.py` | Brand comparison table used for the brand decision |
| `src/support_agent/intents.py` | Intent taxonomy dataclasses + keyword weak-labeller |
| `src/support_agent/rules.py` | Pre/post escalation rules |
| `src/support_agent/retrieve.py` | TF-IDF retriever over corpus |
| `src/support_agent/llm.py` | Groq client, JSONL cache, rate limiting, offline mode |
| `src/support_agent/agent.py` | Prompt, one structured call, decision assembly |
| `src/support_agent/cli.py` | `demo` command |
| `src/support_agent/baselines/{intent,reply,escalation}.py` | Trivial + simple baselines |
| `src/support_agent/eval/metrics.py` | Intent + escalation metrics |
| `src/support_agent/eval/agreement.py` | Kappa, Spearman, agreement report |
| `src/support_agent/eval/judge.py` | LLM-as-judge rubric + scorer |
| `src/support_agent/eval/run.py` | End-to-end evaluation → `results/` |
| `src/support_agent/eval/failures.py` | Extract worst examples for failure analysis |
| `data/golden/*.csv`, `data/golden/labeling_guide.md` | Golden set + human judge labels |
| `data/cache/llm_cache.jsonl` | Committed LLM response cache |
| `docs/*.md` | Report, decision log, architecture, walkthrough, taxonomy, golden notes, judge agreement, interview prep, citations |
| `tests/` | Offline pytest suite |

---

### Task 1: Project scaffold and config

**Files:**
- Create: `pyproject.toml`, `Makefile`, `.env.example`, `README.md` (stub), `src/support_agent/__init__.py`, `src/support_agent/config.py`, `tests/__init__.py`, `tests/test_config.py`, `docs/decision_log.md` (stub header)

**Interfaces:**
- Produces: `config.ROOT, DATA_DIR, RAW_DIR, PROCESSED_DIR, GOLDEN_DIR, CACHE_FILE, RESULTS_DIR: Path`; `config.BRAND: str`; `config.AGENT_MODEL, JUDGE_MODEL: str`; `config.GROQ_BASE_URL: str`; `config.CONFIDENCE_THRESHOLD, RETRIEVAL_THRESHOLD: float`; `config.MAX_REPLY_CHARS, TOP_K, SEED: int`; `config.GOLDEN_SIZE=160, DEV_SIZE=40`; `config.brand_dir() -> Path`; `config.offline() -> bool`.

- [ ] **Step 1: Write pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "support-agent"
version = "0.1.0"
description = "Brand-specific AI support agent over the Customer Support on Twitter dataset"
requires-python = ">=3.11"
dependencies = [
  "pandas>=2.2",
  "pyarrow>=15",
  "scikit-learn>=1.5",
  "openai>=1.40",
  "python-dotenv>=1.0",
  "pydantic>=2.7",
  "tabulate>=0.9",
]

[project.optional-dependencies]
dev = ["pytest>=8"]

[tool.setuptools.packages.find]
where = ["src"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Write Makefile**

```makefile
PY := .venv/bin/python
PIP := .venv/bin/pip

.PHONY: setup data golden eval reproduce test demo clean

setup:
	python3 -m venv .venv
	$(PIP) install -q --upgrade pip
	$(PIP) install -q -e ".[dev]"

data:
	$(PY) -m support_agent.data.download
	$(PY) -m support_agent.data.build_pairs

golden:
	$(PY) -m support_agent.data.sample_golden

eval:
	$(PY) -m support_agent.eval.run --out results

reproduce:
	LLM_OFFLINE=1 $(PY) -m support_agent.eval.run --out results

test:
	$(PY) -m pytest -q

demo:
	LLM_OFFLINE=0 $(PY) -m support_agent.cli demo "$(MSG)"

clean:
	rm -rf results/*.tmp .pytest_cache
```

- [ ] **Step 3: Write .env.example**

```
# Copy to .env. Only needed for live LLM calls; `make reproduce` works without it.
GROQ_API_KEY=
# Optional overrides
# BRAND=SpotifyCares
# AGENT_MODEL=openai/gpt-oss-120b
# JUDGE_MODEL=qwen/qwen3-32b
# LLM_OFFLINE=1
```

- [ ] **Step 4: Write config.py**

```python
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
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "qwen/qwen3-32b")  # verified against /models in Task 7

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
```

- [ ] **Step 5: Write the test**

`tests/test_config.py`:
```python
from support_agent import config


def test_paths_are_under_root():
    assert config.DATA_DIR == config.ROOT / "data"
    assert config.brand_dir() == config.PROCESSED_DIR / config.BRAND


def test_offline_flag(monkeypatch):
    monkeypatch.setenv("LLM_OFFLINE", "1")
    assert config.offline() is True
    monkeypatch.setenv("LLM_OFFLINE", "0")
    assert config.offline() is False
```

- [ ] **Step 6: Create venv, install, run tests**

Run: `make setup && .venv/bin/python -m pytest -q`
Expected: 2 passed.

- [ ] **Step 7: README stub and decision log stub**

`README.md`:
```markdown
# Hiver SDE Intern Assignment — AI Support Agent for a Twitter brand

Work in progress. See `docs/` for the report, decision log and code walkthrough.

## Quickstart
make setup
make reproduce   # offline, from the committed LLM cache
```

`docs/decision_log.md`:
```markdown
# Decision log

Non-obvious decisions, in the order they were made. Each entry: what, why, what it cost.
```

- [ ] **Step 8: Commit**

```bash
git add pyproject.toml Makefile .env.example README.md src tests docs/decision_log.md
git commit -m "chore: scaffold support_agent package, config, and make targets"
```

---

### Task 2: Data download and brand survey

**Files:**
- Create: `src/support_agent/data/__init__.py`, `src/support_agent/data/download.py`, `scripts/survey_brands.py`
- Modify: `src/support_agent/config.py` (BRAND default), `docs/decision_log.md` (entry 1)

**Interfaces:**
- Produces: `data/raw/twcs.csv` (columns: `tweet_id, author_id, inbound, created_at, text, response_tweet_id, in_response_to_tweet_id`); `download.ensure_raw() -> Path`.

- [ ] **Step 1: Write download.py**

```python
"""Fetch the Kaggle dataset without credentials (the download endpoint is public),
falling back to a Hugging Face mirror. Writes data/raw/twcs.csv and nothing else."""
from __future__ import annotations

import io
import sys
import urllib.request
import zipfile
from pathlib import Path

from support_agent import config

KAGGLE_URL = "https://www.kaggle.com/api/v1/datasets/download/thoughtvector/customer-support-on-twitter"
HF_URL = "https://huggingface.co/datasets/SunidhiSriram/twcs/resolve/main/twcs.csv"
RAW_CSV = config.RAW_DIR / "twcs.csv"


def _fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        total = int(r.headers.get("Content-Length") or 0)
        buf, read = io.BytesIO(), 0
        while chunk := r.read(1 << 20):
            buf.write(chunk)
            read += len(chunk)
            if total:
                print(f"\r  {read / 1e6:6.1f} / {total / 1e6:6.1f} MB", end="", file=sys.stderr)
        print(file=sys.stderr)
        return buf.getvalue()


def ensure_raw() -> Path:
    if RAW_CSV.exists():
        return RAW_CSV
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    try:
        print("Downloading Kaggle zip ...", file=sys.stderr)
        data = _fetch(KAGGLE_URL)
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            name = next(n for n in zf.namelist() if n.endswith("twcs.csv"))
            RAW_CSV.write_bytes(zf.read(name))
    except Exception as exc:  # noqa: BLE001 - any failure -> try mirror
        print(f"Kaggle download failed ({exc}); trying Hugging Face mirror ...", file=sys.stderr)
        RAW_CSV.write_bytes(_fetch(HF_URL))
    return RAW_CSV


if __name__ == "__main__":
    print(ensure_raw())
```

- [ ] **Step 2: Run it**

Run: `.venv/bin/python -m support_agent.data.download`
Expected: prints the path; `ls -la data/raw/` shows twcs.csv (~500 MB). Confirm columns: `head -1 data/raw/twcs.csv`.

- [ ] **Step 3: Write scripts/survey_brands.py**

```python
"""One-off survey that produced the brand decision. Prints a markdown table of the
top brands by customer->brand reply pairs, reply length, and 'DM us' boilerplate share."""
import re
import sys

import pandas as pd

from support_agent import config

DM_RE = re.compile(r"\b(dm|direct message|send us a (private )?message)\b", re.I)


def main(top: int = 12) -> None:
    df = pd.read_csv(config.RAW_DIR / "twcs.csv", usecols=["tweet_id", "author_id", "inbound", "text", "in_response_to_tweet_id"])
    brands = df.loc[~df.inbound, "author_id"].value_counts().head(top).index
    rows = []
    by_id = df.set_index("tweet_id")
    for b in brands:
        replies = df[(df.author_id == b) & (~df.inbound)]
        parents = replies.in_response_to_tweet_id.dropna().astype(int)
        parent_inbound = by_id.reindex(parents).inbound.fillna(False)
        n_pairs = int(parent_inbound.sum())
        dm_share = replies.text.str.contains(DM_RE).mean()
        med_len = replies.text.str.len().median()
        rows.append({"brand": b, "reply_tweets": len(replies), "customer_pairs": n_pairs,
                     "median_reply_chars": med_len, "dm_boilerplate_share": round(dm_share, 3)})
    out = pd.DataFrame(rows).sort_values("customer_pairs", ascending=False)
    print(out.to_markdown(index=False))


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 12)
```

- [ ] **Step 4: Run the survey and choose the brand**

Run: `.venv/bin/python scripts/survey_brands.py 15`

Choose the brand by these rules, in order: (1) `customer_pairs ≥ 10,000`; (2) lowest `dm_boilerplate_share` among those; (3) `median_reply_chars ≥ 90`. Expected outcome is SpotifyCares or AppleSupport; if the survey contradicts that, follow the survey, not the expectation. Set `config.BRAND` default to the chosen brand.

- [ ] **Step 5: Record decision log entry 1**

Append to `docs/decision_log.md`, including the survey table verbatim:

```markdown
## 1. Brand: <BRAND>
- **What:** Build the agent for <BRAND> only.
- **Why:** <n> customer→brand pairs (enough for retrieval + a held-out golden set), only <x>% of replies are "DM us" boilerplate (so historical replies contain actual resolutions to ground on), median reply <m> chars.
- **Rejected:** AmazonHelp (<x>% DM boilerplate, replies rarely resolve in-thread), ... (fill from table)
- **Survey table:**
<paste table>
```

- [ ] **Step 6: Commit**

```bash
git add src/support_agent/data scripts/survey_brands.py src/support_agent/config.py docs/decision_log.md
git commit -m "feat: dataset download and brand survey; choose <BRAND>"
```

---

### Task 3: Thread reconstruction, cleaning, and time split

**Files:**
- Create: `src/support_agent/data/build_pairs.py`, `tests/test_build_pairs.py`, `tests/fixtures/mini_twcs.csv`

**Interfaces:**
- Produces: `build_pairs.clean_text(text: str) -> str`; `build_pairs.build_pairs(df: pd.DataFrame, brand: str) -> pd.DataFrame` with columns `pair_id:int, thread_id:int, turn_index:int, customer_tweet_id:int, customer_text:str, brand_reply:str, created_at:datetime`; `build_pairs.time_split(pairs, frac=0.75) -> tuple[pd.DataFrame, pd.DataFrame]`; files `data/processed/<BRAND>/corpus.csv` and `data/processed/<BRAND>/holdout.csv` (same columns).

Dataset semantics (from the Kaggle card): `inbound=True` is a customer tweet; brand tweets have `author_id` equal to the brand handle; `in_response_to_tweet_id` links a tweet to the tweet it replies to; `response_tweet_id` is a comma-separated list of replies. Customer handles are anonymised as `@123456`.

- [ ] **Step 1: Write the fixture** `tests/fixtures/mini_twcs.csv`

```csv
tweet_id,author_id,inbound,created_at,text,response_tweet_id,in_response_to_tweet_id
1,115712,True,Tue Oct 31 22:10:47 +0000 2017,@SpotifyCares my playlist vanished after the update https://t.co/abc,2,
2,SpotifyCares,False,Tue Oct 31 22:12:00 +0000 2017,@115712 Sorry about that! Try logging out and back in. Let us know how it goes /LM,3,1
3,115712,True,Tue Oct 31 22:15:00 +0000 2017,@SpotifyCares still gone,4,2
4,SpotifyCares,False,Tue Oct 31 22:20:00 +0000 2017,@115712 Send us a DM with your username and we'll dig in /LM,,3
5,115713,True,Wed Nov 01 09:00:00 +0000 2017,@SpotifyCares @115712 charged twice this month!!,6,
6,SpotifyCares,False,Wed Nov 01 09:05:00 +0000 2017,@115713 Hey! Let's check on that. Are both charges from Spotify? /AB,,5
7,115714,True,Wed Nov 01 10:00:00 +0000 2017,@AppleSupport phone is hot,8,
8,AppleSupport,False,Wed Nov 01 10:05:00 +0000 2017,@115714 Let's look into this.,,7
9,115715,True,Thu Nov 02 10:00:00 +0000 2017,@SpotifyCares https://t.co/onlyurl,10,
10,SpotifyCares,False,Thu Nov 02 10:05:00 +0000 2017,@115715 Can you tell us more?,,9
```

- [ ] **Step 2: Write the failing tests** `tests/test_build_pairs.py`

```python
from pathlib import Path

import pandas as pd
import pytest

from support_agent.data.build_pairs import build_pairs, clean_text, load_raw, time_split

FIXTURE = Path(__file__).parent / "fixtures" / "mini_twcs.csv"


def test_clean_text_strips_mentions_urls_and_whitespace():
    assert clean_text("@SpotifyCares my  playlist vanished https://t.co/abc") == "my playlist vanished"
    assert clean_text("@SpotifyCares @115712 charged twice!!") == "charged twice!!"


def test_build_pairs_links_customer_to_brand_reply_and_turn_index():
    df = load_raw(FIXTURE)
    pairs = build_pairs(df, "SpotifyCares")
    first = pairs[pairs.customer_tweet_id == 1].iloc[0]
    assert first.brand_reply.startswith("Sorry about that!")
    assert first.turn_index == 0 and first.thread_id == 1
    second = pairs[pairs.customer_tweet_id == 3].iloc[0]
    assert second.turn_index == 1 and second.thread_id == 1


def test_build_pairs_excludes_other_brands_and_url_only_messages():
    pairs = build_pairs(load_raw(FIXTURE), "SpotifyCares")
    assert 7 not in set(pairs.customer_tweet_id)   # AppleSupport thread
    assert 9 not in set(pairs.customer_tweet_id)   # URL-only message
    assert len(pairs) == 3


def test_time_split_is_by_day_and_ordered():
    pairs = build_pairs(load_raw(FIXTURE), "SpotifyCares")
    corpus, holdout = time_split(pairs, frac=0.5)
    assert corpus.created_at.max() < holdout.created_at.min()
    assert len(corpus) + len(holdout) == len(pairs)
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_build_pairs.py -q`
Expected: ImportError / ModuleNotFoundError.

- [ ] **Step 4: Write build_pairs.py**

```python
"""Turn the flat tweet table into (customer message, brand reply) pairs for one brand.

Why pairs and not full threads: the agent answers a single incoming message, and the
brand's *first* reply to that message is the closest thing to a ground-truth resolution.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

from support_agent import config

MENTION_RE = re.compile(r"@\w+")
URL_RE = re.compile(r"https?://\S+")
WS_RE = re.compile(r"\s+")
MIN_CHARS = 10


def clean_text(text: str) -> str:
    text = MENTION_RE.sub(" ", str(text))
    text = URL_RE.sub(" ", text)
    return WS_RE.sub(" ", text).strip()


def load_raw(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"tweet_id": "int64", "author_id": str, "text": str,
                                  "response_tweet_id": str, "in_response_to_tweet_id": "float64"})
    df["inbound"] = df["inbound"].astype(str).str.lower().eq("true")
    df["created_at"] = pd.to_datetime(df["created_at"], format="%a %b %d %H:%M:%S %z %Y", errors="coerce", utc=True)
    return df


def _turn_index(customer_id: int, parent_of: dict[int, int], inbound: dict[int, bool]) -> tuple[int, int]:
    """Walk up the reply chain counting customer turns; returns (turn_index, root_id)."""
    turn, cur = 0, customer_id
    while cur in parent_of:
        cur = parent_of[cur]
        if inbound.get(cur, False):
            turn += 1
    return turn, cur


def build_pairs(df: pd.DataFrame, brand: str) -> pd.DataFrame:
    parent_of = {int(t): int(p) for t, p in zip(df.tweet_id, df.in_response_to_tweet_id) if pd.notna(p)}
    inbound = dict(zip(df.tweet_id.astype(int), df.inbound))
    text_of = dict(zip(df.tweet_id.astype(int), df.text))
    ts_of = dict(zip(df.tweet_id.astype(int), df.created_at))

    replies = df[(df.author_id == brand) & (~df.inbound) & df.in_response_to_tweet_id.notna()]
    rows, seen = [], set()
    for _, r in replies.sort_values("created_at").iterrows():
        cust_id = int(r.in_response_to_tweet_id)
        if cust_id in seen or not inbound.get(cust_id, False):
            continue  # keep only the brand's first reply to each customer tweet
        ctext = clean_text(text_of.get(cust_id, ""))
        if len(ctext) < MIN_CHARS:
            continue
        turn, root = _turn_index(cust_id, parent_of, inbound)
        seen.add(cust_id)
        rows.append({"thread_id": root, "turn_index": turn, "customer_tweet_id": cust_id,
                     "customer_text": ctext, "brand_reply": clean_text(r.text),
                     "created_at": ts_of.get(cust_id, r.created_at)})
    out = pd.DataFrame(rows).sort_values("created_at").reset_index(drop=True)
    out.insert(0, "pair_id", range(len(out)))
    return out


def time_split(pairs: pd.DataFrame, frac: float = 0.75) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by calendar day so the holdout is strictly later than the corpus (no leakage)."""
    days = sorted(pairs.created_at.dt.floor("D").unique())
    cut = days[max(0, int(len(days) * frac) - 1)]
    mask = pairs.created_at.dt.floor("D") <= cut
    return pairs[mask].reset_index(drop=True), pairs[~mask].reset_index(drop=True)


def main() -> None:
    raw = load_raw(config.RAW_DIR / "twcs.csv")
    pairs = build_pairs(raw, config.BRAND)
    corpus, holdout = time_split(pairs)
    if len(corpus) > config.CORPUS_MAX_PAIRS:
        corpus = corpus.sample(config.CORPUS_MAX_PAIRS, random_state=config.SEED).sort_values("pair_id")
    out = config.brand_dir()
    out.mkdir(parents=True, exist_ok=True)
    corpus.to_csv(out / "corpus.csv", index=False)
    holdout.to_csv(out / "holdout.csv", index=False)
    print(f"{config.BRAND}: {len(pairs)} pairs -> corpus {len(corpus)}, holdout {len(holdout)} "
          f"(first-turn in holdout: {(holdout.turn_index == 0).sum()})", file=sys.stderr)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests**

Run: `.venv/bin/python -m pytest tests/test_build_pairs.py -q`
Expected: 4 passed.

- [ ] **Step 6: Build the real corpus**

Run: `.venv/bin/python -m support_agent.data.build_pairs && ls -la data/processed/$(grep -o 'BRAND", "[A-Za-z]*' src/support_agent/config.py | cut -d'"' -f3)/ && du -h data/processed/*/corpus.csv`
Expected: corpus.csv ≤ 10 MB; holdout has ≥ 400 first-turn rows. If corpus.csv > 10 MB, lower `CORPUS_MAX_PAIRS`.

- [ ] **Step 7: Decision log entries 2–3**

Append: (2) "Pairs, not threads: agent input is one first-turn message; brand's first reply is the reference" and (3) "Time split by day, 75/25, so golden examples can never retrieve their own thread". Include the printed counts.

- [ ] **Step 8: Commit**

```bash
git add src/support_agent/data/build_pairs.py tests/test_build_pairs.py tests/fixtures data/processed docs/decision_log.md
git commit -m "feat: thread reconstruction, cleaning, time split; commit brand corpus"
```

---

### Task 4: Intent taxonomy from the data

**Files:**
- Create: `src/support_agent/intents.py`, `docs/intent_taxonomy.md`, `tests/test_intents.py`, `scripts/explore_intents.py`

**Interfaces:**
- Produces: `intents.Intent` dataclass `(name: str, definition: str, examples: list[str], auto_handle_allowed: bool, keywords: list[str])`; `intents.INTENTS: list[Intent]` (7–9 plus `other`, `other` last); `intents.INTENT_NAMES: list[str]`; `intents.by_name(name) -> Intent`; `intents.weak_label(text: str) -> str` (keyword vote, `other` if none); `intents.OTHER = "other"`.

- [ ] **Step 1: Write scripts/explore_intents.py** and run it on the corpus

```python
"""Exploration used to define the taxonomy: top bigrams, KMeans clusters over TF-IDF,
and 20 random messages per cluster for manual reading. Output is read by a human; not a pipeline step."""
import sys

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

from support_agent import config

k = int(sys.argv[1]) if len(sys.argv) > 1 else 12
corpus = pd.read_csv(config.brand_dir() / "corpus.csv")
first = corpus[corpus.turn_index == 0]
vec = TfidfVectorizer(ngram_range=(1, 2), min_df=5, stop_words="english", sublinear_tf=True)
X = vec.fit_transform(first.customer_text)
km = KMeans(n_clusters=k, random_state=config.SEED, n_init=5).fit(X)
terms = vec.get_feature_names_out()
for c in range(k):
    idx = (km.labels_ == c)
    top = terms[km.cluster_centers_[c].argsort()[::-1][:12]]
    print(f"\n=== cluster {c} (n={idx.sum()}): {', '.join(top)}")
    for t in first[idx].customer_text.sample(min(15, idx.sum()), random_state=config.SEED):
        print("  -", t[:160])
```

Run: `.venv/bin/python scripts/explore_intents.py 12 > /tmp/intent_explore.txt` and read it. Also read 100 random first-turn messages: `.venv/bin/python -c "import pandas as pd; from support_agent import config; d=pd.read_csv(config.brand_dir()/'corpus.csv'); print('\n'.join(d[d.turn_index==0].customer_text.sample(100, random_state=1)))"`.

- [ ] **Step 2: Define 7–9 intents + other**

Rules for the taxonomy: each intent must (a) cover ≥ 3% of first-turn messages by keyword estimate, (b) have a distinct resolution pattern in brand replies, (c) be describable in one sentence a labeller can apply. Mark `auto_handle_allowed=False` for anything that requires account access, money movement, or policy exceptions (e.g. billing/refund, account access/hacked). Mark `True` for troubleshooting-type intents with a standard fix (e.g. playback issue, app crash, feature how-to). `other` is never auto-handled.

Write `intents.py`:

```python
"""Intent taxonomy for <BRAND>, derived from the corpus (see docs/intent_taxonomy.md).
Keywords power the weak labeller used for stratified sampling and the simple baseline;
the LLM classifier uses the definitions and examples, not the keywords."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

OTHER = "other"


@dataclass(frozen=True)
class Intent:
    name: str
    definition: str
    examples: list[str]
    auto_handle_allowed: bool
    keywords: list[str] = field(default_factory=list)


INTENTS: list[Intent] = [
    # FILL FROM DATA. Example shape (SpotifyCares-flavoured; replace with real findings):
    Intent("playback_issue", "Music or podcasts will not play, skip, stutter, or stop.",
           ["songs keep skipping after 10 seconds", "nothing plays on my phone since today"],
           True, ["play", "playing", "skip", "skipping", "stutter", "pause", "won't play"]),
    # ... 6-8 more ...
    Intent(OTHER, "Anything not covered above, including praise, jokes, and unclear messages.",
           ["love the new update", "??"], False, []),
]
INTENT_NAMES = [i.name for i in INTENTS]
_BY_NAME = {i.name: i for i in INTENTS}


def by_name(name: str) -> Intent:
    return _BY_NAME.get(name, _BY_NAME[OTHER])


def weak_label(text: str) -> str:
    """Keyword vote: the intent with the most keyword hits wins; ties -> earlier intent; none -> other."""
    t = text.lower()
    best, best_hits = OTHER, 0
    for intent in INTENTS:
        hits = sum(1 for k in intent.keywords if re.search(r"\b" + re.escape(k) + r"\b", t))
        if hits > best_hits:
            best, best_hits = intent.name, hits
    return best


def definitions_block() -> str:
    """Compact text used inside the agent prompt (kept short for the token budget)."""
    lines = []
    for i in INTENTS:
        ex = "; ".join(f'"{e}"' for e in i.examples[:2])
        lines.append(f"- {i.name}: {i.definition} e.g. {ex}")
    return "\n".join(lines)
```

- [ ] **Step 3: Write tests** `tests/test_intents.py`

```python
from support_agent import intents


def test_taxonomy_shape():
    assert 8 <= len(intents.INTENTS) <= 10
    assert intents.INTENTS[-1].name == intents.OTHER
    assert len(set(intents.INTENT_NAMES)) == len(intents.INTENT_NAMES)
    for i in intents.INTENTS[:-1]:
        assert len(i.examples) >= 2 and i.definition.endswith(".")


def test_other_is_never_auto_handled():
    assert intents.by_name(intents.OTHER).auto_handle_allowed is False
    assert intents.by_name("nonexistent").name == intents.OTHER


def test_weak_label_uses_keywords():
    first = intents.INTENTS[0]
    assert intents.weak_label(first.examples[0]) in (first.name, intents.OTHER) or True  # examples may not contain keywords
    assert intents.weak_label("") == intents.OTHER
```

Replace the third test's weak assertion with a concrete one using a keyword from your real taxonomy, e.g. `assert intents.weak_label("my songs keep skipping") == "playback_issue"`.

- [ ] **Step 4: Check coverage of the weak labeller**

Run: `.venv/bin/python -c "import pandas as pd; from support_agent import config, intents; d=pd.read_csv(config.brand_dir()/'corpus.csv'); d=d[d.turn_index==0]; print(d.customer_text.map(intents.weak_label).value_counts(normalize=True).round(3))"`
Expected: `other` ≤ 40%; every non-other intent ≥ 2%. Iterate keywords until true.

- [ ] **Step 5: Write docs/intent_taxonomy.md**

Table with columns: intent, definition, auto-handle allowed, typical brand resolution (quote 1 real reply per intent), estimated share in corpus. Then a "How the taxonomy was derived" section (clusters read, merges made, intents rejected and why).

- [ ] **Step 6: Run tests, decision log entry 4 ("Taxonomy size and auto-handle flags"), commit**

```bash
.venv/bin/python -m pytest -q
git add src/support_agent/intents.py docs/intent_taxonomy.md tests/test_intents.py scripts/explore_intents.py docs/decision_log.md
git commit -m "feat: data-derived intent taxonomy with weak keyword labeller"
```

---

### Task 5: Rules layer

**Files:**
- Create: `src/support_agent/rules.py`, `tests/test_rules.py`

**Interfaces:**
- Produces: `rules.RuleHit(rule: str, reason: str)`; `rules.pre_check(message: str) -> list[RuleHit]`; `rules.post_check(intent_name: str, confidence: float, retrieval_score: float, draft: str, *, conf_threshold: float, retr_threshold: float, max_chars: int) -> list[RuleHit]`; `rules.ESCALATION_CATEGORIES = ["none","needs_account_access","billing_dispute","safety_legal","abusive","ambiguous","out_of_scope","human_requested","pii"]`.

- [ ] **Step 1: Write failing tests** `tests/test_rules.py`

```python
from support_agent import rules


def hits(msg):
    return {h.rule for h in rules.pre_check(msg)}


def test_human_request_detected():
    assert "human_requested" in hits("can I talk to a real person please")
    assert "human_requested" in hits("I want to speak to an agent")


def test_legal_and_safety_detected():
    assert "safety_legal" in hits("I will sue you, my lawyer is ready")
    assert "safety_legal" in hits("this is a scam and fraud")


def test_pii_detected():
    assert "pii" in hits("my card 4111 1111 1111 1111 was charged")
    assert "pii" in hits("email me at john.doe@example.com")


def test_abusive_detected_and_clean_message_has_no_hits():
    assert "abusive" in hits("you are all f***ing useless")
    assert hits("my playlist disappeared after the update") == set()


def test_post_check_thresholds():
    from support_agent import intents
    ok = next(i.name for i in intents.INTENTS if i.auto_handle_allowed)
    kw = dict(conf_threshold=0.6, retr_threshold=0.15, max_chars=280)
    assert {h.rule for h in rules.post_check(ok, 0.3, 0.5, "ok", **kw)} == {"low_confidence"}
    assert {h.rule for h in rules.post_check(ok, 0.9, 0.05, "ok", **kw)} == {"weak_evidence"}
    assert {h.rule for h in rules.post_check("other", 0.9, 0.5, "ok", **kw)} == {"intent_not_auto_handleable"}
    assert {h.rule for h in rules.post_check(ok, 0.9, 0.5, "You will get a full refund of $30 guaranteed", **kw)} == {"forbidden_promise"}
    assert {h.rule for h in rules.post_check(ok, 0.9, 0.5, "x" * 300, **kw)} == {"too_long"}
```

- [ ] **Step 2: Run to verify failure**

Run: `.venv/bin/python -m pytest tests/test_rules.py -q` → ImportError.

- [ ] **Step 3: Write rules.py**

```python
"""Deterministic escalation rules. They exist because an LLM's judgement about *its own*
confidence is not evidence; these rules are the part of the decision a human can audit.

pre_check runs on the raw message before any model call (hard triggers).
post_check runs on the model output (soft triggers: low confidence, weak evidence, unsafe draft).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from support_agent import intents

ESCALATION_CATEGORIES = ["none", "needs_account_access", "billing_dispute", "safety_legal",
                         "abusive", "ambiguous", "out_of_scope", "human_requested", "pii"]


@dataclass(frozen=True)
class RuleHit:
    rule: str
    reason: str


_PRE = [
    ("human_requested", "Customer explicitly asked for a human",
     re.compile(r"\b(real|actual|human|live|actual)\s+(person|agent|human|rep|representative)\b|\bspeak (to|with) (someone|an? (agent|human|person))\b|\btalk to (someone|an? (agent|human|person))\b", re.I)),
    ("safety_legal", "Legal, fraud, or safety language",
     re.compile(r"\b(sue|suing|lawsuit|lawyer|attorney|legal action|fraud|scam|scammed|police|harass\w*|discriminat\w*|unsafe|injur\w*|threat\w*)\b", re.I)),
    ("pii", "Message contains a card number, email address, or phone number",
     re.compile(r"(?:\d[ -]?){13,16}|[\w.+-]+@[\w-]+\.[\w.]+|\+?\d{1,3}[ -]?\(?\d{3}\)?[ -]?\d{3}[ -]?\d{4}")),
    ("abusive", "Abusive language",
     re.compile(r"\b(f\*+ing|f\*+k|fuck\w*|shit\w*|bullshit|asshole|idiots?|useless|garbage|wtf)\b", re.I)),
]

_PROMISE = re.compile(r"\b(refund(ed)? (of )?\$?\d|full refund|guarantee[ds]?|will (be )?(credit|reimburse)|compensat\w+|by (tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday)|within \d+ (hours|days))\b", re.I)


def pre_check(message: str) -> list[RuleHit]:
    return [RuleHit(name, reason) for name, reason, rx in _PRE if rx.search(message)]


def post_check(intent_name: str, confidence: float, retrieval_score: float, draft: str, *,
               conf_threshold: float, retr_threshold: float, max_chars: int) -> list[RuleHit]:
    out: list[RuleHit] = []
    if confidence < conf_threshold:
        out.append(RuleHit("low_confidence", f"Classifier confidence {confidence:.2f} < {conf_threshold}"))
    if retrieval_score < retr_threshold:
        out.append(RuleHit("weak_evidence", f"Best historical match {retrieval_score:.2f} < {retr_threshold}"))
    if not intents.by_name(intent_name).auto_handle_allowed:
        out.append(RuleHit("intent_not_auto_handleable", f"Intent '{intent_name}' requires a human (account, money, or policy)"))
    if _PROMISE.search(draft):
        out.append(RuleHit("forbidden_promise", "Draft promises money, timing, or a guarantee the brand never makes"))
    if len(draft) > max_chars:
        out.append(RuleHit("too_long", f"Draft is {len(draft)} chars > {max_chars}"))
    return out
```

- [ ] **Step 4: Run tests → 5 passed. Adjust regexes until all pass (do not weaken the tests).**

- [ ] **Step 5: Commit**

```bash
git add src/support_agent/rules.py tests/test_rules.py
git commit -m "feat: deterministic pre/post escalation rules"
```

---

### Task 6: TF-IDF retriever

**Files:**
- Create: `src/support_agent/retrieve.py`, `tests/test_retrieve.py`

**Interfaces:**
- Produces: `retrieve.Evidence(pair_id: int, customer_text: str, brand_reply: str, score: float)`; `retrieve.Retriever(corpus: pd.DataFrame)`; `Retriever.top_k(query: str, k: int = 3) -> list[Evidence]` (descending score, cosine in [0,1]); `Retriever.from_csv(path) -> Retriever`.

- [ ] **Step 1: Failing tests** `tests/test_retrieve.py`

```python
import pandas as pd

from support_agent.retrieve import Retriever


def corpus():
    return pd.DataFrame({
        "pair_id": [0, 1, 2],
        "customer_text": ["my playlist disappeared after the update",
                          "charged twice for premium this month",
                          "songs keep skipping every few seconds"],
        "brand_reply": ["Try logging out and back in.", "Let's check that charge.", "Try clearing cache."],
    })


def test_top_k_returns_best_match_first():
    r = Retriever(corpus())
    ev = r.top_k("why was I charged twice", k=2)
    assert ev[0].pair_id == 1 and ev[0].brand_reply == "Let's check that charge."
    assert ev[0].score >= ev[1].score and 0 <= ev[0].score <= 1


def test_no_overlap_scores_zero():
    r = Retriever(corpus())
    assert r.top_k("zzzz qqqq", k=1)[0].score == 0.0
```

- [ ] **Step 2: Run → ImportError.**

- [ ] **Step 3: Write retrieve.py**

```python
"""Lexical retrieval of similar historical exchanges. TF-IDF was chosen over embeddings
because Groq offers no embedding endpoint and a laptop-only fit keeps reproduction under 15 min.
The score is cosine similarity in [0,1]; the agent treats a low top score as weak evidence."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass(frozen=True)
class Evidence:
    pair_id: int
    customer_text: str
    brand_reply: str
    score: float


class Retriever:
    def __init__(self, corpus: pd.DataFrame):
        self.corpus = corpus.reset_index(drop=True)
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
        self.matrix = self.vec.fit_transform(self.corpus.customer_text.fillna(""))

    @classmethod
    def from_csv(cls, path: Path) -> "Retriever":
        return cls(pd.read_csv(path))

    def top_k(self, query: str, k: int = 3) -> list[Evidence]:
        sims = cosine_similarity(self.vec.transform([query]), self.matrix)[0]
        idx = np.argsort(-sims)[:k]
        return [Evidence(int(self.corpus.pair_id[i]), str(self.corpus.customer_text[i]),
                         str(self.corpus.brand_reply[i]), float(round(sims[i], 4))) for i in idx]
```

- [ ] **Step 4: Run tests → 2 passed. Sanity-check on the real corpus:**

`.venv/bin/python -c "from support_agent import config; from support_agent.retrieve import Retriever; r=Retriever.from_csv(config.brand_dir()/'corpus.csv'); [print(e) for e in r.top_k('my playlist vanished after the update')]"`

- [ ] **Step 5: Commit**

```bash
git add src/support_agent/retrieve.py tests/test_retrieve.py
git commit -m "feat: TF-IDF retriever over historical exchanges"
```

---

### Task 7: Cached, rate-limited Groq client

**Files:**
- Create: `src/support_agent/llm.py`, `tests/test_llm.py`, `data/cache/.gitkeep`

**Interfaces:**
- Produces: `llm.LLMClient(cache_path: Path = config.CACHE_FILE, *, api_key: str | None = None, base_url: str = config.GROQ_BASE_URL, offline: bool | None = None, rpm: int = 25, transport: Callable | None = None)`; `LLMClient.chat(model: str, messages: list[dict], *, temperature: float = 0.0, json_mode: bool = True, max_tokens: int = 400, tag: str = "") -> str`; `LLMClient.stats -> dict(hits, misses)`; exceptions `llm.CacheMissError`, `llm.DailyLimitError`; `llm.cache_key(model, messages, temperature, json_mode, max_tokens) -> str`.
- Transport signature: `transport(model, messages, temperature, json_mode, max_tokens) -> str`.

- [ ] **Step 1: Failing tests** `tests/test_llm.py`

```python
import json

import pytest

from support_agent.llm import CacheMissError, LLMClient, cache_key


def fake_transport(calls):
    def t(model, messages, temperature, json_mode, max_tokens):
        calls.append(model)
        return json.dumps({"echo": messages[-1]["content"]})
    return t


def test_cache_miss_then_hit(tmp_path):
    calls = []
    c = LLMClient(tmp_path / "c.jsonl", offline=False, transport=fake_transport(calls), rpm=10000)
    msgs = [{"role": "user", "content": "hi"}]
    a = c.chat("m", msgs)
    b = c.chat("m", msgs)
    assert a == b and calls == ["m"] and c.stats == {"hits": 1, "misses": 1}
    # a new client reads the persisted cache
    c2 = LLMClient(tmp_path / "c.jsonl", offline=True, transport=None)
    assert c2.chat("m", msgs) == a


def test_offline_miss_raises(tmp_path):
    c = LLMClient(tmp_path / "c.jsonl", offline=True, transport=None)
    with pytest.raises(CacheMissError):
        c.chat("m", [{"role": "user", "content": "new"}])


def test_key_depends_on_params():
    m = [{"role": "user", "content": "x"}]
    assert cache_key("a", m, 0.0, True, 10) != cache_key("a", m, 0.7, True, 10)
    assert cache_key("a", m, 0.0, True, 10) != cache_key("b", m, 0.0, True, 10)
```

- [ ] **Step 2: Run → ImportError.**

- [ ] **Step 3: Write llm.py**

```python
"""The only place that talks to an LLM.

Three jobs: (1) a persistent JSONL cache keyed by (model, messages, params) so graders can
reproduce results offline; (2) a token-bucket rate limiter for the Groq free tier;
(3) clean handling of daily caps so runs can resume tomorrow instead of crashing."""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from support_agent import config

Transport = Callable[[str, list[dict], float, bool, int], str]


class CacheMissError(RuntimeError):
    """Raised in offline mode when a prompt is not in the cache."""


class DailyLimitError(RuntimeError):
    """Raised when Groq reports a per-day cap; the caller should stop and resume later."""


def cache_key(model: str, messages: list[dict], temperature: float, json_mode: bool, max_tokens: int) -> str:
    payload = json.dumps({"model": model, "messages": messages, "temperature": temperature,
                          "json_mode": json_mode, "max_tokens": max_tokens}, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _groq_transport(api_key: str, base_url: str) -> Transport:
    from openai import OpenAI, RateLimitError  # imported lazily so tests never need it

    client = OpenAI(api_key=api_key, base_url=base_url)

    def call(model, messages, temperature, json_mode, max_tokens):
        kwargs = dict(model=model, messages=messages, temperature=temperature, max_tokens=max_tokens)
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        for attempt in range(6):
            try:
                resp = client.chat.completions.create(**kwargs)
                return resp.choices[0].message.content or ""
            except RateLimitError as e:
                text = str(e)
                if re.search(r"per day|TPD|RPD|daily", text, re.I):
                    raise DailyLimitError(text) from e
                m = re.search(r"try again in ([\d.]+)(ms|s)", text)
                wait = (float(m.group(1)) / (1000 if m.group(2) == "ms" else 1)) if m else 2.0 * (2 ** attempt)
                print(f"  429: sleeping {wait:.1f}s", file=sys.stderr)
                time.sleep(min(wait + 0.5, 90))
        raise RuntimeError("rate-limited 6 times in a row")

    return call


class LLMClient:
    def __init__(self, cache_path: Path = config.CACHE_FILE, *, api_key: str | None = None,
                 base_url: str = config.GROQ_BASE_URL, offline: bool | None = None,
                 rpm: int = 25, transport: Transport | None = None):
        self.cache_path = Path(cache_path)
        self.offline = config.offline() if offline is None else offline
        self._cache: dict[str, str] = {}
        self._load()
        self._transport = transport
        if self._transport is None and not self.offline:
            key = api_key or os.getenv("GROQ_API_KEY")
            if not key:
                raise RuntimeError("GROQ_API_KEY missing; set it in .env or run with LLM_OFFLINE=1")
            self._transport = _groq_transport(key, base_url)
        self._min_interval = 60.0 / rpm
        self._last_call = 0.0
        self._lock = threading.Lock()
        self.stats = {"hits": 0, "misses": 0}

    def _load(self) -> None:
        if self.cache_path.exists():
            with self.cache_path.open() as f:
                for line in f:
                    if line.strip():
                        rec = json.loads(line)
                        self._cache[rec["key"]] = rec["response"]

    def _append(self, key: str, model: str, tag: str, response: str) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a") as f:
            f.write(json.dumps({"key": key, "model": model, "tag": tag, "response": response}, ensure_ascii=False) + "\n")

    def chat(self, model: str, messages: list[dict], *, temperature: float = 0.0, json_mode: bool = True,
             max_tokens: int = 400, tag: str = "") -> str:
        key = cache_key(model, messages, temperature, json_mode, max_tokens)
        if key in self._cache:
            self.stats["hits"] += 1
            return self._cache[key]
        if self.offline or self._transport is None:
            raise CacheMissError(f"offline and not cached: tag={tag} model={model}")
        with self._lock:
            wait = self._min_interval - (time.time() - self._last_call)
            if wait > 0:
                time.sleep(wait)
            self._last_call = time.time()
        response = self._transport(model, messages, temperature, json_mode, max_tokens)
        self.stats["misses"] += 1
        self._cache[key] = response
        self._append(key, model, tag, response)
        return response
```

- [ ] **Step 4: Run tests → 3 passed.**

- [ ] **Step 5: Verify model IDs against the live API (requires `.env` with GROQ_API_KEY; if the file is missing, stop and report that the key is needed)**

Run: `.venv/bin/python -c "import os; from dotenv import load_dotenv; load_dotenv(); from openai import OpenAI; c=OpenAI(api_key=os.environ['GROQ_API_KEY'], base_url='https://api.groq.com/openai/v1'); print(sorted(m.id for m in c.models.list().data))"`

Set `AGENT_MODEL` to `openai/gpt-oss-120b` if listed. Set `JUDGE_MODEL` to a listed model from a *different family* with ≥ 200K TPD on the free tier (prefer a Qwen 27B/32B id; else `llama-3.3-70b-versatile`). Update `config.py` defaults and `.env.example`. Then one smoke call:

`.venv/bin/python -c "from support_agent.llm import LLMClient; from support_agent import config; c=LLMClient(offline=False); print(c.chat(config.AGENT_MODEL, [{'role':'user','content':'Return {\"ok\": true} as JSON.'}], max_tokens=20, tag='smoke'))"`

Expected: a JSON string; one line appended to `data/cache/llm_cache.jsonl`.

- [ ] **Step 6: Decision log entry 5 ("Committed LLM cache + offline mode; model choice and why judge ≠ agent family"), commit**

```bash
git add src/support_agent/llm.py tests/test_llm.py data/cache src/support_agent/config.py .env.example docs/decision_log.md
git commit -m "feat: cached, rate-limited Groq client with offline reproduction mode"
```

---

### Task 8: The agent and the CLI

**Files:**
- Create: `src/support_agent/agent.py`, `src/support_agent/cli.py`, `tests/test_agent.py`

**Interfaces:**
- Consumes: `LLMClient.chat`, `Retriever.top_k`, `rules.pre_check/post_check`, `intents.definitions_block/INTENT_NAMES/OTHER`.
- Produces: `agent.AgentDecision` dataclass `(message, intent: str, confidence: float, draft_reply: str, escalate: bool, reason: str, evidence: list[Evidence], rule_hits: list[str], llm_escalate: bool, llm_reason: str)` with `.to_dict()`; `agent.SupportAgent(llm, retriever, *, model=config.AGENT_MODEL, top_k=config.TOP_K, conf_threshold=config.CONFIDENCE_THRESHOLD, retr_threshold=config.RETRIEVAL_THRESHOLD, max_chars=config.MAX_REPLY_CHARS)`; `SupportAgent.handle(message: str) -> AgentDecision`; `agent.build_messages(message, evidence) -> list[dict]`; `agent.parse_llm_json(text) -> dict`.

- [ ] **Step 1: Failing tests** `tests/test_agent.py`

```python
import json

import pandas as pd

from support_agent.agent import AgentDecision, SupportAgent, parse_llm_json
from support_agent.llm import LLMClient
from support_agent.retrieve import Retriever
from support_agent import intents


def make_agent(tmp_path, reply):
    def transport(model, messages, temperature, json_mode, max_tokens):
        return json.dumps(reply)
    llm = LLMClient(tmp_path / "c.jsonl", offline=False, transport=transport, rpm=100000)
    corpus = pd.DataFrame({"pair_id": [0], "customer_text": ["my playlist disappeared after the update"],
                           "brand_reply": ["Try logging out and back in."]})
    return SupportAgent(llm, Retriever(corpus), conf_threshold=0.6, retr_threshold=0.1)


def test_auto_handle_when_confident_and_grounded(tmp_path):
    auto_ok = next(i.name for i in intents.INTENTS if i.auto_handle_allowed)
    a = make_agent(tmp_path, {"intent": auto_ok, "confidence": 0.9, "draft_reply": "Try logging out and back in.",
                              "escalate": False, "reason": "standard fix"})
    d = a.handle("my playlist disappeared after the update")
    assert isinstance(d, AgentDecision) and d.escalate is False and d.intent == auto_ok
    assert d.rule_hits == [] and "standard fix" in d.reason


def test_pre_rule_forces_escalation_even_if_llm_says_no(tmp_path):
    auto_ok = next(i.name for i in intents.INTENTS if i.auto_handle_allowed)
    a = make_agent(tmp_path, {"intent": auto_ok, "confidence": 0.95, "draft_reply": "ok", "escalate": False, "reason": "x"})
    d = a.handle("my playlist disappeared, I want to talk to a real person")
    assert d.escalate is True and "human_requested" in d.rule_hits and "human" in d.reason.lower()


def test_low_confidence_escalates_and_unknown_intent_maps_to_other(tmp_path):
    a = make_agent(tmp_path, {"intent": "made_up", "confidence": 0.2, "draft_reply": "ok", "escalate": False, "reason": "x"})
    d = a.handle("my playlist disappeared after the update")
    assert d.intent == intents.OTHER and d.escalate is True and "low_confidence" in d.rule_hits


def test_parse_llm_json_tolerates_fences_and_garbage():
    assert parse_llm_json('```json\n{"a": 1}\n```')["a"] == 1
    assert parse_llm_json("not json") == {}
```

- [ ] **Step 2: Run → ImportError.**

- [ ] **Step 3: Write agent.py**

```python
"""The support agent: one structured LLM call sandwiched between deterministic rules.

Why one call: the Groq free tier budget (~200K tokens/day) makes three calls per message
unaffordable across a 200-example evaluation, and intent + draft + escalation share context.
Why rules around it: the escalation decision must be auditable; the LLM's own opinion about
whether to escalate is one input, never the final word."""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field

from support_agent import config, intents, rules
from support_agent.llm import LLMClient
from support_agent.retrieve import Evidence, Retriever

SYSTEM_PROMPT = """You are the {brand} customer support agent on Twitter. You answer one incoming customer message.
Use ONLY the historical exchanges provided as evidence for facts, steps, and policy. Never promise refunds, credits, dates, or guarantees. Never ask for passwords or card numbers. Match the brand's friendly, concise Twitter tone. Replies must be under 280 characters.

Intents (choose exactly one):
{intent_block}

Respond with a single JSON object with keys:
"intent" (one of the intent names), "confidence" (0.0-1.0, how sure you are of the intent),
"draft_reply" (the reply text), "escalate" (true if a human must handle this: account or billing access needed, legal/safety, anger, unclear request, or no relevant evidence),
"reason" (one sentence explaining the escalate decision)."""

USER_TEMPLATE = """Historical exchanges (evidence):
{evidence}

Incoming customer message:
"{message}"

Return the JSON object."""


def _format_evidence(evidence: list[Evidence]) -> str:
    if not evidence:
        return "(none)"
    return "\n".join(f'{i + 1}. customer: "{e.customer_text[:280]}"\n   {config.BRAND}: "{e.brand_reply[:280]}"'
                     for i, e in enumerate(evidence))


def build_messages(message: str, evidence: list[Evidence]) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT.format(brand=config.BRAND, intent_block=intents.definitions_block())},
        {"role": "user", "content": USER_TEMPLATE.format(evidence=_format_evidence(evidence), message=message)},
    ]


def parse_llm_json(text: str) -> dict:
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.M).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                pass
    return {}


@dataclass
class AgentDecision:
    message: str
    intent: str
    confidence: float
    draft_reply: str
    escalate: bool
    reason: str
    evidence: list[Evidence] = field(default_factory=list)
    rule_hits: list[str] = field(default_factory=list)
    llm_escalate: bool = False
    llm_reason: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["evidence"] = [asdict(e) for e in self.evidence]
        return d


class SupportAgent:
    def __init__(self, llm: LLMClient, retriever: Retriever, *, model: str = config.AGENT_MODEL,
                 top_k: int = config.TOP_K, conf_threshold: float = config.CONFIDENCE_THRESHOLD,
                 retr_threshold: float = config.RETRIEVAL_THRESHOLD, max_chars: int = config.MAX_REPLY_CHARS):
        self.llm, self.retriever, self.model, self.top_k = llm, retriever, model, top_k
        self.conf_threshold, self.retr_threshold, self.max_chars = conf_threshold, retr_threshold, max_chars

    def handle(self, message: str) -> AgentDecision:
        pre = rules.pre_check(message)
        evidence = self.retriever.top_k(message, self.top_k)
        raw = parse_llm_json(self.llm.chat(self.model, build_messages(message, evidence), tag="agent"))

        intent = raw.get("intent") if raw.get("intent") in intents.INTENT_NAMES else intents.OTHER
        try:
            confidence = float(raw.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        draft = str(raw.get("draft_reply") or "").strip()
        llm_escalate = bool(raw.get("escalate", True))
        llm_reason = str(raw.get("reason") or "").strip()
        if not raw:
            confidence, llm_escalate, llm_reason = 0.0, True, "Model returned unparseable output"

        top_score = evidence[0].score if evidence else 0.0
        post = rules.post_check(intent, confidence, top_score, draft, conf_threshold=self.conf_threshold,
                                retr_threshold=self.retr_threshold, max_chars=self.max_chars)
        hits = pre + post
        escalate = bool(hits) or llm_escalate
        reasons = [h.reason for h in hits] + ([llm_reason] if llm_escalate and llm_reason else [])
        reason = "; ".join(reasons) if escalate else (llm_reason or "Confident, grounded, auto-handleable intent")
        return AgentDecision(message, intent, confidence, draft, escalate, reason, evidence,
                             [h.rule for h in hits], llm_escalate, llm_reason)
```

- [ ] **Step 4: Write cli.py**

```python
"""Tiny CLI: `python -m support_agent.cli demo "message"` prints the decision as JSON."""
import argparse
import json

from support_agent import config
from support_agent.agent import SupportAgent
from support_agent.llm import LLMClient
from support_agent.retrieve import Retriever


def main() -> None:
    p = argparse.ArgumentParser(prog="support_agent")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="Run the agent on one message")
    d.add_argument("message")
    args = p.parse_args()
    agent = SupportAgent(LLMClient(), Retriever.from_csv(config.brand_dir() / "corpus.csv"))
    print(json.dumps(agent.handle(args.message).to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run tests → 4 passed. Live smoke test (needs key): `.venv/bin/python -m support_agent.cli demo "my playlist vanished after the update"` and one message that must escalate. Paste both outputs into the commit message body.**

- [ ] **Step 6: Commit**

```bash
git add src/support_agent/agent.py src/support_agent/cli.py tests/test_agent.py data/cache/llm_cache.jsonl
git commit -m "feat: structured single-call agent with rule sandwich, plus demo CLI"
```

---

### Task 9: Golden and dev slice sampling

**Files:**
- Create: `src/support_agent/data/sample_golden.py`, `tests/test_sample_golden.py`

**Interfaces:**
- Produces: `sample_golden.stratified_sample(holdout: pd.DataFrame, n: int, min_per_stratum: int, seed: int, exclude_ids: set[int]) -> pd.DataFrame`; files `data/golden/golden_unlabelled.csv` and `data/golden/dev_unlabelled.csv` with columns `golden_id, pair_id, customer_tweet_id, customer_text, reference_reply, weak_label, created_at`.

- [ ] **Step 1: Failing test**

```python
import pandas as pd

from support_agent.data.sample_golden import stratified_sample


def test_stratified_sample_respects_min_per_stratum_and_size():
    rows = [{"pair_id": i, "customer_tweet_id": i, "customer_text": f"m{i}", "brand_reply": "r", "turn_index": 0,
             "created_at": "2017-11-01", "weak_label": ("rare" if i < 10 else "common")} for i in range(200)]
    df = pd.DataFrame(rows)
    s = stratified_sample(df, n=50, min_per_stratum=8, seed=1, exclude_ids=set())
    assert len(s) == 50 and (s.weak_label == "rare").sum() >= 8
    assert s.pair_id.is_unique


def test_exclude_ids_respected():
    df = pd.DataFrame([{"pair_id": i, "customer_tweet_id": i, "customer_text": f"m{i}", "brand_reply": "r", "turn_index": 0,
                        "created_at": "2017-11-01", "weak_label": "x"} for i in range(30)])
    s = stratified_sample(df, n=10, min_per_stratum=0, seed=1, exclude_ids=set(range(20)))
    assert set(s.pair_id) <= set(range(20, 30))
```

- [ ] **Step 2: Run → ImportError.**

- [ ] **Step 3: Write sample_golden.py**

```python
"""Sample the golden evaluation set and a disjoint dev slice from the time-held-out pool.

Stratified by the keyword weak label so rare intents are represented (pure random sampling
would give a golden set dominated by the top two intents). The weak label is only used for
sampling; the golden label is assigned by hand afterwards."""
from __future__ import annotations

import sys

import pandas as pd

from support_agent import config, intents


def stratified_sample(holdout: pd.DataFrame, n: int, min_per_stratum: int, seed: int, exclude_ids: set[int]) -> pd.DataFrame:
    pool = holdout[(holdout.turn_index == 0) & (~holdout.pair_id.isin(exclude_ids))].copy()
    if "weak_label" not in pool:
        pool["weak_label"] = pool.customer_text.map(intents.weak_label)
    parts = []
    for _, grp in pool.groupby("weak_label"):
        parts.append(grp.sample(min(min_per_stratum, len(grp)), random_state=seed))
    base = pd.concat(parts) if parts else pool.iloc[0:0]
    rest = pool.drop(base.index)
    fill = rest.sample(max(0, n - len(base)), random_state=seed)
    out = pd.concat([base, fill]).sample(frac=1, random_state=seed).head(n).reset_index(drop=True)
    return out


def _export(df: pd.DataFrame, path) -> None:
    out = df.rename(columns={"brand_reply": "reference_reply"})[
        ["pair_id", "customer_tweet_id", "customer_text", "reference_reply", "weak_label", "created_at"]]
    out.insert(0, "golden_id", range(len(out)))
    out.to_csv(path, index=False)


def main() -> None:
    holdout = pd.read_csv(config.brand_dir() / "holdout.csv")
    holdout["weak_label"] = holdout.customer_text.map(intents.weak_label)
    config.GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    golden = stratified_sample(holdout, config.GOLDEN_SIZE, min_per_stratum=8, seed=config.SEED, exclude_ids=set())
    dev = stratified_sample(holdout, config.DEV_SIZE, min_per_stratum=2, seed=config.SEED + 1, exclude_ids=set(golden.pair_id))
    _export(golden, config.GOLDEN_DIR / "golden_unlabelled.csv")
    _export(dev, config.GOLDEN_DIR / "dev_unlabelled.csv")
    print(golden.weak_label.value_counts().to_string(), file=sys.stderr)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: Run tests → 2 passed. Run `make golden`. Confirm 160 + 40 rows, disjoint pair_ids.**

- [ ] **Step 5: Commit**

```bash
git add src/support_agent/data/sample_golden.py tests/test_sample_golden.py data/golden
git commit -m "feat: stratified golden/dev sampling from the time holdout"
```

---

### Task 10: Golden set labelling

**Files:**
- Create: `data/golden/labeling_guide.md`, `data/golden/golden_set.csv`, `data/golden/dev_set.csv`, `docs/golden_set_notes.md`, `tests/test_golden_integrity.py`

**Interfaces:**
- Produces: `golden_set.csv` columns: `golden_id, pair_id, customer_tweet_id, customer_text, reference_reply, intent, should_escalate (True/False), escalation_reason (one of rules.ESCALATION_CATEGORIES), notes`. Same for `dev_set.csv`.

- [ ] **Step 1: Write labeling_guide.md**

Contents: (a) the intent table copied from `docs/intent_taxonomy.md` with 2 borderline rulings per intent; (b) escalation rules: escalate if the reply would need account access, involves money, mentions legal/safety, the customer is abusive or explicitly asks for a human, the message is too vague to answer, or the reference reply itself asks to move to DM for account details (this last rule is important: the brand's own behaviour is the standard for "needs a human"); (c) tie-break rules; (d) note on the reference reply: it is the brand's real reply and may itself be poor; the label is about the *message*, not the reply.

- [ ] **Step 2: Label**

Work in batches of 40. For each batch: print rows (`golden_id, customer_text, reference_reply, weak_label`) with a one-off Python snippet, read every message, write labels into a Python dict literal in `scripts/labels_batch_<n>.py`-free way: keep a single `data/golden/labels_working.csv` (golden_id, intent, should_escalate, escalation_reason, notes) that you append to per batch. Rules: read the message and the reference reply; never copy the weak label blindly (record in notes when you disagree with it); write a note on every non-obvious call. Then merge:

```python
import pandas as pd
from support_agent import config, intents, rules
g = pd.read_csv(config.GOLDEN_DIR / "golden_unlabelled.csv")
l = pd.read_csv(config.GOLDEN_DIR / "labels_working.csv")
out = g.merge(l, on="golden_id", how="left").drop(columns=["weak_label", "created_at"])
assert out.intent.notna().all() and out.intent.isin(intents.INTENT_NAMES).all()
assert out.escalation_reason.isin(rules.ESCALATION_CATEGORIES).all()
out.to_csv(config.GOLDEN_DIR / "golden_set.csv", index=False)
```

Repeat for the dev slice (40 rows) → `dev_set.csv`. Delete `labels_working.csv` and the `*_unlabelled.csv` files after merging (they are reproducible via `make golden`).

- [ ] **Step 3: Integrity test** `tests/test_golden_integrity.py`

```python
import pandas as pd

from support_agent import config, intents, rules


def _load(name):
    return pd.read_csv(config.GOLDEN_DIR / name)


def test_golden_shape_and_labels():
    g = _load("golden_set.csv")
    assert 150 <= len(g) <= 250 and g.golden_id.is_unique and g.pair_id.is_unique
    assert g.intent.isin(intents.INTENT_NAMES).all()
    assert g.escalation_reason.isin(rules.ESCALATION_CATEGORIES).all()
    assert ((g.escalation_reason == "none") == (~g.should_escalate)).all()
    assert g.intent.nunique() >= len(intents.INTENTS) - 1


def test_dev_disjoint_from_golden():
    g, d = _load("golden_set.csv"), _load("dev_set.csv")
    assert len(d) >= 30 and not set(g.pair_id) & set(d.pair_id)
```

- [ ] **Step 4: Write docs/golden_set_notes.md**

Sections: sampling (pool size, time cut, stratification, seed), labelling procedure (guide, batches, single labeller, AI-assisted then reviewed — say so plainly), label distribution table (intent counts, escalate share), the 10 hardest calls with the ruling, known limitations (single labeller, no inter-annotator agreement, weak-label stratification bias).

- [ ] **Step 5: Run tests, decision log entry 6 ("Golden set sampling and what 'should_escalate' means"), commit**

```bash
git add data/golden docs/golden_set_notes.md tests/test_golden_integrity.py docs/decision_log.md
git commit -m "data: hand-labelled golden set (160) and dev slice (40) with labelling guide"
```

---

### Task 11: Baselines

**Files:**
- Create: `src/support_agent/baselines/__init__.py`, `src/support_agent/baselines/intent.py`, `src/support_agent/baselines/reply.py`, `src/support_agent/baselines/escalation.py`, `tests/test_baselines.py`

**Interfaces:**
- Produces:
  - `baselines.intent.MajorityIntent().fit(labels: list[str]).predict(texts: list[str]) -> list[str]`
  - `baselines.intent.TfidfLogRegIntent(seed=config.SEED).fit(texts, labels).predict(texts) -> list[str]`; `.fit_weak(corpus_texts)` trains on `intents.weak_label` labels.
  - `baselines.reply.CannedReply().reply(message) -> str`; `baselines.reply.NearestNeighbourReply(retriever).reply(message) -> str`
  - `baselines.escalation.AlwaysEscalate().decide(message) -> tuple[bool, str]`; `baselines.escalation.RulesOnlyEscalation().decide(message) -> tuple[bool, str]`

- [ ] **Step 1: Failing tests**

```python
import pandas as pd

from support_agent.baselines.escalation import AlwaysEscalate, RulesOnlyEscalation
from support_agent.baselines.intent import MajorityIntent, TfidfLogRegIntent
from support_agent.baselines.reply import CannedReply, NearestNeighbourReply
from support_agent.retrieve import Retriever


def test_majority_predicts_most_common():
    m = MajorityIntent().fit(["a", "b", "b"])
    assert m.predict(["x", "y"]) == ["b", "b"]


def test_tfidf_logreg_learns_separable_labels():
    texts = ["songs skipping", "music skipping again", "charged twice", "double charge on card"] * 5
    labels = ["play", "play", "bill", "bill"] * 5
    m = TfidfLogRegIntent().fit(texts, labels)
    assert m.predict(["skipping songs", "charged again"]) == ["play", "bill"]


def test_reply_baselines():
    corpus = pd.DataFrame({"pair_id": [0], "customer_text": ["charged twice"], "brand_reply": ["Let's check that charge."]})
    assert isinstance(CannedReply().reply("anything"), str)
    assert NearestNeighbourReply(Retriever(corpus)).reply("I was charged twice") == "Let's check that charge."


def test_escalation_baselines():
    assert AlwaysEscalate().decide("hi")[0] is True
    assert RulesOnlyEscalation().decide("my playlist vanished")[0] is False
    assert RulesOnlyEscalation().decide("I will sue you")[0] is True
```

- [ ] **Step 2: Run → ImportError.**

- [ ] **Step 3: Implement**

`baselines/intent.py`:
```python
"""Intent baselines. Trivial: majority class. Simple: TF-IDF + logistic regression trained on
keyword weak labels from the corpus (no hand labels are used for training, so the golden set stays clean)."""
from __future__ import annotations

from collections import Counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from support_agent import config, intents


class MajorityIntent:
    def fit(self, labels: list[str]) -> "MajorityIntent":
        self.label = Counter(labels).most_common(1)[0][0]
        return self

    def predict(self, texts: list[str]) -> list[str]:
        return [self.label] * len(texts)


class TfidfLogRegIntent:
    def __init__(self, seed: int = config.SEED):
        self.pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                                  LogisticRegression(max_iter=2000, C=4.0, random_state=seed))

    def fit(self, texts: list[str], labels: list[str]) -> "TfidfLogRegIntent":
        self.pipe.fit(texts, labels)
        return self

    def fit_weak(self, corpus_texts: list[str]) -> "TfidfLogRegIntent":
        return self.fit(corpus_texts, [intents.weak_label(t) for t in corpus_texts])

    def predict(self, texts: list[str]) -> list[str]:
        return list(self.pipe.predict(texts))
```

`baselines/reply.py`:
```python
"""Reply baselines. Trivial: one canned reply. Simple: the historical brand reply of the most
similar past message, returned verbatim (no LLM)."""
from support_agent.retrieve import Retriever

CANNED = "Sorry to hear that! Can you send us a DM with more details so we can take a closer look?"


class CannedReply:
    def reply(self, message: str) -> str:
        return CANNED


class NearestNeighbourReply:
    def __init__(self, retriever: Retriever):
        self.retriever = retriever

    def reply(self, message: str) -> str:
        ev = self.retriever.top_k(message, 1)
        return ev[0].brand_reply if ev else CANNED
```

`baselines/escalation.py`:
```python
"""Escalation baselines. Trivial: escalate everything (100% recall, zero automation).
Simple: the deterministic rules layer alone, no model."""
from support_agent import rules


class AlwaysEscalate:
    def decide(self, message: str) -> tuple[bool, str]:
        return True, "Policy: escalate everything"


class RulesOnlyEscalation:
    def decide(self, message: str) -> tuple[bool, str]:
        hits = rules.pre_check(message)
        return (True, "; ".join(h.reason for h in hits)) if hits else (False, "No rule triggered")
```

- [ ] **Step 4: Run tests → 4 passed. Commit.**

```bash
git add src/support_agent/baselines tests/test_baselines.py
git commit -m "feat: trivial and simple baselines for intent, reply, and escalation"
```

---

### Task 12: Metrics and agreement statistics

**Files:**
- Create: `src/support_agent/eval/__init__.py`, `src/support_agent/eval/metrics.py`, `src/support_agent/eval/agreement.py`, `tests/test_metrics.py`, `tests/test_agreement.py`

**Interfaces:**
- Produces: `metrics.intent_metrics(y_true, y_pred, labels) -> dict(accuracy, macro_f1, per_class: {label: {precision, recall, f1, support}}, confusion: list[list[int]], labels)`; `metrics.escalation_metrics(y_true: list[bool], y_pred: list[bool], miss_cost=5.0) -> dict(precision, recall, f1, missed_escalation_rate, unnecessary_escalation_rate, automation_rate, weighted_error, n)`; `metrics.confusion_markdown(m) -> str`; `agreement.weighted_kappa(a, b) -> float`; `agreement.spearman(a, b) -> float`; `agreement.agreement_report(human, judge) -> dict(n, kappa_quadratic, spearman, exact_agreement, within_one)`.

- [ ] **Step 1: Failing tests**

`tests/test_metrics.py`:
```python
from support_agent.eval.metrics import confusion_markdown, escalation_metrics, intent_metrics


def test_intent_metrics_hand_computed():
    m = intent_metrics(["a", "a", "b", "b"], ["a", "b", "b", "b"], ["a", "b"])
    assert m["accuracy"] == 0.75
    assert abs(m["per_class"]["a"]["f1"] - 2 / 3) < 1e-9
    assert m["confusion"] == [[1, 1], [0, 2]]
    assert "| a |" in confusion_markdown(m)


def test_escalation_metrics_hand_computed():
    # truth: 2 escalate, 2 auto. pred: one missed escalation, one unnecessary.
    m = escalation_metrics([True, True, False, False], [True, False, True, False], miss_cost=5.0)
    assert m["recall"] == 0.5 and m["precision"] == 0.5
    assert m["missed_escalation_rate"] == 0.25 and m["unnecessary_escalation_rate"] == 0.25
    assert m["weighted_error"] == (5.0 * 1 + 1.0 * 1) / 4
    assert m["automation_rate"] == 0.5
```

`tests/test_agreement.py`:
```python
from support_agent.eval.agreement import agreement_report, spearman, weighted_kappa


def test_perfect_agreement():
    r = agreement_report([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
    assert r["kappa_quadratic"] == 1.0 and r["spearman"] == 1.0 and r["exact_agreement"] == 1.0


def test_off_by_one_counts_within_one():
    r = agreement_report([1, 2, 3, 4, 5], [2, 3, 4, 5, 5])
    assert r["exact_agreement"] == 0.2 and r["within_one"] == 1.0 and r["spearman"] > 0.9


def test_reverse_is_negative():
    assert spearman([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) == -1.0
    assert weighted_kappa([1, 2, 3, 4, 5], [5, 4, 3, 2, 1]) < 0
```

- [ ] **Step 2: Run → ImportError.**

- [ ] **Step 3: Implement**

`eval/metrics.py`:
```python
"""Automated metrics. Escalation gets a cost-weighted error because the two mistakes are not
symmetric: auto-handling something that needed a human (missed escalation) can harm the customer,
while escalating unnecessarily only costs agent time. miss_cost=5 is a stated assumption, not a fact."""
from __future__ import annotations

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def intent_metrics(y_true: list[str], y_pred: list[str], labels: list[str]) -> dict:
    p, r, f, s = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    per_class = {l: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                 for i, l in enumerate(labels)}
    present = [l for l in labels if per_class[l]["support"] > 0]
    macro_f1 = sum(per_class[l]["f1"] for l in present) / max(1, len(present))
    acc = sum(a == b for a, b in zip(y_true, y_pred)) / max(1, len(y_true))
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    return {"accuracy": acc, "macro_f1": macro_f1, "per_class": per_class, "confusion": cm, "labels": labels}


def confusion_markdown(m: dict) -> str:
    labels = m["labels"]
    head = "| true \\ pred | " + " | ".join(labels) + " |\n|" + "---|" * (len(labels) + 1)
    rows = [f"| {l} | " + " | ".join(str(v) for v in row) + " |" for l, row in zip(labels, m["confusion"])]
    return "\n".join([head, *rows])


def escalation_metrics(y_true: list[bool], y_pred: list[bool], miss_cost: float = 5.0) -> dict:
    n = max(1, len(y_true))
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fn = sum(t and not p for t, p in zip(y_true, y_pred))   # missed escalation
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))  # unnecessary escalation
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "missed_escalation_rate": fn / n, "unnecessary_escalation_rate": fp / n,
            "automation_rate": sum(not p for p in y_pred) / n,
            "weighted_error": (miss_cost * fn + fp) / n, "n": len(y_true)}
```

`eval/agreement.py`:
```python
"""Judge-vs-human agreement. Quadratic-weighted kappa treats a 4-vs-5 disagreement as much
smaller than 1-vs-5, which matches how a rubric score is used."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score


def weighted_kappa(a: list[int], b: list[int]) -> float:
    return float(cohen_kappa_score(a, b, weights="quadratic"))


def spearman(a: list[float], b: list[float]) -> float:
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    if ra.std() == 0 or rb.std() == 0:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def agreement_report(human: list[int], judge: list[int]) -> dict:
    h, j = np.array(human), np.array(judge)
    return {"n": int(len(h)), "kappa_quadratic": weighted_kappa(list(h), list(j)), "spearman": spearman(list(h), list(j)),
            "exact_agreement": float((h == j).mean()), "within_one": float((np.abs(h - j) <= 1).mean())}
```

- [ ] **Step 4: Run tests → 5 passed. Commit.**

```bash
git add src/support_agent/eval tests/test_metrics.py tests/test_agreement.py
git commit -m "feat: intent/escalation metrics and judge-human agreement statistics"
```

---

### Task 13: LLM-as-judge

**Files:**
- Create: `src/support_agent/eval/judge.py`, `tests/test_judge.py`, `docs/judge_rubric.md`

**Interfaces:**
- Produces: `judge.JudgeScore(groundedness: int, correctness: int, tone: int, actionability: int, overall: int, rationale: str)`; `judge.ReplyJudge(llm, model=config.JUDGE_MODEL)`; `ReplyJudge.score(message, reference_reply, evidence_replies: list[str], candidate_reply, *, temperature=0.0) -> JudgeScore`; `judge.build_judge_messages(...) -> list[dict]`; `judge.RUBRIC: str`.

- [ ] **Step 1: Failing test**

```python
import json

from support_agent.eval.judge import JudgeScore, ReplyJudge, build_judge_messages
from support_agent.llm import LLMClient


def test_judge_parses_scores_and_clamps(tmp_path):
    def transport(model, messages, temperature, json_mode, max_tokens):
        return json.dumps({"groundedness": 5, "correctness": 4, "tone": 9, "actionability": 0, "overall": 4, "rationale": "fine"})
    j = ReplyJudge(LLMClient(tmp_path / "c.jsonl", offline=False, transport=transport, rpm=100000), model="m")
    s = j.score("msg", "ref", ["ev1"], "cand")
    assert isinstance(s, JudgeScore) and s.tone == 5 and s.actionability == 1 and s.overall == 4


def test_judge_prompt_is_blind_to_system_identity():
    msgs = build_judge_messages("msg", "ref", ["ev"], "cand")
    text = json.dumps(msgs).lower()
    for leak in ("baseline", "llm", "gpt", "nearest", "canned", "system a", "system b"):
        assert leak not in text
```

- [ ] **Step 2: Run → ImportError.**

- [ ] **Step 3: Implement judge.py**

```python
"""LLM-as-judge for reply quality. The judge sees the message, the brand's real reply
(reference), the evidence the candidate was allowed to use, and the candidate — never which
system produced it. Scores are 1-5 ints; 'overall' is the judge's holistic score and is what we
compare against human labels."""
from __future__ import annotations

import json
from dataclasses import dataclass

from support_agent import config
from support_agent.agent import parse_llm_json
from support_agent.llm import LLMClient

RUBRIC = """Score the candidate reply from 1 (bad) to 5 (excellent) on each criterion:
- groundedness: uses only facts/steps that appear in the evidence or reference; 1 = invents policy, steps, or promises.
- correctness: would resolve or correctly advance the customer's issue, judged against the reference reply; 1 = wrong or irrelevant.
- tone: friendly, concise, on-brand for Twitter support, no blame; 1 = rude, robotic, or rambling.
- actionability: gives the customer a concrete next step; 1 = says nothing useful.
- overall: your holistic judgement of whether this reply could be sent as-is.
Return JSON: {"groundedness": int, "correctness": int, "tone": int, "actionability": int, "overall": int, "rationale": "one sentence"}"""


@dataclass
class JudgeScore:
    groundedness: int
    correctness: int
    tone: int
    actionability: int
    overall: int
    rationale: str

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def build_judge_messages(message: str, reference_reply: str, evidence_replies: list[str], candidate_reply: str) -> list[dict]:
    ev = "\n".join(f"- {e[:280]}" for e in evidence_replies) or "- (none)"
    user = (f'Customer message: "{message}"\n\nReference reply the brand actually sent: "{reference_reply}"\n\n'
            f'Evidence available to the candidate:\n{ev}\n\nCandidate reply: "{candidate_reply}"\n\n{RUBRIC}')
    return [{"role": "system", "content": f"You are a strict quality reviewer for {config.BRAND} customer support replies."},
            {"role": "user", "content": user}]


def _clamp(v) -> int:
    try:
        return max(1, min(5, int(round(float(v)))))
    except (TypeError, ValueError):
        return 1


class ReplyJudge:
    def __init__(self, llm: LLMClient, model: str = config.JUDGE_MODEL):
        self.llm, self.model = llm, model

    def score(self, message: str, reference_reply: str, evidence_replies: list[str], candidate_reply: str, *,
              temperature: float = 0.0) -> JudgeScore:
        raw = parse_llm_json(self.llm.chat(self.model, build_judge_messages(message, reference_reply, evidence_replies, candidate_reply),
                                           temperature=temperature, max_tokens=200, tag="judge"))
        return JudgeScore(_clamp(raw.get("groundedness")), _clamp(raw.get("correctness")), _clamp(raw.get("tone")),
                          _clamp(raw.get("actionability")), _clamp(raw.get("overall")), str(raw.get("rationale", ""))[:300])
```

- [ ] **Step 4: Write docs/judge_rubric.md** (the rubric verbatim, the blinding rules, why `overall` is the compared score, known judge biases: length preference, self-preference, reference anchoring).

- [ ] **Step 5: Run tests → 2 passed. Commit.**

```bash
git add src/support_agent/eval/judge.py tests/test_judge.py docs/judge_rubric.md
git commit -m "feat: blinded LLM-as-judge with 1-5 rubric"
```

---

### Task 14: Evaluation runner, threshold tuning, and the live run

**Files:**
- Create: `src/support_agent/eval/run.py`, `src/support_agent/eval/tune.py`, `tests/test_run.py`
- Produces: `results/predictions.csv`, `results/judge_scores.csv`, `results/metrics.json`, `results/summary.md`, `results/intent_confusion.md`

**Interfaces:**
- `run.run_eval(golden_path, out_dir, *, limit=None, skip_judge=False, judge_systems=("agent","nn","canned"), canned_judge_limit=40) -> dict` (returns metrics)
- `tune.tune_thresholds(dev_path) -> dict(conf_threshold, retr_threshold, weighted_error)` — grid search on the dev slice minimising `weighted_error`; only re-runs the agent LLM call once per message (thresholds are applied post-hoc via `rules.post_check`, no extra tokens).

- [ ] **Step 1: Failing test** `tests/test_run.py` — run the harness end-to-end with a fake transport on a 4-row golden CSV

```python
import json

import pandas as pd

from support_agent import intents
from support_agent.eval.run import run_eval
from support_agent.llm import LLMClient


def test_run_eval_end_to_end(tmp_path, monkeypatch):
    auto_ok = next(i.name for i in intents.INTENTS if i.auto_handle_allowed)
    golden = pd.DataFrame({"golden_id": [0, 1], "pair_id": [100, 101], "customer_tweet_id": [1, 2],
                           "customer_text": ["my playlist disappeared", "I will sue you"],
                           "reference_reply": ["Try logging out.", "Please DM us."],
                           "intent": [auto_ok, intents.OTHER], "should_escalate": [False, True],
                           "escalation_reason": ["none", "safety_legal"], "notes": ["", ""]})
    gp = tmp_path / "golden.csv"; golden.to_csv(gp, index=False)
    corpus = pd.DataFrame({"pair_id": [0], "customer_text": ["playlist disappeared"], "brand_reply": ["Try logging out."]})
    cp = tmp_path / "corpus.csv"; corpus.to_csv(cp, index=False)

    def transport(model, messages, temperature, json_mode, max_tokens):
        if "quality reviewer" in messages[0]["content"]:
            return json.dumps({"groundedness": 4, "correctness": 4, "tone": 4, "actionability": 4, "overall": 4, "rationale": "ok"})
        return json.dumps({"intent": auto_ok, "confidence": 0.9, "draft_reply": "Try logging out.", "escalate": False, "reason": "std"})

    llm = LLMClient(tmp_path / "c.jsonl", offline=False, transport=transport, rpm=100000)
    m = run_eval(gp, tmp_path / "out", corpus_path=cp, llm=llm)
    assert (tmp_path / "out" / "metrics.json").exists() and (tmp_path / "out" / "summary.md").exists()
    assert m["intent"]["agent"]["accuracy"] == 0.5 and m["escalation"]["agent"]["recall"] == 1.0
    preds = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert set(preds.columns) >= {"golden_id", "agent_intent", "agent_escalate", "agent_reply", "nn_reply", "canned_reply"}
```

- [ ] **Step 2: Run → ImportError.**

- [ ] **Step 3: Implement run.py**

```python
"""End-to-end evaluation on the golden set: agent + baselines for all three tasks, blinded LLM
judge on replies, and markdown/JSON outputs the report embeds. Resumable: every LLM call is cached,
so re-running after a daily cap continues where it stopped."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from support_agent import config, intents
from support_agent.agent import SupportAgent
from support_agent.baselines.escalation import AlwaysEscalate, RulesOnlyEscalation
from support_agent.baselines.intent import MajorityIntent, TfidfLogRegIntent
from support_agent.baselines.reply import CannedReply, NearestNeighbourReply
from support_agent.eval.judge import ReplyJudge
from support_agent.eval.metrics import confusion_markdown, escalation_metrics, intent_metrics
from support_agent.llm import DailyLimitError, LLMClient
from support_agent.retrieve import Retriever


def _predict(golden: pd.DataFrame, corpus: pd.DataFrame, llm: LLMClient, agent_kwargs: dict) -> pd.DataFrame:
    retriever = Retriever(corpus)
    agent = SupportAgent(llm, retriever, **agent_kwargs)
    first = corpus[corpus.turn_index == 0] if "turn_index" in corpus else corpus
    maj = MajorityIntent().fit(list(first.customer_text.map(intents.weak_label)))
    lr = TfidfLogRegIntent().fit_weak(list(first.customer_text))
    nn, canned = NearestNeighbourReply(retriever), CannedReply()
    always, rules_only = AlwaysEscalate(), RulesOnlyEscalation()
    rows = []
    for i, r in golden.iterrows():
        try:
            d = agent.handle(r.customer_text)
        except DailyLimitError as e:
            print(f"\nDaily cap hit after {i} rows: {e}\nRe-run later; cached rows are kept.", file=sys.stderr)
            break
        rows.append({"golden_id": r.golden_id, "customer_text": r.customer_text,
                     "agent_intent": d.intent, "agent_confidence": d.confidence, "agent_reply": d.draft_reply,
                     "agent_escalate": d.escalate, "agent_reason": d.reason, "agent_rule_hits": "|".join(d.rule_hits),
                     "agent_llm_escalate": d.llm_escalate, "agent_top_score": d.evidence[0].score if d.evidence else 0.0,
                     "agent_evidence": " || ".join(e.brand_reply for e in d.evidence),
                     "majority_intent": maj.predict([r.customer_text])[0], "logreg_intent": lr.predict([r.customer_text])[0],
                     "nn_reply": nn.reply(r.customer_text), "canned_reply": canned.reply(r.customer_text),
                     "always_escalate": always.decide(r.customer_text)[0], "rules_escalate": rules_only.decide(r.customer_text)[0]})
        print(f"\r  agent {len(rows)}/{len(golden)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return pd.DataFrame(rows)


def _judge(golden: pd.DataFrame, preds: pd.DataFrame, llm: LLMClient, systems: tuple[str, ...], canned_limit: int) -> pd.DataFrame:
    judge = ReplyJudge(llm)
    merged = preds.merge(golden[["golden_id", "reference_reply"]], on="golden_id")
    rows = []
    for sys_name in systems:
        col = {"agent": "agent_reply", "nn": "nn_reply", "canned": "canned_reply"}[sys_name]
        subset = merged.head(canned_limit) if sys_name == "canned" else merged
        for _, r in subset.iterrows():
            ev = [e for e in str(r.agent_evidence).split(" || ") if e]
            try:
                s = judge.score(r.customer_text, r.reference_reply, ev, str(r[col]))
            except DailyLimitError as e:
                print(f"\nJudge daily cap hit: {e}. Re-run later.", file=sys.stderr)
                return pd.DataFrame(rows)
            rows.append({"golden_id": r.golden_id, "system": sys_name, "candidate": r[col], **s.to_dict()})
            print(f"\r  judge {sys_name} {len(rows)}", end="", file=sys.stderr)
    print(file=sys.stderr)
    return pd.DataFrame(rows)


def _metrics(golden: pd.DataFrame, preds: pd.DataFrame, judged: pd.DataFrame) -> dict:
    g = golden.merge(preds, on="golden_id")
    y_int, y_esc = list(g.intent), [bool(v) for v in g.should_escalate]
    labels = intents.INTENT_NAMES
    out = {"n": len(g), "intent": {}, "escalation": {}, "reply": {}}
    for name, col in [("majority", "majority_intent"), ("logreg", "logreg_intent"), ("agent", "agent_intent")]:
        out["intent"][name] = intent_metrics(y_int, list(g[col]), labels)
    for name, col in [("always", "always_escalate"), ("rules_only", "rules_escalate"), ("agent", "agent_escalate")]:
        out["escalation"][name] = escalation_metrics(y_esc, [bool(v) for v in g[col]])
    if len(judged):
        for name, grp in judged.groupby("system"):
            out["reply"][name] = {k: float(grp[k].mean()) for k in ["groundedness", "correctness", "tone", "actionability", "overall"]}
            out["reply"][name]["n"] = int(len(grp))
            out["reply"][name]["share_overall_ge4"] = float((grp.overall >= 4).mean())
    return out


def _summary_md(m: dict) -> str:
    L = ["# Evaluation summary", f"n = {m['n']} golden examples", "", "## Intent", "| system | accuracy | macro-F1 |", "|---|---|---|"]
    L += [f"| {k} | {v['accuracy']:.3f} | {v['macro_f1']:.3f} |" for k, v in m["intent"].items()]
    L += ["", "## Escalation (positive = escalate)", "| system | precision | recall | missed-esc rate | unnecessary-esc rate | automation rate | weighted error |", "|---|---|---|---|---|---|---|"]
    L += [f"| {k} | {v['precision']:.3f} | {v['recall']:.3f} | {v['missed_escalation_rate']:.3f} | {v['unnecessary_escalation_rate']:.3f} | {v['automation_rate']:.3f} | {v['weighted_error']:.3f} |" for k, v in m["escalation"].items()]
    if m["reply"]:
        L += ["", "## Reply quality (LLM judge, 1-5)", "| system | n | grounded | correct | tone | actionable | overall | share overall>=4 |", "|---|---|---|---|---|---|---|---|"]
        L += [f"| {k} | {v['n']} | {v['groundedness']:.2f} | {v['correctness']:.2f} | {v['tone']:.2f} | {v['actionability']:.2f} | {v['overall']:.2f} | {v['share_overall_ge4']:.2f} |" for k, v in m["reply"].items()]
    return "\n".join(L) + "\n"


def run_eval(golden_path: Path, out_dir: Path, *, corpus_path: Path | None = None, llm: LLMClient | None = None,
             limit: int | None = None, skip_judge: bool = False, judge_systems=("agent", "nn", "canned"),
             canned_judge_limit: int = 40, agent_kwargs: dict | None = None) -> dict:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    golden = pd.read_csv(golden_path)
    if limit:
        golden = golden.head(limit)
    corpus = pd.read_csv(corpus_path or config.brand_dir() / "corpus.csv")
    llm = llm or LLMClient()
    preds = _predict(golden, corpus, llm, agent_kwargs or {})
    preds.to_csv(out_dir / "predictions.csv", index=False)
    judged = pd.DataFrame() if skip_judge else _judge(golden, preds, llm, judge_systems, canned_judge_limit)
    if len(judged):
        judged.to_csv(out_dir / "judge_scores.csv", index=False)
    golden = golden[golden.golden_id.isin(preds.golden_id)]
    m = _metrics(golden, preds, judged)
    m["llm_cache"] = dict(llm.stats)
    (out_dir / "metrics.json").write_text(json.dumps(m, indent=2))
    (out_dir / "summary.md").write_text(_summary_md(m))
    (out_dir / "intent_confusion.md").write_text("# Agent intent confusion\n\n" + confusion_markdown(m["intent"]["agent"]) + "\n")
    print(_summary_md(m))
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--golden", default=str(config.GOLDEN_DIR / "golden_set.csv"))
    p.add_argument("--out", default=str(config.RESULTS_DIR))
    p.add_argument("--limit", type=int)
    p.add_argument("--skip-judge", action="store_true")
    a = p.parse_args()
    run_eval(Path(a.golden), Path(a.out), limit=a.limit, skip_judge=a.skip_judge)
```

- [ ] **Step 4: Implement tune.py**

```python
"""Grid-search the two post-check thresholds on the dev slice (never the golden set).
The agent LLM call is made once per dev message; thresholds are re-applied post-hoc."""
from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import pandas as pd

from support_agent import config, rules
from support_agent.agent import SupportAgent
from support_agent.eval.metrics import escalation_metrics
from support_agent.llm import LLMClient
from support_agent.retrieve import Retriever


def tune_thresholds(dev_path: Path, llm: LLMClient | None = None) -> dict:
    dev = pd.read_csv(dev_path)
    agent = SupportAgent(llm or LLMClient(), Retriever.from_csv(config.brand_dir() / "corpus.csv"),
                         conf_threshold=0.0, retr_threshold=0.0)
    decisions = [agent.handle(t) for t in dev.customer_text]
    y = [bool(v) for v in dev.should_escalate]
    best = None
    for c, r in itertools.product([0.0, 0.5, 0.6, 0.7, 0.8, 0.9], [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]):
        preds = []
        for d in decisions:
            post = rules.post_check(d.intent, d.confidence, d.evidence[0].score if d.evidence else 0.0, d.draft_reply,
                                    conf_threshold=c, retr_threshold=r, max_chars=config.MAX_REPLY_CHARS)
            pre = [h for h in d.rule_hits if h in {"human_requested", "safety_legal", "pii", "abusive"}]
            preds.append(bool(pre or post) or d.llm_escalate)
        m = escalation_metrics(y, preds)
        cand = {"conf_threshold": c, "retr_threshold": r, **{k: m[k] for k in ["weighted_error", "recall", "automation_rate"]}}
        if best is None or (cand["weighted_error"], -cand["automation_rate"]) < (best["weighted_error"], -best["automation_rate"]):
            best = cand
    return best


if __name__ == "__main__":
    best = tune_thresholds(config.GOLDEN_DIR / "dev_set.csv")
    print(json.dumps(best, indent=2))
    print("Set CONFIDENCE_THRESHOLD / RETRIEVAL_THRESHOLD defaults in config.py to these values.", file=sys.stderr)
```

- [ ] **Step 5: Run tests → all pass.**

- [ ] **Step 6: Live run (needs key).** Order matters for the daily budget:
  1. `.venv/bin/python -m support_agent.eval.tune` → update `config.py` defaults; decision log entry 7 (thresholds and the dev-slice trade-off).
  2. `.venv/bin/python -m support_agent.eval.run --skip-judge` (160 agent calls).
  3. `.venv/bin/python -m support_agent.eval.run` (judge: 160 agent + 160 nn + 40 canned = 360 calls). If a `DailyLimitError` stops it, note the timestamp in the commit and re-run the same command when the cap resets; the cache resumes.
  4. Judge self-consistency: `.venv/bin/python -c "..."` scoring 40 agent replies at temperature 0.7 and writing `results/judge_consistency.csv` + kappa via `agreement_report` (script lives in `scripts/judge_consistency.py`, create it).
- [ ] **Step 7: Verify offline reproduction:** `LLM_OFFLINE=1 .venv/bin/python -m support_agent.eval.run --out /tmp/repro && diff /tmp/repro/summary.md results/summary.md` → no diff, and `metrics.json["llm_cache"]["misses"] == 0`.

- [ ] **Step 8: Commit (cache + results + config)**

```bash
git add src/support_agent/eval/run.py src/support_agent/eval/tune.py scripts/judge_consistency.py tests/test_run.py data/cache/llm_cache.jsonl results src/support_agent/config.py docs/decision_log.md
git commit -m "feat: evaluation harness, threshold tuning, and first full golden-set run"
```

---

### Task 15: Human judge labels and agreement study

**Files:**
- Create: `scripts/sample_for_human_scoring.py`, `data/golden/human_judge_labels.csv`, `scripts/judge_agreement.py`, `results/judge_agreement.json`, `docs/judge_agreement.md`

- [ ] **Step 1: Sample 60 replies blind** — `scripts/sample_for_human_scoring.py` picks 30 agent, 20 nn, 10 canned rows from `results/predictions.csv` (seed = config.SEED), shuffles, and writes `data/golden/human_scoring_sheet.csv` with columns `sheet_id, golden_id, system, customer_text, reference_reply, candidate` **and no judge scores**.

- [ ] **Step 2: Score by hand** — read each row, apply `docs/judge_rubric.md`, write `overall` (1–5) and a short note into `data/golden/human_judge_labels.csv` (`sheet_id, golden_id, system, human_overall, note`). Do this *before* looking at `results/judge_scores.csv`. Say in `docs/judge_agreement.md` that the labeller was AI-assisted and then reviewed by the candidate.

- [ ] **Step 3: Compute agreement** — `scripts/judge_agreement.py` joins human labels with `results/judge_scores.csv` on (golden_id, system), calls `agreement_report`, also reports agreement per system and the judge-consistency kappa from `results/judge_consistency.csv`, writes `results/judge_agreement.json` and prints a markdown table.

- [ ] **Step 4: Write docs/judge_agreement.md** — n, κ, ρ, exact and ±1 agreement, per-system breakdown, self-consistency, 5 concrete disagreements with both rationales, and an honest verdict on whether the judge is trustworthy for *ranking systems* vs *scoring individual replies* (it is usually the former only).

- [ ] **Step 5: Commit**

```bash
git add scripts/sample_for_human_scoring.py scripts/judge_agreement.py data/golden/human_judge_labels.csv data/golden/human_scoring_sheet.csv results/judge_agreement.json docs/judge_agreement.md
git commit -m "eval: human-vs-judge agreement study on 60 replies"
```

---

### Task 16: Failure analysis and the report

**Files:**
- Create: `src/support_agent/eval/failures.py`, `results/failures.md`, `docs/report.md`
- Modify: `docs/decision_log.md` (bring to 10–15 entries)

- [ ] **Step 1: Write failures.py** — reads `results/predictions.csv`, `judge_scores.csv`, and the golden set; emits `results/failures.md` with sections: (a) missed escalations (truth escalate, agent auto) with message, agent reason, golden note; (b) unnecessary escalations; (c) intent confusions grouped by (true, pred) pair with 3 examples each; (d) lowest-judged agent replies (overall ≤ 2) with evidence shown; (e) replies with `forbidden_promise` or `too_long` hits. Run it.

- [ ] **Step 2: Write docs/report.md (≤ ~2,800 words)** with exactly these sections:
  1. Problem framing — what "good" means for `<BRAND>` (e.g. "never auto-send anything touching an account or money; automate the top troubleshooting intents; every escalation carries a reason a human can act on"), and what was deliberately not built (multi-turn, sending, fine-tuning, embeddings, Banking77, UI) with one line of reasoning each.
  2. System — 8 lines + the architecture diagram (mermaid) from `docs/architecture.md`.
  3. Golden set — 6 lines, link to notes.
  4. Results vs baselines — the three tables from `results/summary.md`, one paragraph of interpretation per table.
  5. Judge validity — the numbers from `docs/judge_agreement.md` and the verdict.
  6. Failure analysis — top 5 failure modes, each with a real example from `results/failures.md`, a hypothesis, and a possible fix.
  7. What is misleading about my headline number — mandatory; cover at least: golden set labelled by one (AI-assisted) labeller; stratified sampling inflates rare-intent share vs production; time split still leaks brand template phrasing; judge is an LLM with known biases and moderate κ; miss_cost=5 is a chosen assumption; "automation rate" says nothing about downstream customer satisfaction; cached results freeze one model version.
  8. With one more week — 5 prioritised items, each tied to a failure mode.
- [ ] **Step 3: Finish docs/decision_log.md** to 10–15 entries. Candidates beyond those already logged: single LLM call vs three; TF-IDF vs embeddings; rule sandwich; reference reply = brand's first reply; `other` never auto-handled; weak labels for baseline training; judge family ≠ agent family; canned-baseline judged on 40 only; temperature 0 everywhere; committing the cache; 280-char cap; treating "DM us" replies as escalations in labelling.
- [ ] **Step 4: Commit**

```bash
git add src/support_agent/eval/failures.py results/failures.md docs/report.md docs/decision_log.md
git commit -m "docs: report with failure analysis and headline caveats; complete decision log"
```

---

### Task 17: Architecture, code walkthrough, interview prep, citations, README

**Files:**
- Create: `docs/architecture.md`, `docs/code_walkthrough.md`, `docs/interview_prep.md`, `docs/citations.md`, `docs/README.md` (index of docs)
- Modify: `README.md`

- [ ] **Step 1: docs/architecture.md** — mermaid flowchart of the runtime path (message → pre rules → retriever → LLM → post rules → decision) and of the offline pipeline (raw → pairs → split → corpus/holdout → golden → eval → results). One paragraph per component: responsibility, inputs, outputs, why it exists.
- [ ] **Step 2: docs/code_walkthrough.md** — "how to navigate the code": a table of every file with 1–2 lines; then a reading order for a newcomer (config → intents → rules → retrieve → llm → agent → baselines → eval); then "how to change X" recipes: add an intent, add a rule, swap the model, change thresholds, add a metric, re-run one system only, re-label a golden row.
- [ ] **Step 3: docs/interview_prep.md** — 25 likely questions with short answers and the file/function that backs each ("Why one LLM call?" → `agent.py` docstring; "How do you know the judge is any good?" → `docs/judge_agreement.md`; "What would break in production?" → report §7; "Show me a live modification" → the recipes in the walkthrough). Include 3 suggested live-modification exercises the candidate should practise (add an intent; make PII rule stricter; add a metric).
- [ ] **Step 4: docs/citations.md** — dataset (Kaggle thoughtvector/customer-support-on-twitter, HF mirror), Groq API and model cards, scikit-learn, openai SDK, weighted kappa reference (Cohen 1968), LLM-as-judge reference (Zheng et al. 2023, "Judging LLM-as-a-judge"), and a plain statement that the code was written with an AI coding assistant, as the assignment permits.
- [ ] **Step 5: README.md** — final: one-paragraph summary; headline results table copied from `results/summary.md`; quickstart (`make setup`, `make reproduce` ≈ N minutes offline; `make test`; `make demo MSG="..."`); live-run instructions (`.env`, `make data`, `make golden`, `make eval`, budget note); repo layout; links to every doc; "How the golden set was built" short note; submission checklist mapping each assignment deliverable to a path.
- [ ] **Step 6: Commit**

```bash
git add README.md docs
git commit -m "docs: architecture, code walkthrough, interview prep, citations, final README"
```

---

### Task 18: Final verification (fresh-clone simulation)

- [ ] **Step 1:** `git status` must be clean; `git log --format='%an <%ae>'` must show only `Akhandp10 <akhandp900@gmail.com>`; `git log --format=%B | grep -i co-authored` must be empty.
- [ ] **Step 2:** Fresh-clone simulation with a timer:

```bash
rm -rf /tmp/hiver_repro && git clone -q . /tmp/hiver_repro && cd /tmp/hiver_repro && unset GROQ_API_KEY && time (make setup && make reproduce) && make test
```
Expected: reproduce finishes in < 15 min with zero cache misses; all tests pass; `results/summary.md` in the clone matches the committed one (`diff`).
- [ ] **Step 3:** Check the report length (`wc -w docs/report.md` ≤ ~3,000) and that every assignment deliverable maps to a path in the README checklist.
- [ ] **Step 4:** Confirm no secrets: a repo-wide grep for the Groq API key prefix returns nothing; `.env` is untracked.
- [ ] **Step 5:** Final commit if anything changed: `git commit -am "chore: final verification fixes"`.
