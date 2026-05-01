"""Central config: paths, model IDs, knobs. No secrets here."""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
INDEX_DIR = DATA_DIR / "index"
LANCE_DIR = INDEX_DIR / "lance"
CACHE_DIR = INDEX_DIR / "cache"
MANIFEST_PATH = INDEX_DIR / "manifest.json"

TICKETS_DIR = REPO_ROOT / "support_tickets"
INPUT_CSV = TICKETS_DIR / "support_tickets.csv"
SAMPLE_CSV = TICKETS_DIR / "sample_support_tickets.csv"
OUTPUT_CSV = TICKETS_DIR / "output.csv"
RUNS_DIR = TICKETS_DIR / "runs"

COMPANIES = ("HackerRank", "Claude", "Visa")
COMPANY_DIRS = {
    "HackerRank": DATA_DIR / "hackerrank",
    "Claude": DATA_DIR / "claude",
    "Visa": DATA_DIR / "visa",
}

LANCE_TABLE = "support_chunks"
EMBED_DIM = 3072

# Models
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-6")
ANTHROPIC_HAIKU_MODEL = os.getenv("ANTHROPIC_HAIKU_MODEL", "claude-haiku-4-5-20251001")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-large")
COHERE_RERANK_MODEL = os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5")
COHERE_BASE_URL = os.getenv("COHERE_BASE_URL", "https://api.cohere.com")

# Retrieval defaults (agent can override)
DEFAULT_TOP_K = 5
DEFAULT_RERANK_CANDIDATES = 50
DEFAULT_SCORE_THRESHOLD = 0.0
RRF_K = 60
HYBRID_VECTOR_WEIGHT = 0.7
HYBRID_FTS_WEIGHT = 0.3

# Chunking
CHUNK_TARGET_TOKENS = 800
CHUNK_OVERLAP_TOKENS = 100
APPROX_CHARS_PER_TOKEN = 4

# Agent
MAX_TOOL_CALLS_PER_TICKET = 8
LLM_TEMPERATURE = 0.0

# Status / request_type allowed values (lowercase per problem_statement.md)
ALLOWED_STATUSES = ("replied", "escalated")
ALLOWED_REQUEST_TYPES = ("product_issue", "feature_request", "bug", "invalid")

OUTPUT_HEADER = (
    "issue",
    "subject",
    "company",
    "response",
    "product_area",
    "status",
    "request_type",
    "justification",
)


def ensure_dirs() -> None:
    """Create cache + runs dirs if missing. Index dir is created by lancedb on connect."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
