"""
Paper Identity Database (SQLite)
=================================
Tracks paper identifiers (DOI, Article ID, Canonical URL) to prevent
the crawler from downloading duplicate papers across sessions.

Schema
------
  paper_identifiers
    id           INTEGER PRIMARY KEY
    doi          TEXT
    article_id   TEXT
    canonical_url TEXT
    source_url   TEXT         -- the URL that was actually fetched
    title_hash   TEXT         -- SHA1 of normalised title (fallback)
    crawled_at   TEXT         -- ISO-8601 timestamp

At least ONE of (doi, article_id, canonical_url, title_hash) must be set.
A paper is considered a duplicate if ANY of its identifiers match a row
that already exists in the table.
"""

import hashlib
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

# ── Database location ─────────────────────────────────────────────────────────
_BASE = Path(__file__).resolve().parent.parent
DB_PATH = _BASE / "crawler_state" / "paper_identities.db"
DB_PATH.parent.mkdir(exist_ok=True)


# ── Schema ────────────────────────────────────────────────────────────────────

_DDL = """
CREATE TABLE IF NOT EXISTS paper_identifiers (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    doi           TEXT,
    article_id    TEXT,
    canonical_url TEXT,
    source_url    TEXT,
    title_hash    TEXT,
    crawled_at    TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_doi           ON paper_identifiers(doi);
CREATE INDEX IF NOT EXISTS idx_article_id    ON paper_identifiers(article_id);
CREATE INDEX IF NOT EXISTS idx_canonical_url ON paper_identifiers(canonical_url);
CREATE INDEX IF NOT EXISTS idx_title_hash    ON paper_identifiers(title_hash);
"""


def _get_connection() -> sqlite3.Connection:
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    """Create the database and tables if they don't already exist."""
    with _get_connection() as conn:
        conn.executescript(_DDL)
    logger.info("Paper identity DB initialised at %s", DB_PATH)


# ── Identity extraction helpers ───────────────────────────────────────────────

def _title_hash(title: str) -> Optional[str]:
    """SHA1 of the lower-cased, stripped title. Used as a fallback key."""
    if not title:
        return None
    return hashlib.sha1(title.lower().strip().encode()).hexdigest()


def extract_identifiers(paper: Dict[str, Any]) -> Dict[str, Optional[str]]:
    """
    Extract all available identifiers from a paper dict.

    Accepts paper dicts from any of our search APIs.  Looks for:
      • doi          – from 'doi' key or inferred from source_url
      • article_id   – from 'article_id', 'arxiv_id', externalIds …
      • canonical_url – the paper's landing page (source_url)
      • title_hash   – always computed as a last-resort fallback

    Returns a dict; values are None when the field is unavailable.
    """
    ids: Dict[str, Optional[str]] = {
        "doi": None,
        "article_id": None,
        "canonical_url": None,
        "title_hash": None,
    }

    # ── DOI ──────────────────────────────────────────────────────────────────
    raw_doi = paper.get("doi", "") or ""
    if not raw_doi:
        # Try to infer from source_url  (https://doi.org/10.xxx/...)
        src = paper.get("source_url", "") or ""
        if "doi.org/" in src:
            raw_doi = src.split("doi.org/", 1)[1].strip()
    if raw_doi:
        ids["doi"] = raw_doi.strip()

    # ── Article ID ───────────────────────────────────────────────────────────
    article_id = (
        paper.get("article_id")
        or paper.get("arxiv_id")
        or paper.get("openalex_id")
        or paper.get("semantic_scholar_id")
        or None
    )
    if article_id:
        ids["article_id"] = str(article_id).strip()
    else:
        # arXiv – extract from abs URL  e.g. /abs/2301.12345
        import re
        src = paper.get("source_url", "") or ""
        m = re.search(r"/abs/([0-9]+\.[0-9]+(?:v[0-9]+)?)", src)
        if m:
            ids["article_id"] = m.group(1)

    # ── Canonical URL ────────────────────────────────────────────────────────
    canonical = (
        paper.get("canonical_url")
        or paper.get("source_url")
        or paper.get("pdf_url")
        or None
    )
    if canonical:
        ids["canonical_url"] = canonical.strip()

    # ── Title hash (fallback) ─────────────────────────────────────────────────
    ids["title_hash"] = _title_hash(paper.get("title", "") or "")

    return ids


# ── Duplicate detection ───────────────────────────────────────────────────────

def is_duplicate(identifiers: Dict[str, Optional[str]]) -> bool:
    """
    Return True if ANY of the provided identifiers already exist in the DB.
    """
    init_db()
    checks = []
    params = []

    if identifiers.get("doi"):
        checks.append("doi = ?")
        params.append(identifiers["doi"])
    if identifiers.get("article_id"):
        checks.append("article_id = ?")
        params.append(identifiers["article_id"])
    if identifiers.get("canonical_url"):
        checks.append("canonical_url = ?")
        params.append(identifiers["canonical_url"])
    if identifiers.get("title_hash"):
        checks.append("title_hash = ?")
        params.append(identifiers["title_hash"])

    if not checks:
        return False  # no identifiers at all → can't judge

    sql = f"SELECT 1 FROM paper_identifiers WHERE {' OR '.join(checks)} LIMIT 1"
    with _get_connection() as conn:
        row = conn.execute(sql, params).fetchone()
    return row is not None


# ── Record insertion ──────────────────────────────────────────────────────────

def register_paper(
    identifiers: Dict[str, Optional[str]],
    source_url: str = "",
) -> None:
    """
    Persist a paper's identifiers so future runs skip it.
    """
    init_db()
    now = datetime.now(timezone.utc).isoformat()
    with _get_connection() as conn:
        conn.execute(
            """
            INSERT INTO paper_identifiers
                (doi, article_id, canonical_url, source_url, title_hash, crawled_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                identifiers.get("doi"),
                identifiers.get("article_id"),
                identifiers.get("canonical_url"),
                source_url or identifiers.get("canonical_url"),
                identifiers.get("title_hash"),
                now,
            ),
        )
    logger.info(
        "Registered paper – DOI: %s  ArticleID: %s  URL: %s",
        identifiers.get("doi"),
        identifiers.get("article_id"),
        identifiers.get("canonical_url"),
    )
