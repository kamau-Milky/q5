"""
Node 5 – PostgreSQL Strategy Database Node
==========================================
Replaces json_builder_node + json_database_node.

Responsibilities
----------------
  • Receives structured strategy data directly from research_extraction_node.
  • Persists every extracted strategy to a PostgreSQL table.
  • The strategy data is stored as-is (flexible JSONB column) so there is no
    fixed schema forcing null padding for absent fields.
  • Also tracks per-paper processing in a 'crawl_tracker' table so the agent
    knows when a paper has been fully processed and can move to the next one.

PostgreSQL schema
-----------------
  strategies
    id              SERIAL PRIMARY KEY
    paper_id        UUID   NOT NULL
    source_url      TEXT
    title           TEXT
    crawled_at      TIMESTAMPTZ DEFAULT NOW()
    processing_status TEXT   DEFAULT 'success'
    strategy_data   JSONB  NOT NULL    -- the full flexible LLM output

  crawl_tracker
    id              SERIAL PRIMARY KEY
    paper_id        UUID   UNIQUE NOT NULL
    source_url      TEXT
    title           TEXT
    started_at      TIMESTAMPTZ
    finished_at     TIMESTAMPTZ
    status          TEXT   DEFAULT 'processing'   -- processing | done | failed

Connection
----------
Set POSTGRES_URL in your .env file:
  POSTGRES_URL=postgresql://user:password@localhost:5432/financial_research

Or set the individual variables:
  POSTGRES_HOST, POSTGRES_PORT, POSTGRES_DB, POSTGRES_USER, POSTGRES_PASSWORD
"""

import json
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Dict, Any

import psycopg2
import psycopg2.extras
from dotenv import load_dotenv

from state import PaperState

load_dotenv()
logger = logging.getLogger(__name__)


# ── Connection ─────────────────────────────────────────────────────────────────

def _get_connection() -> psycopg2.extensions.connection:
    """Open a PostgreSQL connection from environment variables."""
    url = os.getenv("POSTGRES_URL")
    if url:
        conn = psycopg2.connect(url)
    else:
        conn = psycopg2.connect(
            host=os.getenv("POSTGRES_HOST", "localhost"),
            port=int(os.getenv("POSTGRES_PORT", "5432")),
            dbname=os.getenv("POSTGRES_DB", "financial_research"),
            user=os.getenv("POSTGRES_USER", "postgres"),
            password=os.getenv("POSTGRES_PASSWORD", ""),
        )
    conn.autocommit = False
    return conn


# ── Schema setup ───────────────────────────────────────────────────────────────

_DDL = """
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

CREATE TABLE IF NOT EXISTS strategies (
    id                SERIAL PRIMARY KEY,
    paper_id          UUID        NOT NULL,
    source_url        TEXT,
    title             TEXT,
    crawled_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    processing_status TEXT        NOT NULL DEFAULT 'success',
    strategy_data     JSONB       NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_strategies_paper_id   ON strategies(paper_id);
CREATE INDEX IF NOT EXISTS idx_strategies_title      ON strategies(title);
CREATE INDEX IF NOT EXISTS idx_strategies_crawled_at ON strategies(crawled_at);
CREATE INDEX IF NOT EXISTS idx_strategies_data       ON strategies USING GIN (strategy_data);

CREATE TABLE IF NOT EXISTS crawl_tracker (
    id          SERIAL PRIMARY KEY,
    paper_id    UUID        UNIQUE NOT NULL,
    source_url  TEXT,
    title       TEXT,
    started_at  TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at TIMESTAMPTZ,
    status      TEXT        NOT NULL DEFAULT 'processing'
);

CREATE INDEX IF NOT EXISTS idx_tracker_paper_id ON crawl_tracker(paper_id);
CREATE INDEX IF NOT EXISTS idx_tracker_status   ON crawl_tracker(status);
"""


def ensure_schema(conn: psycopg2.extensions.connection) -> None:
    """Create tables and indexes if they don't already exist."""
    with conn.cursor() as cur:
        cur.execute(_DDL)
    conn.commit()
    logger.info("PostgreSQL schema verified / created.")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _determine_status(extracted: Dict[str, Any]) -> str:
    """
    Classify extraction quality.
      success  → has title + at least one of (strategy_description, entry_rules)
      partial  → has some data
      failed   → essentially empty
    """
    has_title    = bool(extracted.get("basic_info", {}).get("title") or extracted.get("title"))
    has_strategy = bool(extracted.get("strategy_description") or extracted.get("strategy"))
    has_entry    = bool(extracted.get("entry_rules") or extracted.get("entry"))
    has_summary  = bool(extracted.get("summary"))

    filled = sum([has_title, has_strategy, has_entry, has_summary])
    if filled >= 3:
        return "success"
    if filled >= 1:
        return "partial"
    return "failed"


# ── Tracker helpers ────────────────────────────────────────────────────────────

def mark_processing(
    conn: psycopg2.extensions.connection,
    paper_id: str,
    source_url: str,
    title: str,
) -> None:
    """Insert or update crawl_tracker row to 'processing'."""
    with conn.cursor() as cur:
        cur.execute(
            """
            INSERT INTO crawl_tracker (paper_id, source_url, title, status)
            VALUES (%s, %s, %s, 'processing')
            ON CONFLICT (paper_id) DO UPDATE
                SET status = 'processing',
                    started_at = NOW()
            """,
            (paper_id, source_url, title),
        )
    conn.commit()


def mark_done(
    conn: psycopg2.extensions.connection,
    paper_id: str,
    status: str = "done",
) -> None:
    """Update crawl_tracker to 'done' (or 'failed') when pipeline finishes."""
    with conn.cursor() as cur:
        cur.execute(
            """
            UPDATE crawl_tracker
            SET status = %s, finished_at = NOW()
            WHERE paper_id = %s
            """,
            (status, paper_id),
        )
    conn.commit()


def is_paper_done(conn: psycopg2.extensions.connection, paper_id: str) -> bool:
    """Return True if a paper has already been fully processed."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT 1 FROM crawl_tracker WHERE paper_id = %s AND status = 'done' LIMIT 1",
            (paper_id,),
        )
        return cur.fetchone() is not None


# ── Main Node Function ─────────────────────────────────────────────────────────

def postgres_database_node(state: PaperState) -> Dict[str, Any]:
    """
    LangGraph Node – PostgreSQL Strategy Database.

    1. Reads extracted_data from research_extraction_node.
    2. Saves the strategy to the 'strategies' table (flexible JSONB).
    3. Updates the 'crawl_tracker' table to 'done'.
    4. Returns updated papers_saved count.
    """
    extracted  = state.get("extracted_data", {})
    paper_url  = state.get("current_paper_url", "")
    title      = (
        extracted.get("title", "")
        or extracted.get("basic_info", {}).get("title", "")
        or state.get("basic_metadata", {}).get("title", "")
        or ""
    )
    paper_id   = str(uuid.uuid4())
    error_msg  = state.get("error_message")

    print(f"\n[PostgreSQL Node] 💾 Saving strategy for: {paper_url}")

    # ── Connect ───────────────────────────────────────────────────────────────
    try:
        conn = _get_connection()
    except Exception as exc:
        logger.error("Cannot connect to PostgreSQL: %s", exc)
        return {
            "paper_id":    paper_id,
            "db_status":   "failed",
            "papers_saved": state.get("papers_saved", 0),
            "error_message": f"PostgreSQL connection failed: {exc}",
        }

    try:
        ensure_schema(conn)

        # ── Mark paper as being processed ─────────────────────────────────────
        mark_processing(conn, paper_id, paper_url, title)

        # ── Determine status ──────────────────────────────────────────────────
        if error_msg:
            status = "failed"
        else:
            status = _determine_status(extracted)

        # ── Insert strategy record ────────────────────────────────────────────
        now = datetime.now(timezone.utc)
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO strategies
                    (paper_id, source_url, title, crawled_at, processing_status, strategy_data)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (
                    paper_id,
                    paper_url,
                    title,
                    now,
                    status,
                    psycopg2.extras.Json(extracted),
                ),
            )
        conn.commit()
        print(f"[PostgreSQL Node] ✅ Strategy inserted  | ID: {paper_id} | Status: {status}")

        # ── Mark tracker as done ──────────────────────────────────────────────
        mark_done(conn, paper_id, status="done" if status != "failed" else "failed")

        papers_saved = state.get("papers_saved", 0) + 1
        print(f"[PostgreSQL Node] 📊 Total saved: {papers_saved}")

        return {
            "paper_id":     paper_id,
            "paper_json":   extracted,       # keep state key for compatibility
            "db_status":    status,
            "papers_saved": papers_saved,
            "error_message": None,
        }

    except Exception as exc:
        logger.error("Failed to save strategy: %s", exc)
        try:
            mark_done(conn, paper_id, status="failed")
        except Exception:
            pass
        conn.rollback()
        return {
            "paper_id":    paper_id,
            "db_status":   "failed",
            "papers_saved": state.get("papers_saved", 0),
            "error_message": str(exc),
        }
    finally:
        conn.close()
