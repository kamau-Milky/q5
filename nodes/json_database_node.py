"""
Node 6 – JSON Database Node
============================
Persists each paper's standardised JSON document to disk as a flat-file
"database".  Each record is stored as an individual JSON file.

Directory layout
----------------
db/
├── index.json          ← master index of all papers
└── papers/
    ├── <paper_id>.json
    ├── <paper_id>.json
    └── ...

Each stored record includes:
  • Unique paper_id
  • Source URL
  • Extraction timestamp (UTC ISO-8601)
  • Full structured JSON output
  • Processing status: "success" | "partial" | "failed"
"""

import os
import json
import logging
from datetime import datetime, timezone
from typing import Dict, Any

from state import PaperState

logger = logging.getLogger(__name__)

# ── Configuration ──────────────────────────────────────────────────────────────
DB_DIR     = os.getenv("OUTPUT_DIR", "./db")
PAPERS_DIR = os.path.join(DB_DIR, "papers")
INDEX_FILE = os.path.join(DB_DIR, "index.json")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _ensure_dirs() -> None:
    os.makedirs(PAPERS_DIR, exist_ok=True)


def _load_index() -> list:
    if os.path.exists(INDEX_FILE):
        try:
            with open(INDEX_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            pass
    return []


def _save_index(index: list) -> None:
    with open(INDEX_FILE, "w", encoding="utf-8") as f:
        json.dump(index, f, indent=2, ensure_ascii=False)


def _determine_status(paper_json: Dict[str, Any]) -> str:
    """
    Classify extraction quality.
    success  → has title, at least one entry rule or strategy description
    partial  → has some data but key fields missing
    failed   → essentially empty
    """
    has_title    = bool(paper_json.get("title"))
    has_strategy = bool(paper_json.get("strategy_summary"))
    has_entry    = bool(paper_json.get("entry_rules"))
    has_summary  = bool(paper_json.get("summary"))

    filled = sum([has_title, has_strategy, has_entry, has_summary])

    if filled >= 3:
        return "success"
    if filled >= 1:
        return "partial"
    return "failed"


# ── Main Node Function ─────────────────────────────────────────────────────────

def json_database_node(state: PaperState) -> Dict[str, Any]:
    """
    LangGraph Node – JSON Database.

    Saves the paper JSON to the flat-file database and updates the index.
    """
    paper_json  = state.get("paper_json", {})
    paper_id    = state.get("paper_id", "")
    paper_url   = state.get("current_paper_url", "")
    error_msg   = state.get("error_message")

    print(f"\n[JSON Database Node] 💾 Saving paper: {paper_url}")

    _ensure_dirs()

    # Determine processing status
    if error_msg:
        status = "failed"
    else:
        status = _determine_status(paper_json)

    # Assemble the full database record
    timestamp = datetime.now(timezone.utc).isoformat()

    record = {
        "paper_id":             paper_id,
        "source_url":           paper_url,
        "extraction_timestamp": timestamp,
        "processing_status":    status,
        "data":                 paper_json,
    }

    # Save individual paper file
    paper_file = os.path.join(PAPERS_DIR, f"{paper_id}.json")
    try:
        with open(paper_file, "w", encoding="utf-8") as f:
            json.dump(record, f, indent=2, ensure_ascii=False)
        print(f"[JSON Database Node] ✅ Saved → {paper_file}")
    except IOError as exc:
        logger.error("Failed to save paper %s: %s", paper_id, exc)
        return {
            "db_status":     "failed",
            "papers_saved":  state.get("papers_saved", 0),
            "error_message": str(exc),
        }

    # Update master index
    index = _load_index()
    index_entry = {
        "paper_id":             paper_id,
        "title":                paper_json.get("title", ""),
        "source_url":           paper_url,
        "extraction_timestamp": timestamp,
        "processing_status":    status,
        "reproducibility_score": paper_json.get("reproducibility", {}).get("score", 0),
        "completeness_pct":     paper_json.get("paper_completeness", {}).get("overall_pct", 0),
        "file":                 paper_file,
    }

    # Replace existing entry if paper_id already in index
    existing_ids = [e.get("paper_id") for e in index]
    if paper_id in existing_ids:
        idx = existing_ids.index(paper_id)
        index[idx] = index_entry
    else:
        index.append(index_entry)

    _save_index(index)

    papers_saved = state.get("papers_saved", 0) + 1

    print(f"[JSON Database Node] 📊 Status: {status.upper()} | "
          f"Total saved: {papers_saved}")

    return {
        "db_status":    status,
        "papers_saved": papers_saved,
        "error_message": None,
    }
