from typing import TypedDict, List, Optional, Dict, Any


class PaperState(TypedDict):
    # ── Input ──────────────────────────────────────────────────────────────────
    website_url: str
    max_papers: int

    # ── Crawling Node output ────────────────────────────────────────────────────
    current_paper_url: str
    raw_content: str
    basic_metadata: Dict[str, Any]
    paper_identifiers: Dict[str, Any]   # DOI / article_id / canonical_url / title_hash

    # ── Cleaning Node output ────────────────────────────────────────────────────
    clean_text: str

    # ── Chunk Node output ───────────────────────────────────────────────────────
    chunks: List[str]

    # ── Research Extraction Node output ────────────────────────────────────────
    extracted_data: Dict[str, Any]

    # ── PostgreSQL Database Node output ────────────────────────────────────────
    paper_id: str
    paper_json: Dict[str, Any]   # alias kept for backward-compat
    db_status: str

    # ── Pipeline control ────────────────────────────────────────────────────────
    papers_saved: int
    strategy_extracted: bool     # True when extraction + DB save is complete
    error_message: Optional[str]
