"""
Node 3 – Chunk Node
====================
Passes the full cleaned paper text as a SINGLE chunk to the downstream
Research Extraction Node.

Rationale
---------
Rather than splitting the paper into many small paragraph-level chunks
(which causes one LLM call per chunk), we now send the entire document
as one unit so that Research Extraction makes exactly ONE LLM call per
paper.  This reduces API usage, preserves global context, and avoids the
lossy merge / synthesis pass.
"""

import logging
from typing import Dict, Any

from state import PaperState

logger = logging.getLogger(__name__)


# ── Main Node Function ─────────────────────────────────────────────────────────

def chunk_node(state: PaperState) -> Dict[str, Any]:
    """
    LangGraph Node – Chunking.

    Returns the entire cleaned paper text as a single-element list so the
    downstream Research Extraction Node receives one complete chunk per paper.
    """
    clean_text = state.get("clean_text", "")
    paper_url  = state.get("current_paper_url", "")

    print(f"\n[Chunk Node] 📄 Preparing paper as single chunk: {paper_url}")

    if not clean_text:
        print("[Chunk Node] ⚠️  No clean text found – skipping.")
        return {"chunks": [], "error_message": "No clean text to chunk"}

    # Return the entire text as one chunk (no splitting)
    approx_tokens = len(clean_text) // 4
    print(f"[Chunk Node] ✅ 1 chunk | ~{approx_tokens:,} tokens | full paper text")

    return {"chunks": [clean_text.strip()], "error_message": None}
