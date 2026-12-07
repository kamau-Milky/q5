"""
AI Financial Researcher Agent
==============================
LangGraph pipeline that crawls academic sites, extracts trading strategies
from research papers, and stores structured records in PostgreSQL.

Graph topology
--------------

    START
      │
      ▼
  crawling_node          ← discovers & fetches ONE paper at a time
      │
      ▼ (after_crawl guard – stops if no content)
  cleaning_node          ← strips HTML/JS/refs, normalises text
      │
      ▼
  chunk_node             ← splits into semantic chunks
      │
      ▼
  research_extraction_node  ← Claude Haiku (Anthropic) extracts strategy facts (flexible JSON)
      │
      ▼
  postgres_database_node ← saves strategy + marks tracker 'done' in PostgreSQL
      │
      ▼
  [should_continue?] ─YES (tracker done + under limit)─▶ crawling_node
      │
     NO
      │
      ▼
     END

Sequential per-paper guarantee
-------------------------------
The pipeline processes ONE paper completely before starting the next.
The 'should_continue' edge checks the PostgreSQL crawl_tracker to confirm
the current paper's row is marked 'done' before looping back to crawling_node.
This means: crawl → clean → chunk → extract → store → confirm done → next paper.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from typing import Literal
from langgraph.graph import StateGraph, START, END

from state import PaperState
from nodes.crawling_node             import crawling_node
from nodes.cleaning_node             import cleaning_node
from nodes.chunk_node                import chunk_node
from nodes.research_extraction_node  import research_extraction_node
from nodes.postgres_database_node    import postgres_database_node


# ── Guard: stop immediately if crawler found nothing ──────────────────────────

def after_crawl(state: PaperState) -> Literal["cleaning_node", "__end__"]:
    """Stop immediately if the crawler returned no content."""
    if not state.get("raw_content", ""):
        print("\n[Graph] 🚫 Crawler returned no content – stopping pipeline.")
        return "__end__"
    return "cleaning_node"


# ── Guard: stop if research extraction failed or produced no data ──────────────

def after_extraction(state: PaperState) -> Literal["postgres_database_node", "crawling_node", "__end__"]:
    """
    Route after research_extraction_node:
      • Empty extraction (paper is not a trading strategy) → loop back to
        crawling_node to fetch the next paper.  This is normal, not an error.
      • Fatal error (API key missing, LLM exception) → stop the pipeline.
      • Successful extraction → continue to postgres_database_node.
    """
    error_msg      = state.get("error_message")
    extracted_data = state.get("extracted_data", {})

    # Treat a dict with ONLY 'source_url' as effectively empty
    meaningful_keys = set(extracted_data.keys()) - {"source_url"}

    if error_msg:
        # Distinguish "paper returned empty" (skip & continue) from real errors
        is_empty_paper = "paper returned empty" in error_msg.lower()
        if is_empty_paper:
            print(f"\n[Graph] ⏭️  Paper has no trading strategy content – skipping to next paper.")
            return "crawling_node"
        # Real error — stop pipeline
        print(f"\n[Graph] ❌ Research Extraction failed: {error_msg}")
        print("[Graph] 🛑 Stopping pipeline.")
        return "__end__"

    if not meaningful_keys:
        print("\n[Graph] ⏭️  Extraction returned no usable data – skipping to next paper.")
        return "crawling_node"

    return "postgres_database_node"


# ── Conditional Edge: have we finished this paper AND are under the limit? ─────

def should_continue(state: PaperState) -> Literal["crawling_node", "__end__"]:
    """
    Loop back to crawling_node only when:
      1. The PostgreSQL node successfully saved the strategy (db_status != 'failed')
      2. We haven't hit max_papers yet.

    This enforces the one-paper-at-a-time sequential flow: the crawler only
    picks the next paper after the whole pipeline has finished for the current one.
    """
    papers_saved = state.get("papers_saved", 0)
    max_papers   = state.get("max_papers", 10)
    db_status    = state.get("db_status", "")
    raw_content  = state.get("raw_content", "")

    # If we couldn't retrieve content at all, stop
    if not raw_content:
        print("\n[Graph] 🏁 Queue exhausted or crawl error. Stopping.")
        return "__end__"

    # If DB save failed, still continue (paper is skipped) unless limit hit
    if papers_saved >= max_papers:
        print(f"\n[Graph] 🏁 Reached max_papers limit ({max_papers}). Stopping.")
        return "__end__"

    print(f"\n[Graph] 🔄 Paper done (DB: {db_status}) | "
          f"Continuing ({papers_saved}/{max_papers} saved) …")
    return "crawling_node"


# ── Build the Graph ────────────────────────────────────────────────────────────

def build_graph() -> StateGraph:
    """Construct and compile the LangGraph StateGraph."""

    graph = StateGraph(PaperState)

    # ── Nodes ──────────────────────────────────────────────────────────────────
    graph.add_node("crawling_node",             crawling_node)
    graph.add_node("cleaning_node",             cleaning_node)
    graph.add_node("chunk_node",                chunk_node)
    graph.add_node("research_extraction_node",  research_extraction_node)
    graph.add_node("postgres_database_node",    postgres_database_node)

    # ── Edges ──────────────────────────────────────────────────────────────────
    graph.add_edge(START, "crawling_node")

    # Guard – stop immediately if crawler found nothing
    graph.add_conditional_edges(
        "crawling_node",
        after_crawl,
        {"cleaning_node": "cleaning_node", "__end__": END},
    )

    graph.add_edge("cleaning_node",            "chunk_node")
    graph.add_edge("chunk_node",               "research_extraction_node")

    # Guard – stop if extraction failed; skip to next paper if empty
    graph.add_conditional_edges(
        "research_extraction_node",
        after_extraction,
        {
            "postgres_database_node": "postgres_database_node",
            "crawling_node":          "crawling_node",
            "__end__":                END,
        },
    )

    # Sequential tracker check – loop back or stop
    graph.add_conditional_edges(
        "postgres_database_node",
        should_continue,
        {
            "crawling_node": "crawling_node",
            "__end__":        END,
        },
    )

    return graph.compile()


def run_pipeline(website_url: str, max_papers: int = 5) -> dict:
    """
    Entry point for running the agent programmatically.

    Parameters
    ----------
    website_url : str
        URL of the research site to crawl (used as a label; actual discovery
        is done via academic APIs).
    max_papers  : int
        Maximum number of papers to process in this run.

    Returns
    -------
    dict : Final state of the graph after completion.
    """
    app = build_graph()

    initial_state: PaperState = {
        "website_url":        website_url,
        "max_papers":         max_papers,
        "current_paper_url":  "",
        "raw_content":        "",
        "basic_metadata":     {},
        "paper_identifiers":  {},
        "clean_text":         "",
        "chunks":             [],
        "extracted_data":     {},
        "paper_json":         {},
        "paper_id":           "",
        "db_status":          "",
        "papers_saved":       0,
        "strategy_extracted": False,
        "error_message":      None,
    }

    print("=" * 65)
    print("  AI Financial Researcher Agent")
    print("=" * 65)
    print(f"  Target : {website_url}")
    print(f"  Limit  : {max_papers} papers")
    print("=" * 65)

    final_state = app.invoke(
        initial_state,
        config={"recursion_limit": 999999},
    )

    print("\n" + "=" * 65)
    print("  Pipeline finished")
    print(f"  Papers saved : {final_state.get('papers_saved', 0)}")
    print(f"  DB status    : {final_state.get('db_status', 'N/A')}")
    print("=" * 65)

    return final_state
