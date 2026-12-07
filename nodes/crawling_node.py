"""
Node 1 – Search-Based Crawling Node
=====================================
Instead of wide-discovery crawling across a website, this node searches
academic APIs for papers matching finance/trading keywords, then fetches
the full text of each result.

Search sources (tried in order):
  1. OpenAlex  – free, no API key, huge coverage
  2. arXiv     – free, no API key, pre-prints
  3. Semantic Scholar – free, no API key, 100 req/s
  4. Direct URL fetch (fallback for user-supplied URLs)

Each invocation returns ONE paper's content to the pipeline.
The pipeline loops back (via graph.py) until max_papers is reached.

Duplicate prevention
--------------------
After every paper is successfully fetched, its identifiers (DOI, article ID,
canonical URL, title hash) are stored in a SQLite database
(crawler_state/paper_identities.db).  Before fetching any paper, the crawler
checks whether ANY of its identifiers already exist in that database, and skips
the paper if so.  This prevents the same paper being downloaded twice even
across separate runs of the agent.

Persistent pagination
---------------------
Pagination offsets for each query × API are persisted in
crawler_state/search_offsets.json.  Each search batch collects up to
CRAWLER_BATCH_SIZE (~200) fresh papers, then stops and saves the current
page/start numbers.  On the NEXT run, when the queue is empty, it resumes
from those saved offsets — guaranteeing continuous, fresh results across
unlimited runs without ever re-fetching already-seen pages.
"""

import os
import re
import time
import json
import logging
import hashlib
from pathlib import Path
from typing import Dict, Any, Optional, List
from urllib.parse import urljoin, urlparse, quote_plus

import requests
from bs4 import BeautifulSoup

from state import PaperState
from nodes.paper_identity_db import (
    extract_identifiers,
    is_duplicate,
    init_db,
)

logger = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
_BASE = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = _BASE / "crawler_state"
CHECKPOINT_DIR.mkdir(exist_ok=True)

VISITED_FILE   = CHECKPOINT_DIR / "visited.json"
RESULTS_FILE   = CHECKPOINT_DIR / "search_results.json"
OFFSETS_FILE   = CHECKPOINT_DIR / "search_offsets.json"

# ── HTTP ───────────────────────────────────────────────────────────────────────
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.5",
}
API_HEADERS = {
    "User-Agent": "AIFinancialResearcher/1.0 (academic research project)",
    "Accept": "application/json",
}
REQUEST_TIMEOUT = 100
FETCH_DELAY     = 2.0   # seconds between fetches

# ── Batch & Pagination config ─────────────────────────────────────────────────
# How many fresh (non-duplicate) papers to collect per search batch.
# Keeps each search pass fast (~minutes) while queueing enough for scraping.
# After the batch is fully scraped, the NEXT run resumes from saved offsets.
CRAWLER_BATCH_SIZE = int(os.getenv("CRAWLER_BATCH_SIZE", "200"))

# ── Search queries ─────────────────────────────────────────────────────────────
SEARCH_QUERIES = [
    "trading strategy",
    "quantitative trading",
    "forex trading",
    "stock trading",
    "crypto trading",
    "algorithmic trading",
    "technical analysis trading",
    "fundamental trading",
    "option trading",
    "derivatives trading",
    "trend following",
    "mean reversion strategy",
    "volatility trading",
    "market timing strategy",
    "pairs trading",
    "momentum trading",
    "intraday trading",
]

# Thresholds
MIN_TEXT_CHARS   = 500
PLAYWRIGHT_TIMEOUT = 30_000


# ── Persistent state helpers ──────────────────────────────────────────────────

def _load_visited() -> set[str]:
    if VISITED_FILE.exists():
        text = VISITED_FILE.read_text(encoding="utf-8").strip()
        if text:
            try:
                return set(json.loads(text))
            except json.JSONDecodeError:
                logger.warning("Corrupted visited.json, starting fresh.")
    return set()


def _save_visited(visited: set[str]):
    VISITED_FILE.write_text(json.dumps(list(visited)), encoding="utf-8")


def _load_results() -> List[Dict[str, Any]]:
    if RESULTS_FILE.exists():
        text = RESULTS_FILE.read_text(encoding="utf-8").strip()
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                logger.warning("Corrupted search_results.json, starting fresh.")
    return []


def _save_results(results: List[Dict[str, Any]]):
    RESULTS_FILE.write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")


# ── Pagination offset persistence ─────────────────────────────────────────────

def _load_offsets() -> Dict[str, Any]:
    """
    Load persistent pagination offsets across runs.

    Structure:
      {
        "query_index": 3,            ← which query to start from (round-robin)
        "queries": {
          "trading strategy": {
            "openalex_page": 5,      ← next OpenAlex page to fetch
            "openalex_done": false,
            "arxiv_start":   200,    ← next arXiv start offset
            "arxiv_done":    false
          },
          ...
        }
      }
    """
    if OFFSETS_FILE.exists():
        try:
            return json.loads(OFFSETS_FILE.read_text(encoding="utf-8"))
        except Exception:
            logger.warning("Corrupted search_offsets.json, starting fresh.")
    return {"query_index": 0, "queries": {}}


def _save_offsets(offsets: Dict[str, Any]):
    """Persist pagination offsets so future runs continue on the next pages."""
    OFFSETS_FILE.write_text(
        json.dumps(offsets, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _get_query_state(offsets: Dict[str, Any], query: str) -> Dict[str, Any]:
    """Retrieve or initialize pagination state for a specific query."""
    queries = offsets.setdefault("queries", {})
    if query not in queries:
        queries[query] = {
            "openalex_page": 1,
            "openalex_done": False,
            "arxiv_start": 0,
            "arxiv_done": False,
        }
    return queries[query]


def _paper_id(url: str) -> str:
    return hashlib.sha1(url.encode()).hexdigest()


# ── OpenAlex helpers ───────────────────────────────────────────────────────────

def _parse_openalex_work(work: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Parse a single OpenAlex work object into our paper dict format."""
    title = work.get("title", "")
    if not title:
        return None

    # Get best URL for full text
    best_oa = work.get("best_oa_location") or {}
    pdf_url = best_oa.get("pdf_url", "") or ""
    source_url = best_oa.get("landing_page_url", "") or work.get("doi", "") or ""

    # Authors
    authors = []
    for authorship in work.get("authorships", [])[:5]:
        author = authorship.get("author", {})
        name = author.get("display_name", "")
        if name:
            authors.append(name)

    # Abstract – reconstruct from inverted index
    abstract = ""
    inv_index = work.get("abstract_inverted_index")
    if inv_index:
        words = {}
        for word, positions in inv_index.items():
            for pos in positions:
                words[pos] = word
        abstract = " ".join(words[i] for i in sorted(words.keys()))

    return {
        "title": title,
        "authors": authors,
        "source_url": source_url or pdf_url,
        "pdf_url": pdf_url,
        "date": work.get("publication_date", ""),
        "abstract": abstract,
        "source": "openalex",
    }


def _fetch_openalex_page(
    query: str,
    page: int = 1,
    per_page: int = 50,
) -> tuple[List[Dict[str, Any]], int, bool]:
    """
    Fetch a single page of results from the OpenAlex API.

    API constraints respected:
      • per_page  ≤ 100  (we use 50 to stay safe)
      • page × per_page ≤ 10,000  (basic paging ceiling without API key)
      • Caller is responsible for the 1-second polite delay between calls.

    Returns: (papers, total_available, is_done)
      is_done = True when no more pages are available for this query.
    """
    MAX_BASIC_PAGING = 10_000
    if page * per_page > MAX_BASIC_PAGING:
        return [], 0, True

    api_url = "https://api.openalex.org/works"
    params = {
        "search": query,
        "per_page": min(per_page, 100),
        "page": page,
        "sort": "relevance_score:desc",
        "filter": "has_fulltext:true,topics.domain.id:https://openalex.org/domains/2",
    }
    try:
        r = requests.get(api_url, params=params, headers=API_HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()
        data = r.json()

        total_available = data.get("meta", {}).get("count", 0)
        results = data.get("results", [])
        if not results:
            return [], total_available, True

        papers = []
        for work in results:
            parsed = _parse_openalex_work(work)
            if parsed:
                papers.append(parsed)

        is_done = (page * per_page >= total_available) or (page * per_page >= MAX_BASIC_PAGING)
        return papers, total_available, is_done
    except Exception as exc:
        logger.warning("OpenAlex fetch failed on page %d for '%s': %s", page, query, exc)
        return [], 0, False   # NOT done — transient error, can retry next run


def _search_openalex(query: str, max_results: int = 10) -> List[Dict[str, Any]]:
    """Convenience wrapper for standalone/test searches (paginates internally)."""
    papers: List[Dict[str, Any]] = []
    page = 1
    while len(papers) < max_results:
        batch, _, done = _fetch_openalex_page(query, page=page, per_page=min(max_results - len(papers), 50))
        if not batch:
            break
        papers.extend(batch)
        if done:
            break
        page += 1
        time.sleep(1.0)
    return papers[:max_results]


# ── arXiv helpers ──────────────────────────────────────────────────────────────

def _parse_arxiv_entry(entry) -> Optional[Dict[str, Any]]:
    """Parse a single arXiv Atom XML entry into our paper dict format."""
    title_tag = entry.find("title")
    title = title_tag.get_text(strip=True) if title_tag else ""
    if not title:
        return None

    abstract_tag = entry.find("summary")
    abstract = abstract_tag.get_text(strip=True) if abstract_tag else ""

    authors = []
    for author_tag in entry.find_all("author")[:5]:
        name_tag = author_tag.find("name")
        if name_tag:
            authors.append(name_tag.get_text(strip=True))

    # arXiv links
    source_url = ""
    pdf_url = ""
    for link in entry.find_all("link"):
        href = link.get("href", "")
        if link.get("title") == "pdf":
            pdf_url = href
        elif link.get("type") == "text/html" or "/abs/" in href:
            source_url = href

    date_tag = entry.find("published")
    date = date_tag.get_text(strip=True)[:10] if date_tag else ""

    return {
        "title": title,
        "authors": authors,
        "source_url": source_url or pdf_url,
        "pdf_url": pdf_url,
        "date": date,
        "abstract": abstract,
        "source": "arxiv",
    }


def _fetch_arxiv_page(
    query: str,
    start: int = 0,
    max_results: int = 50,
) -> tuple[List[Dict[str, Any]], int, bool]:
    """
    Fetch a single slice of results from the arXiv API.

    API constraints respected:
      • max_results per request ≤ 2,000  (we use 50 per call)
      • start + max_results ≤ 30,000  (arXiv hard ceiling)
      • Caller is responsible for the mandatory 3-second delay between calls.

    Returns: (papers, total_available, is_done)
      is_done = True when no more results are available for this query.
    """
    MAX_ARXIV_TOTAL = 30_000
    if start >= MAX_ARXIV_TOTAL:
        return [], 0, True

    api_url = "http://export.arxiv.org/api/query"
    search_query = f"all:{query} AND (cat:q-fin* OR cat:cs.CE OR cat:stat.ML)"
    params = {
        "search_query": search_query,
        "start": start,
        "max_results": min(max_results, 100),
        "sortBy": "relevance",
        "sortOrder": "descending",
    }
    try:
        r = requests.get(api_url, params=params, headers=API_HEADERS, timeout=REQUEST_TIMEOUT)
        r.raise_for_status()

        soup = BeautifulSoup(r.text, "xml")
        entries = soup.find_all("entry")

        total_tag = soup.find("opensearch:totalResults")
        total_available = int(total_tag.get_text()) if total_tag else 0

        if not entries:
            return [], total_available, True

        papers = []
        for entry in entries:
            parsed = _parse_arxiv_entry(entry)
            if parsed:
                papers.append(parsed)

        is_done = (start + len(entries) >= total_available) or (start + len(entries) >= MAX_ARXIV_TOTAL)
        return papers, total_available, is_done
    except Exception as exc:
        logger.warning("arXiv fetch failed at start=%d for '%s': %s", start, query, exc)
        return [], 0, False   # NOT done — transient error, can retry next run


def _search_arxiv(query: str, max_results: int = 10) -> List[Dict[str, Any]]:
    """Convenience wrapper for standalone/test searches (paginates internally)."""
    papers: List[Dict[str, Any]] = []
    start = 0
    while len(papers) < max_results:
        batch, _, done = _fetch_arxiv_page(query, start=start, max_results=min(max_results - len(papers), 50))
        if not batch:
            break
        papers.extend(batch)
        if done:
            break
        start += len(batch)
        time.sleep(3.0)
    return papers[:max_results]


# ── Semantic Scholar (kept for standalone tests) ───────────────────────────────

def _search_semantic_scholar(query: str, limit: int = 10) -> List[Dict[str, Any]]:
    """
    Search Semantic Scholar API (free, no key required, 100 req/s).
    """
    papers = []
    try:
        params = {
            "query": query,
            "limit": limit,
            "fields": "title,authors,url,externalIds,abstract,publicationDate,openAccessPdf",
        }
        url = "https://api.semanticscholar.org/graph/v1/paper/search"

        # Retry with backoff for rate limiting (429)
        data = None
        for attempt in range(3):
            r = requests.get(url, params=params, headers=API_HEADERS, timeout=REQUEST_TIMEOUT)
            if r.status_code == 429:
                wait = 3 * (attempt + 1)
                logger.info("Semantic Scholar rate limited, waiting %ds...", wait)
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = r.json()
            break

        if data is None:
            logger.warning("Semantic Scholar rate limited after 3 retries")
            return papers

        for paper in data.get("data", []):
            title = paper.get("title", "")
            if not title:
                continue

            authors = [a.get("name", "") for a in paper.get("authors", [])[:5] if a.get("name")]

            source_url = paper.get("url", "")
            pdf_url = ""
            oa_pdf = paper.get("openAccessPdf")
            if oa_pdf:
                pdf_url = oa_pdf.get("url", "")

            # Try DOI as fallback
            ext_ids = paper.get("externalIds", {}) or {}
            doi = ext_ids.get("DOI", "")
            if not source_url and doi:
                source_url = f"https://doi.org/{doi}"

            papers.append({
                "title": title,
                "authors": authors,
                "source_url": source_url or pdf_url,
                "pdf_url": pdf_url,
                "date": paper.get("publicationDate", "") or "",
                "abstract": paper.get("abstract", "") or "",
                "source": "semantic_scholar",
            })

        logger.info("Semantic Scholar returned %d results for '%s'", len(papers), query)
    except Exception as exc:
        logger.warning("Semantic Scholar search failed for '%s': %s", query, exc)

    return papers


# ── Fetch full text ────────────────────────────────────────────────────────────

def _fetch_static(url: str) -> Optional[requests.Response]:
    """Lightweight HTTP fetch using requests (no JS execution)."""
    try:
        r = requests.get(url, headers=HEADERS, timeout=REQUEST_TIMEOUT, allow_redirects=True)
        r.raise_for_status()
        return r
    except Exception as exc:
        logger.warning("Static fetch failed %s: %s", url, exc)
        return None


def _fetch_playwright(url: str) -> Optional[str]:
    """Headless-browser fallback for JS-heavy pages."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        logger.warning("Playwright not installed – skipping browser fallback.")
        return None

    logger.info("Playwright fallback → %s", url)
    try:
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            ctx = browser.new_context(user_agent=HEADERS["User-Agent"], java_script_enabled=True)
            page = ctx.new_page()
            page.goto(url, timeout=PLAYWRIGHT_TIMEOUT, wait_until="domcontentloaded")
            page.wait_for_timeout(2_000)
            html = page.content()
            browser.close()
            return html
    except Exception as exc:
        logger.warning("Playwright fetch failed %s: %s", url, exc)
        return None


def _extract_pdf_text(content: bytes) -> str:
    """Extract text from PDF bytes."""
    try:
        import io, pdfplumber
        with pdfplumber.open(io.BytesIO(content)) as pdf:
            return "\n\n".join(p.extract_text() or "" for p in pdf.pages)
    except Exception:
        pass
    try:
        import io, fitz
        doc = fitz.open(stream=content, filetype="pdf")
        return "\n\n".join(page.get_text() for page in doc)
    except Exception as exc:
        logger.warning("PDF extraction failed: %s", exc)
    return ""


def _fetch_paper_content(paper: Dict[str, Any]) -> tuple[str, Dict[str, Any]]:
    """
    Fetch the full text of a paper. Tries PDF first, then HTML page.
    Returns (raw_content, metadata).
    """
    metadata = {
        "title": paper.get("title", ""),
        "authors": paper.get("authors", []),
        "publication_date": paper.get("date", ""),
        "source_url": paper.get("source_url", ""),
        "search_source": paper.get("source", ""),
    }

    # If paper has an abstract and no fetchable URL, use the abstract as content
    abstract = paper.get("abstract", "")

    # 1. Try PDF first (best quality full text)
    pdf_url = paper.get("pdf_url", "")
    if pdf_url:
        print(f"  [Fetch] Trying PDF: {pdf_url[:80]}")
        time.sleep(FETCH_DELAY)
        resp = _fetch_static(pdf_url)
        if resp and "pdf" in resp.headers.get("Content-Type", "").lower():
            text = _extract_pdf_text(resp.content)
            if len(text) > MIN_TEXT_CHARS:
                print(f"  [Fetch] ✅ PDF extracted: {len(text):,} chars")
                return text, metadata

    # 2. Try the source URL (HTML page)
    source_url = paper.get("source_url", "")
    if source_url:
        print(f"  [Fetch] Trying HTML: {source_url[:80]}")
        time.sleep(FETCH_DELAY)
        resp = _fetch_static(source_url)
        if resp:
            content_type = resp.headers.get("Content-Type", "")
            if "pdf" in content_type:
                text = _extract_pdf_text(resp.content)
                if len(text) > MIN_TEXT_CHARS:
                    print(f"  [Fetch] ✅ PDF from source URL: {len(text):,} chars")
                    return text, metadata
            else:
                html = resp.text
                soup = BeautifulSoup(html, "lxml")
                body_text = soup.get_text(" ", strip=True)
                if len(body_text) > MIN_TEXT_CHARS:
                    print(f"  [Fetch] ✅ HTML extracted: {len(body_text):,} chars")
                    # Return the raw HTML – the cleaning node will handle it
                    return html, metadata

        # 3. Playwright fallback for JS-heavy pages
        if source_url:
            pw_html = _fetch_playwright(source_url)
            if pw_html:
                soup = BeautifulSoup(pw_html, "lxml")
                body_text = soup.get_text(" ", strip=True)
                if len(body_text) > MIN_TEXT_CHARS:
                    print(f"  [Fetch] ✅ Playwright extracted: {len(body_text):,} chars")
                    return pw_html, metadata

    # 4. Fallback: use abstract if it has enough content
    if abstract and len(abstract) > 100:
        print(f"  [Fetch] ⚠️  Using abstract only ({len(abstract)} chars)")
        # Build a minimal document from metadata + abstract
        content_parts = []
        if metadata["title"]:
            content_parts.append(f"Title: {metadata['title']}")
        if metadata["authors"]:
            content_parts.append(f"Authors: {', '.join(metadata['authors'])}")
        if metadata["publication_date"]:
            content_parts.append(f"Date: {metadata['publication_date']}")
        content_parts.append(f"\nAbstract:\n{abstract}")
        return "\n".join(content_parts), metadata

    print(f"  [Fetch] ❌ Could not retrieve content")
    return "", metadata


# ── Main search + collect (with persistent pagination) ─────────────────────────

def _run_search(target_batch_size: int = CRAWLER_BATCH_SIZE) -> List[Dict[str, Any]]:
    """
    Collect up to `target_batch_size` (default 200) FRESH, unique papers
    across OpenAlex and arXiv using persistent pagination offsets.

    How it works
    ------------
    1. Loads saved offsets from crawler_state/search_offsets.json.
       On a fresh start this is {"query_index": 0, "queries": {}}.

    2. Round-robins through SEARCH_QUERIES starting from the saved query_index.
       For each query, it fetches ONE page from OpenAlex and ONE slice from arXiv,
       starting at the saved page/start numbers.

    3. Filters out duplicates (papers already in paper_identities.db or in this
       batch) and adds fresh papers to the collection.

    4. Advances the page/start numbers and saves them IMMEDIATELY so they
       survive crashes.

    5. Stops as soon as `target_batch_size` fresh papers are collected, OR
       after 2 consecutive full passes with zero new papers.

    On the NEXT run (when search_results.json is empty):
      The crawler reads offsets, skips all previously-fetched pages, and
      starts from the next pages — guaranteeing continuous fresh results.
    """
    init_db()
    offsets = _load_offsets()
    all_papers: Dict[str, Dict[str, Any]] = {}   # title_hash → paper dict

    q_count = len(SEARCH_QUERIES)
    start_q_idx = offsets.get("query_index", 0) % q_count

    print(f"\n[Search] 🎯 Target batch: {target_batch_size} fresh papers")
    print(f"[Search] 📌 Resuming from query [{start_q_idx + 1}/{q_count}]: "
          f"'{SEARCH_QUERIES[start_q_idx]}'")

    max_passes = 10                      # safety ceiling
    consecutive_empty_passes = 0

    for pass_num in range(1, max_passes + 1):
        if len(all_papers) >= target_batch_size:
            break

        new_in_pass = 0

        for step in range(q_count):
            if len(all_papers) >= target_batch_size:
                break

            curr_idx = (start_q_idx + step) % q_count
            query = SEARCH_QUERIES[curr_idx].strip()
            q_state = _get_query_state(offsets, query)

            print(f"\n[Search] 🔍 [{curr_idx + 1}/{q_count}] '{query}' "
                  f"(Collected: {len(all_papers)}/{target_batch_size})")

            # ── 1. OpenAlex (50 per page, 1 s polite delay) ───────────────────
            if not q_state.get("openalex_done", False):
                page = q_state.get("openalex_page", 1)
                oa_papers, oa_total, oa_done = _fetch_openalex_page(
                    query, page=page, per_page=50
                )
                time.sleep(1.0)   # polite rate limit

                added, dups = 0, 0
                for p in oa_papers:
                    if (not p.get("source_url") and not p.get("pdf_url")
                            and not p.get("abstract")):
                        continue
                    ids = extract_identifiers(p)
                    t_hash = ids.get("title_hash") or ""
                    if not t_hash or t_hash in all_papers or is_duplicate(ids):
                        dups += 1
                        continue
                    all_papers[t_hash] = p
                    added += 1

                print(f"  [OpenAlex] Page {page}: +{added} new | "
                      f"{dups} dups skipped | available: {oa_total:,}")

                # Advance page for next time
                q_state["openalex_page"] = page + 1
                q_state["openalex_done"] = oa_done
                new_in_pass += added
                _save_offsets(offsets)

                if len(all_papers) >= target_batch_size:
                    offsets["query_index"] = (curr_idx + 1) % q_count
                    _save_offsets(offsets)
                    break

            # ── 2. arXiv (50 per slice, mandatory 3 s delay) ──────────────────
            if not q_state.get("arxiv_done", False):
                ar_start = q_state.get("arxiv_start", 0)
                ar_papers, ar_total, ar_done = _fetch_arxiv_page(
                    query, start=ar_start, max_results=50
                )
                time.sleep(3.0)   # arXiv mandatory 3-second delay

                added, dups = 0, 0
                for p in ar_papers:
                    if (not p.get("source_url") and not p.get("pdf_url")
                            and not p.get("abstract")):
                        continue
                    ids = extract_identifiers(p)
                    t_hash = ids.get("title_hash") or ""
                    if not t_hash or t_hash in all_papers or is_duplicate(ids):
                        dups += 1
                        continue
                    all_papers[t_hash] = p
                    added += 1

                print(f"  [arXiv] start={ar_start}: +{added} new | "
                      f"{dups} dups skipped | available: {ar_total:,}")

                # Advance offset for next time
                q_state["arxiv_start"] = ar_start + 50
                q_state["arxiv_done"] = ar_done
                new_in_pass += added
                _save_offsets(offsets)

                if len(all_papers) >= target_batch_size:
                    offsets["query_index"] = (curr_idx + 1) % q_count
                    _save_offsets(offsets)
                    break

            # Advance round-robin query index
            offsets["query_index"] = (curr_idx + 1) % q_count
            _save_offsets(offsets)

        # ── Check for starvation ──────────────────────────────────────────────
        if new_in_pass == 0:
            consecutive_empty_passes += 1
            if consecutive_empty_passes >= 2:
                print("\n[Search] ⚠️  No new papers found in 2 consecutive passes "
                      "— all available pages may be exhausted.")
                break
        else:
            consecutive_empty_passes = 0

        # Update starting index for next pass
        start_q_idx = offsets.get("query_index", 0) % q_count

    results = list(all_papers.values())[:target_batch_size]
    print(f"\n[Search] 📊 Batch complete: {len(results)} fresh unique papers "
          f"queued for scraping.")
    return results


# ── Main node ──────────────────────────────────────────────────────────────────

def crawling_node(state: PaperState) -> Dict[str, Any]:
    """
    LangGraph node – Search-based crawling (one paper per invocation).

    On first call: searches academic APIs for trading/finance papers.
    On subsequent calls: picks the next paper from cached results.

    Duplicate prevention:
      Before fetching, the paper's identifiers (DOI, article ID, canonical URL,
      title hash) are checked against the SQLite identity database. After a
      successful download, the identifiers are registered so future runs skip it.
    """
    init_db()  # ensure SQLite DB is ready
    results = _load_results()

    print(f"\n[Crawler] Cached results: {len(results)}")

    # If no cached results, run a fresh search
    if not results:
        print("[Crawler] No cached results – running search across APIs...")
        results = _run_search()           # <-- uses persistent offsets
        _save_results(results)
        print(f"\n[Crawler] 📋 Found {len(results)} new papers from all searches")

    if not results:
        print("[Crawler] ❌ No new papers found from any search API.")
        return {"raw_content": "", "basic_metadata": {}, "error_message": "No papers found"}

    # Pick the next paper from the queue
    for i, paper in enumerate(results):
        # Re-check against DB (another process may have registered it since search)
        ids = extract_identifiers(paper)
        if is_duplicate(ids):
            print(f"  [Crawler] ⏭️  Already downloaded (DB check): '{paper['title'][:60]}'")
            # Remove from queue and continue
            _save_results(results[i + 1:])
            continue

        # Remove this paper from the queue
        _save_results(results[i + 1:])

        print(f"\n[Crawler] 📄 Processing: {paper['title'][:80]}")
        print(f"  Source: {paper.get('source', 'unknown')} | "
              f"URL: {paper.get('source_url', 'N/A')[:60]}")

        # Fetch full content
        raw_content, metadata = _fetch_paper_content(paper)

        if raw_content:
            print(f"\n[Crawler] ✅ Paper ready (identity pending LLM): {metadata.get('title', '')[:80]}")
            return {
                "current_paper_url": metadata.get("source_url", ""),
                "raw_content":       raw_content,
                "basic_metadata":    metadata,
                "paper_identifiers": ids,
                "error_message":     None,
            }
        else:
            print(f"  [Crawler] ⏭️  Skipping (no content retrieved) – trying next paper...")
            continue

    # All papers exhausted
    print("[Crawler] 🏁 All search results processed.")
    _save_results([])  # clear queue for next run
    return {"raw_content": "", "basic_metadata": {}, "error_message": "All results processed"}
