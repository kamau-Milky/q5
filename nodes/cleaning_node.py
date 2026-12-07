"""
Node 2 – Cleaning Text Node
============================
Takes the raw HTML or PDF text produced by the Crawling Node and returns
a clean, normalised version ready for chunking.

Removes:   HTML/CSS/JS, navigation, headers, footers, references,
           bibliography, figure/table captions, ad text, broken lines,
           duplicate whitespace, empty paragraphs.

Normalises: Unicode, spacing, paragraph boundaries.

Keeps:     Mathematical equations, useful tables, strategy descriptions,
           parameter values.
"""

import re
import unicodedata
import logging
from typing import Dict, Any

import html2text
from bs4 import BeautifulSoup

from state import PaperState

logger = logging.getLogger(__name__)

# ── Regex patterns ─────────────────────────────────────────────────────────────

# Sections we want to DROP entirely
_DROP_SECTION_HEADERS = re.compile(
    r"^\s*(references|bibliography|acknowledgements?|acknowledgments?|"
    r"appendix|footnotes?|about the authors?)\s*$",
    re.IGNORECASE | re.MULTILINE,
)

# Figure / table captions
_CAPTION_PATTERN = re.compile(
    r"(figure|fig\.|table|exhibit|panel)\s+\d+[\.\:].*?(\n|$)",
    re.IGNORECASE,
)

# Broken hyphenated line endings (word- \n word  →  word word)
_HYPHEN_BREAK = re.compile(r"-\s*\n\s*([a-z])", re.MULTILINE)

# Multiple blank lines → single blank line
_MULTI_BLANK = re.compile(r"\n{3,}")

# Trailing / leading whitespace per line
_TRAILING_SPACES = re.compile(r"[ \t]+$", re.MULTILINE)

# Very short "lines" that are usually noise (< 4 chars) but keep math
_SHORT_LINE = re.compile(r"^\s{0,4}.{1,3}\s*$", re.MULTILINE)

# URLs embedded in text
_URL_PATTERN = re.compile(r"https?://\S+")

# Page number artefacts:  "Page 1 of 42" / "- 3 -"
_PAGE_NUMBER = re.compile(r"(page\s+\d+\s+of\s+\d+|\-\s*\d+\s*\-)", re.IGNORECASE)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _strip_html(raw: str) -> str:
    """Convert HTML to plain text, removing all markup."""
    soup = BeautifulSoup(raw, "lxml")

    # Remove non-content tags
    for tag in soup(["script", "style", "noscript", "nav", "header",
                     "footer", "aside", "form", "button", "iframe",
                     "meta", "link", "img", "svg", "figure"]):
        tag.decompose()

    # html2text gives cleaner body text than soup.get_text()
    h = html2text.HTML2Text()
    h.ignore_links      = True
    h.ignore_images     = True
    h.ignore_tables     = False   # keep table content
    h.body_width        = 0       # no hard line wraps
    h.unicode_snob      = True
    return h.handle(str(soup))


def _remove_references_section(text: str) -> str:
    """
    Identify the start of the References / Bibliography section and
    truncate everything after it.
    """
    match = _DROP_SECTION_HEADERS.search(text)
    if match:
        return text[: match.start()]
    return text


def _normalise_unicode(text: str) -> str:
    """NFKC normalisation covers ligatures, soft-hyphens, etc."""
    return unicodedata.normalize("NFKC", text)


def _fix_hyphen_breaks(text: str) -> str:
    return _HYPHEN_BREAK.sub(r"\1", text)


def _remove_captions(text: str) -> str:
    return _CAPTION_PATTERN.sub("", text)


def _remove_page_numbers(text: str) -> str:
    return _PAGE_NUMBER.sub("", text)


def _remove_urls(text: str) -> str:
    return _URL_PATTERN.sub("", text)


def _collapse_whitespace(text: str) -> str:
    text = _TRAILING_SPACES.sub("", text)
    text = _MULTI_BLANK.sub("\n\n", text)
    return text.strip()


def _is_html(raw: str) -> bool:
    lower = raw[:2000].lower()
    return "<html" in lower or "<!doctype" in lower or "<body" in lower


# ── Main Node Function ─────────────────────────────────────────────────────────

def cleaning_node(state: PaperState) -> Dict[str, Any]:
    """
    LangGraph Node – Cleaning.

    Converts raw HTML or PDF text into clean, normalised prose
    ready for semantic chunking.
    """
    raw      = state.get("raw_content", "")
    paper_url = state.get("current_paper_url", "")

    print(f"\n[Cleaning Node] 🧹 Cleaning text for: {paper_url}")

    if not raw:
        logger.warning("No raw content to clean for %s", paper_url)
        return {"clean_text": "", "error_message": "No raw content available"}

    # 1. Strip HTML if needed
    if _is_html(raw):
        text = _strip_html(raw)
    else:
        text = raw   # already plain text (PDF extraction)

    # 2. Unicode normalisation
    text = _normalise_unicode(text)

    # 3. Fix broken hyphenated line endings
    text = _fix_hyphen_breaks(text)

    # 4. Remove References / Bibliography section
    text = _remove_references_section(text)

    # 5. Remove figure / table captions
    text = _remove_captions(text)

    # 6. Remove page numbers
    text = _remove_page_numbers(text)

    # 7. Remove embedded URLs
    text = _remove_urls(text)

    # 8. Collapse whitespace / empty paragraphs
    text = _collapse_whitespace(text)

    # Sanity check: if we shrank to almost nothing, something went wrong
    if len(text) < 200:
        logger.warning("Clean text suspiciously short (%d chars) for %s", len(text), paper_url)

    print(f"[Cleaning Node] ✅ Clean text: {len(text):,} chars "
          f"(from {len(raw):,} raw chars, "
          f"{100*len(text)/max(len(raw),1):.0f}% retained)")

    return {"clean_text": text, "error_message": None}
