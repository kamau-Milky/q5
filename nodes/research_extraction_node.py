"""
Node 4 – Research Extraction Node  (Anthropic Claude Haiku 5.5)
==============================================================
Receives the full paper text as a SINGLE chunk from Chunk Node and uses
Claude Haiku 5.5 to extract the complete trading strategy in ONE LLM call per paper.

Key design
----------
  • One chunk = one paper = one LLM request (no per-paragraph splitting).
  • Output format is a FLEXIBLE JSON object that mirrors the actual
    structure of the strategy rather than a fixed schema with null-padded
    fields.
  • The LLM is instructed to build only the keys that the paper actually
    describes, following the provided strategy-type examples.
  • No hallucination / no invention policy is strictly enforced.

Strategy categories identified and marked:
  1. technical: Pure technical analysis (OHLCV, indicators, candlesticks). Tag: (Technical)
  2. level_2_data: Level 2 market data / order book strategies (CVD, order cancellation, market making, liquidity walls). Tag: (Level 2 Data)
  3. fundamental: Analysis of underlying economic/financial conditions (earnings, revenue, profitability, inventory). Tag: (Fundamental)
  4. macro: Economy-wide factors, interest rates, inflation, central bank policies (CPI, PCE, yield curve). Tag: (Macro)
"""

import os
import sys
import json
import logging
import textwrap
import time
import random
from typing import Dict, Any, List, Tuple, Optional

# Ensure UTF-8 stdout/stderr on Windows console
if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
if hasattr(sys.stderr, "reconfigure"):
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

import anthropic
from dotenv import load_dotenv

from state import PaperState
from nodes.paper_identity_db import register_paper

load_dotenv()
logger = logging.getLogger(__name__)

# ── Configure Anthropic Claude ────────────────────────────────────────────────
_API_KEY        = os.getenv("ANTHROPIC_API_KEY", "") or os.getenv("CLAUDE_API_KEY", "")
_MODEL_NAME     = os.getenv("ANTHROPIC_MODEL", "claude-haiku-5-5")
_MAX_OUT_TOKENS = int(os.getenv("ANTHROPIC_MAX_TOKENS", "8192"))


# ── System Prompt ──────────────────────────────────────────────────────────────
SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert quantitative finance researcher.
    Your task is to extract structured information from academic research papers
    about financial trading strategies.

    STRICT RULES:
    1. Extract ONLY information that is explicitly stated in the paper.
    2. NEVER invent, guess, or hallucinate any values.
    3. Omit any key for which no information exists in the paper — do NOT
       write null, "unspecified", or empty placeholders.  Only include keys
       that have real extracted values.
    4. For numbers, use the exact values from the paper.
    5. For rules, quote or closely paraphrase the paper.
    6. Be precise and concise.

    You must respond with valid JSON ONLY. No markdown fences, no commentary.
""").strip()


# ── Pre-Screening System Prompt (Lightweight Classification) ───────────────────
PRE_SCREEN_SYSTEM_PROMPT = textwrap.dedent("""
    You are an expert quantitative finance researcher and strategy classifier.
    Your task is to determine whether an academic research paper describes an actionable trading strategy
    belonging to EXACTLY ONE of the following 4 target categories:

    1. "technical" (Pure Technical Analysis):
       Relies on OHLCV, indicators (SMA, EMA, RSI, MACD, Bollinger Bands, ATR, etc.), candlesticks, chart patterns, price momentum.
       (NO order book / Level 2, NO earnings/balance sheets, NO macro releases).

    2. "level_2_data" (Level 2 Market Data / Microstructure):
       Uses order book depth, tick-level order flow, cumulative volume delta (CVD), order cancellations, bid/ask cancellation shock, market making, liquidity walls/gaps.

    3. "fundamental" (Fundamental Analysis):
       Uses financial statements, earnings/revenue growth, valuation metrics (P/E, ROE, ROIC), supply/demand data, or inventory changes (e.g. crude oil inventory reports).

    4. "macro" (Macroeconomic Analysis):
       Uses economy-wide indicators: inflation (CPI, Core CPI, PCE), central bank rate decisions/FOMC, sovereign yield curves, monetary policy surprises.

    CRITICAL RULE:
    If the paper does NOT describe an actionable trading strategy belonging to one of these 4 categories — for example, if it is:
    - Corporate finance, ESG, governance, executive compensation
    - General macroeconomic theory or econometrics with NO specific trading strategy
    - Portfolio optimization theory / CAPM / factor theory without an actionable trading strategy
    - Cryptocurrency market sentiment, surveys, general blockchain discussions
    - Option pricing math without an empirical trading strategy
    - Any other topic not in the 4 target categories above ("other")
    Then you MUST classify it as "other" and set is_target_strategy to false.

    Respond with JSON ONLY in this format:
    {
      "is_target_strategy": true | false,
      "category": "technical" | "level_2_data" | "fundamental" | "macro" | "other",
      "reason": "Brief 1-sentence reason"
    }
""").strip()


# ── Full-Paper Extraction Prompt ──────────────────────────────────────────────
FULL_PAPER_PROMPT_TEMPLATE = textwrap.dedent("""
    Below is the COMPLETE TEXT of a research paper.

    --- PAPER START ---
    {paper_text}
    --- PAPER END ---

    Basic metadata collected during crawling:
    {metadata_json}

    Extract ALL trading strategy information present in this paper.
    Return a single, complete, de-duplicated JSON object containing ONLY the
    keys for which you found explicit information. Do NOT include keys with
    empty, null, or invented values.

    CRITICAL REQUIREMENT — 4 TARGET STRATEGY CATEGORIES ONLY:
    We ONLY extract and summarize trading strategies that strictly fall into ONE of these 4 categories:
      1. "technical" (Pure Technical Analysis: OHLCV, indicators, candlesticks, price action)
      2. "level_2_data" (Order book, market depth, order flow, cumulative volume delta, liquidity walls)
      3. "fundamental" (Earnings growth, revenue, profitability, inventory changes, supply/demand)
      4. "macro" (Inflation, CPI/PCE surprise, central bank policy, interest rates, yield curve)

    If the paper does NOT describe an actionable trading strategy belonging to one of these 4 categories
    (e.g., if it is "other", corporate finance, general economics, portfolio theory without specific rules, ESG, etc.),
    DO NOT summarize or extract it. Return an empty JSON object: {{}}

    Possible keys you might include (use only what applies):
      strategy_category ("technical" | "level_2_data" | "fundamental" | "macro"),
      strategy_type, strategy_name,
      is_technical_analysis, is_level_2_data, is_fundamental, is_macro,
      asset_class, market, timeframe,
      indicators (list of objects),
      order_book_features (object, for Level 2 data strategies),
      fundamental_metrics (list, for fundamental strategies),
      macro_indicators (list, for macro strategies),
      entry (object describing entry conditions),
      exit (object describing exit conditions),
      risk_management (object),
      position_sizing,
      stop_loss, take_profit,
      parameters (object with named parameter values),
      news_event (object, for news-based strategies),
      factors (list, for factor-based strategies),
      signals (list),
      holding_period,
      assets (object or list),
      backtest_period, data_source,
      results (object with performance metrics),
      authors, year, title, journal, abstract

    If the paper contains no trading strategy content or is not one of the 4 target categories, return an empty object: {{}}
""").strip()


# ── Final Synthesis Prompt ─────────────────────────────────────────────────────
SYNTHESIS_PROMPT_TEMPLATE = textwrap.dedent("""
    You have read {total_chunks} chunks from a trading-strategy research paper.
    Below is the accumulated partial extraction from all chunks:

    --- PARTIAL EXTRACTIONS ---
    {partial_json}
    --- END PARTIAL EXTRACTIONS ---

    Basic metadata collected during crawling:
    {metadata_json}

    Synthesise a SINGLE, COMPLETE, de-duplicated extraction.
    Use ONLY the information present in the extractions above.
    Do NOT add or invent anything.

    Rules for the output format:
    1.  Build the JSON structure to match what the paper describes.
        There is NO fixed schema — only include keys with real information.
    2.  Omit any key for which no information was extracted.
    3.  Arrange the keys logically for the strategy type.

    The output MUST include at minimum:
      - "title"             (from paper or metadata)
      - "strategy_type"     (specific mechanism/name, e.g. moving_average_crossover, cumulative_volume_delta, order_cancellation_imbalance, earnings_growth, cpi_surprise)
      - "strategy_category" (MUST be one of: "technical", "level_2_data", "fundamental", "macro")
      - "is_technical_analysis" (true if strategy_category is "technical", else false)

    CRITICAL — TARGET STRATEGIES ONLY:
    If the strategy does not strictly belong to one of the 4 target categories:
    "technical", "level_2_data", "fundamental", or "macro",
    do NOT extract or summarize it. Return an empty JSON object: {{}}

    ── STRATEGY CLASSIFICATION AND TYPING ──
    You MUST classify the strategy into exactly ONE of the following 4 categories:

    1. "technical" (Pure Technical Analysis):
       Relies EXCLUSIVELY on:
       • Raw OHLCV data (Open, High, Low, Close, Volume)
       • Candlestick patterns (e.g., doji, hammer, engulfing, morning star)
       • Time-based filters/signals (e.g., time-of-day, day-of-week)
       • Price-derived indicators (e.g., SMA/EMA, RSI, MACD, Bollinger Bands, ATR, stochastic, support/resistance, chart patterns)
       Does NOT use order book/depth (Level 2), financial statements/earnings, macroeconomic releases, or alternative data.

    2. "level_2_data" (Level 2 Market Data Strategy):
       Trading strategies that use Level 2 market data (the order book, market depth, tick-level order flow) rather than relying only on OHLC candles, indicators, and price movements.
       Key concepts and examples include:
       • Order Cancellation Imbalance: Compare cancellation activity on the bid and ask sides.
       • Bid Cancellation Shock: Detect a sudden wave of cancellations on the bid side.
       • Cumulative Volume Delta (CVD): Compare volume executed by aggressive buyers and sellers.
       • Volume Delta Momentum: Trade when cumulative volume delta accelerates.
       • Volume Delta Divergence: Detect disagreement between price and cumulative volume delta.
       • Basic Market Making: Place buy and sell limit orders around an estimated fair price.
       • Inventory-Neutral Market Making: Adjust quotes to control the accumulated position.
       • Liquidity Wall Rejection: Look for price rejection near a large concentration of displayed orders.
       • Liquidity Wall Breakout: Trade a breakout after a large displayed liquidity wall disappears or is consumed.
       • Liquidity Wall Absorption: Detect substantial aggressive trading against a wall without much price movement.
       • Liquidity Gap Trading: Identify thinly populated price levels where price might move rapidly.

    3. "fundamental" (Fundamental Analysis Strategy):
       Fundamental analysis is a method of evaluating an asset using information about its underlying economic or financial condition to determine whether it is undervalued, overvalued, or likely to change in value.
       Key concepts and examples include:
       • Earnings Growth: Buy a stock when its earnings grow consistently.
       • Revenue Growth: Buy companies whose sales are increasing.
       • Profitability: Select companies with strong and sustainable profits (e.g., ROE, ROIC, profit margins).
       • Interest-Rate Differential: Evaluate currencies according to differences in interest rates (carry trade).
       • Supply and Demand: Buy a commodity when demand strengthens relative to supply.
       • Inventory Changes: Evaluate oil or commodity price movements following unexpected inventory changes (e.g. EIA reports).
       • Employment Data: Evaluate currency reactions to employment reports (e.g., Non-Farm Payrolls).
       • Economic Growth: Prefer currencies supported by stronger economic performance, when other conditions agree.

    4. "macro" (Macroeconomic Strategy):
       Macroeconomic analysis is the study of how economic conditions, government policies, interest rates, inflation, employment, and other economy-wide factors affect financial markets.
       Key concepts and examples include:
       • CPI Surprise: Trade when inflation differs significantly from market expectations.
       • Core CPI Surprise: Trade unexpected changes in underlying consumer inflation.
       • PCE Inflation Surprise: Trade unexpected changes in US PCE inflation.
       • Inflation Acceleration: Identify periods when inflation is rising faster.
       • Inflation Deceleration: Identify periods when inflation growth is slowing.
       • Monetary Policy / Central Bank: Trade rate decisions, FOMC announcements, dot plots, quantitative easing/tightening.
       • Sovereign Yield Curves: Trade based on yield curve slope, inversions, steepeners, flatteners.

    Required fields for classification:
      "strategy_category": "technical" | "level_2_data" | "fundamental" | "macro"
      "is_technical_analysis": true (if technical) | false (if level_2_data, fundamental, or macro)

    Examples of well-formed outputs for each category:

    Example 1 — Technical (MA crossover, PURE TECHNICAL):
    {{
      "title": "A Moving Average Momentum Strategy for Equity Markets",
      "authors": ["Jane Doe", "John Smith"],
      "year": "2022",
      "strategy_category": "technical",
      "strategy_type": "moving_average_crossover",
      "is_technical_analysis": true,
      "asset_class": "equities",
      "timeframe": "daily",
      "indicators": [
        {{"type": "moving_average", "kind": "SMA", "fast_period": 20, "slow_period": 50}}
      ],
      "entry": {{
        "condition": "fast_ma crosses above slow_ma",
        "action": "buy"
      }},
      "exit": {{
        "condition": "fast_ma crosses below slow_ma",
        "action": "sell"
      }},
      "results": {{
        "sharpe_ratio": 1.34,
        "max_drawdown": "12%",
        "cagr": "9.2%"
      }},
      "summary": "A daily SMA crossover (20/50) applied to large-cap US equities relying purely on OHLC prices."
    }}

    Example 2 — Level 2 Data Strategy (Cumulative Volume Delta Divergence & Order Cancellation):
    {{
      "title": "High-Frequency Order Book Dynamics and Cumulative Volume Delta",
      "authors": ["David Miller", "Elena Rostova"],
      "year": "2023",
      "strategy_category": "level_2_data",
      "strategy_type": "volume_delta_divergence",
      "is_technical_analysis": false,
      "asset_class": "futures",
      "market": "E-mini S&P 500",
      "timeframe": "tick_level",
      "order_book_features": {{
        "depth_levels": 10,
        "signals": ["cumulative_volume_delta", "order_cancellation_imbalance", "bid_cancellation_shock"]
      }},
      "entry": {{
        "condition": "Price prints higher high but Cumulative Volume Delta fails to confirm with elevated bid cancellation shock",
        "action": "sell_short"
      }},
      "exit": {{
        "condition": "Liquidity wall absorption or target reached",
        "action": "buy_to_cover"
      }},
      "results": {{
        "sharpe_ratio": 2.1,
        "win_rate": "64%"
      }},
      "summary": "Level 2 order book strategy detecting divergence between price action and cumulative aggressive volume delta."
    }}

    Example 3 — Fundamental Strategy (Earnings & Revenue Growth):
    {{
      "title": "Consistent Earnings Growth and Long-Term Equity Outperformance",
      "authors": ["Alice Chen", "Robert Vance"],
      "year": "2021",
      "strategy_category": "fundamental",
      "strategy_type": "earnings_growth",
      "is_technical_analysis": false,
      "asset_class": "equities",
      "fundamental_metrics": [
        "consecutive_quarterly_eps_growth",
        "revenue_growth_yoy",
        "profitability_roic"
      ],
      "entry": {{
        "condition": "EPS grows >15% YoY for 4 consecutive quarters and operating profit margin expands",
        "action": "buy",
        "rebalance_frequency": "quarterly"
      }},
      "exit": {{
        "condition": "Quarterly earnings growth falls below 5% or ROIC deteriorates",
        "action": "sell"
      }},
      "results": {{
        "cagr": "14.8%",
        "sharpe_ratio": 1.15
      }},
      "summary": "Fundamental strategy buying companies with sustained earnings and revenue expansion based on financial reports."
    }}

    Example 4 — Macro Strategy (CPI Inflation Surprise):
    {{
      "title": "Monetary Surprises and Asset Allocation Post-CPI Releases",
      "authors": ["Marcus Sterling"],
      "year": "2024",
      "strategy_category": "macro",
      "strategy_type": "cpi_surprise",
      "is_technical_analysis": false,
      "asset_class": "fixed_income_and_fx",
      "macro_indicators": [
        "headline_cpi_surprise",
        "core_cpi_surprise",
        "pce_inflation_surprise"
      ],
      "entry": {{
        "condition": "Core CPI surprise exceeds consensus expectation by +0.2% or more",
        "action": "short 2Y Treasury futures and long USD",
        "timing": "immediately_after_data_release"
      }},
      "exit": {{
        "holding_period": "24_hours",
        "action": "close_position"
      }},
      "results": {{
        "win_rate": "58%",
        "profit_factor": 1.7
      }},
      "summary": "Macroeconomic strategy trading asset price adjustments following CPI and PCE inflation release surprises."
    }}

    Now produce the synthesised JSON for THIS paper:
""").strip()


# ── Strategy Classification Configuration & Tagging Helpers ───────────────────

STRATEGY_CATEGORY_CONFIG: Dict[str, Dict[str, Any]] = {
    "technical": {
        "tag": " (Technical)",
        "label": "🔬 TECHNICAL",
        "display_name": "Technical",
        "aliases": [
            "technical", "technical_analysis", "pure_technical", "technical analysis",
            "ta", "chartist", "candlestick", "ohlcv", "price_action", "chart_patterns"
        ],
    },
    "level_2_data": {
        "tag": " (Level 2 Data)",
        "label": "📊 LEVEL 2 DATA",
        "display_name": "Level 2 Data",
        "aliases": [
            "level_2_data", "level_2", "level2", "level 2", "level 2 data",
            "level 2 data strategy", "level_2_data_strategy", "order_book",
            "orderbook", "market_depth", "microstructure", "cvd",
            "order_flow", "depth_of_market", "dom", "limit_order_book",
            "cumulative_volume_delta", "order_cancellation", "order_cancellation_imbalance",
            "bid_cancellation_shock", "volume_delta_momentum", "volume_delta_divergence",
            "basic_market_making", "inventory_neutral_market_making",
            "liquidity_wall_rejection", "liquidity_wall_breakout",
            "liquidity_wall_absorption", "liquidity_gap_trading", "market_making"
        ],
    },
    "fundamental": {
        "tag": " (Fundamental)",
        "label": "📈 FUNDAMENTAL",
        "display_name": "Fundamental",
        "aliases": [
            "fundamental", "fundamental_analysis", "fundamental analysis",
            "fundamentals", "value", "earnings", "valuation", "financial_statement",
            "revenue_growth", "earnings_growth", "profitability",
            "interest_rate_differential", "supply_and_demand", "inventory_changes",
            "employment_data", "economic_growth", "pe_ratio", "balance_sheet"
        ],
    },
    "macro": {
        "tag": " (Macro)",
        "label": "🌐 MACRO",
        "display_name": "Macro",
        "aliases": [
            "macro", "macroeconomic", "macro_strategies", "macro strategies",
            "macroeconomics", "global_macro", "macro_strategy",
            "cpi_surprise", "core_cpi_surprise", "pce_inflation_surprise",
            "inflation_acceleration", "inflation_deceleration",
            "cpi", "inflation", "central_bank", "fomc", "yield_curve"
        ],
    },
}

ALL_KNOWN_TAGS = [cfg["tag"] for cfg in STRATEGY_CATEGORY_CONFIG.values()]
TARGET_STRATEGY_CATEGORIES = list(STRATEGY_CATEGORY_CONFIG.keys())


def classify_and_tag_strategy(
    extracted_data: Dict[str, Any],
    fallback_title: str = "",
) -> Tuple[str, str]:
    """
    Classify the strategy into one of 4 primary categories:
      1. technical: Pure technical analysis relying on OHLCV, indicators, candlesticks. Tag: ' (Technical)'
      2. level_2_data: Strategies using Level 2 market data (order book, market depth, CVD, etc.). Tag: ' (Level 2 Data)'
      3. fundamental: Analysis of underlying economic/financial health (earnings, revenue, balance sheets). Tag: ' (Fundamental)'
      4. macro: Study of economy-wide factors (CPI, PCE inflation, central bank rates, yield curves). Tag: ' (Macro)'

    Appends the specific tag to the strategy title and normalizes classification fields in extracted_data.
    """
    if not extracted_data:
        return ("unknown", fallback_title)

    # 1. Inspect explicit strategy_category from LLM
    raw_cat = str(extracted_data.get("strategy_category", "")).strip().lower()
    norm_cat = raw_cat.replace("-", "_").replace(" ", "_")

    category = None
    for cat_key, cfg in STRATEGY_CATEGORY_CONFIG.items():
        if norm_cat == cat_key or norm_cat in cfg["aliases"]:
            category = cat_key
            break

    # 2. Check boolean flags if category not determined yet
    if not category:
        if extracted_data.get("is_level_2_data") is True:
            category = "level_2_data"
        elif extracted_data.get("is_macro") is True:
            category = "macro"
        elif extracted_data.get("is_fundamental") is True:
            category = "fundamental"
        elif extracted_data.get("is_technical_analysis") is True:
            category = "technical"

    # 3. Check strategy_type / strategy_name / summary keywords if still ambiguous
    if not category:
        type_str = str(
            extracted_data.get("strategy_type", "")
            + " " + extracted_data.get("strategy_name", "")
            + " " + extracted_data.get("summary", "")
        ).lower()

        # Check Level 2 data keywords first (order book, cancellations, CVD, etc.)
        l2_keywords = [
            "order book", "level 2", "level-2", "cancellation", "cumulative volume delta",
            "volume delta", "market making", "liquidity wall", "liquidity gap",
            "limit order", "depth of market", "order flow", "bid-ask spread", "tick-level"
        ]
        macro_keywords = [
            "cpi", "pce", "inflation", "macro", "macroeconomic", "central bank",
            "federal reserve", "fomc", "yield curve", "gdp"
        ]
        fundamental_keywords = [
            "earnings growth", "revenue growth", "profitability", "balance sheet",
            "financial condition", "p/e ratio", "ebitda", "roic", "roe", "inventory changes",
            "undervalued", "overvalued", "fundamental"
        ]
        technical_keywords = [
            "candlestick", "moving average", "rsi", "macd", "bollinger",
            "technical analysis", "ohlcv", "support and resistance", "chart pattern"
        ]

        if any(kw in type_str for kw in l2_keywords):
            category = "level_2_data"
        elif any(kw in type_str for kw in macro_keywords):
            category = "macro"
        elif any(kw in type_str for kw in fundamental_keywords):
            category = "fundamental"
        elif any(kw in type_str for kw in technical_keywords):
            category = "technical"
        else:
            category = raw_cat or "other"

    # 4. Standardize fields in extracted_data
    extracted_data["strategy_category"] = category
    extracted_data["is_technical_analysis"] = (category == "technical")
    extracted_data["is_level_2_data"] = (category == "level_2_data")
    extracted_data["is_fundamental"] = (category == "fundamental")
    extracted_data["is_macro"] = (category == "macro")

    # 5. Extract and clean title
    raw_title = (
        extracted_data.get("title")
        or extracted_data.get("basic_info", {}).get("title")
        or fallback_title
        or ""
    ).strip()

    clean_title = raw_title
    for known_tag in ALL_KNOWN_TAGS:
        if clean_title.endswith(known_tag):
            clean_title = clean_title[:-len(known_tag)].strip()
            break

    # 6. Apply strategy tag to title if category is recognized
    if category in STRATEGY_CATEGORY_CONFIG and clean_title:
        tag = STRATEGY_CATEGORY_CONFIG[category]["tag"]
        tagged_title = f"{clean_title}{tag}"
    else:
        tagged_title = clean_title

    # Update title in extracted_data
    if "title" in extracted_data or not extracted_data.get("basic_info"):
        extracted_data["title"] = tagged_title
    if "basic_info" in extracted_data and isinstance(extracted_data["basic_info"], dict):
        extracted_data["basic_info"]["title"] = tagged_title

    # Console logging of the tag
    if category in STRATEGY_CATEGORY_CONFIG:
        disp = STRATEGY_CATEGORY_CONFIG[category]["display_name"]
        print(f"   [{disp} Tag] Tagged as {disp}: {tagged_title[:70]}")

    return category, tagged_title


# ── Anthropic Claude Helper ───────────────────────────────────────────────────

def _get_retry_wait(exc: Exception) -> float:
    """
    Determine how long to wait after a rate-limit error.

    Strategy:
    1. Read retry-after or retry-after-ms header if attached to Anthropic response.
    2. Fall back to 30 seconds if no header is available.
    3. Add 2–5 s of random jitter to avoid burst synchronization.
    """
    FALLBACK_SECONDS = 30
    JITTER_RANGE     = (2, 5)

    wait = FALLBACK_SECONDS

    try:
        headers = (
            getattr(getattr(exc, "response", None), "headers", None)
            or getattr(exc, "headers", None)
            or {}
        )
        for key in ("retry-after-ms", "Retry-After-Ms"):
            if key in headers:
                wait = max(float(headers[key]) / 1000.0 + 1.0, wait)
                break
        else:
            for key in ("retry-after", "Retry-After"):
                if key in headers:
                    wait = max(float(headers[key]) + 1.0, wait)
                    break
    except Exception:
        pass

    jitter = random.uniform(*JITTER_RANGE)
    return wait + jitter


def _call_claude(
    prompt: str,
    system: Optional[str] = None,
    max_tokens: Optional[int] = None,
) -> str:
    """Call Claude Haiku via Anthropic API and return the raw text response.

    Rate-limit handling:
      • Catches 429 / RateLimitError.
      • Reads server retry headers if available.
      • Adds random jitter.
      • Retries up to MAX_RETRIES times before re-raising.
    """
    MAX_RETRIES = 2

    client = anthropic.Anthropic(api_key=_API_KEY)
    sys_prompt = system if system is not None else SYSTEM_PROMPT
    limit_tokens = max_tokens if max_tokens is not None else _MAX_OUT_TOKENS

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = client.messages.create(
                model=_MODEL_NAME,
                system=sys_prompt,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                max_tokens=limit_tokens,
            )
            text_blocks = [
                block.text for block in response.content
                if getattr(block, "type", "") == "text" or hasattr(block, "text")
            ]
            return "".join(text_blocks).strip()
        except Exception as exc:
            err_str = f"{type(exc).__name__}: {str(exc)}".lower()
            is_rate_limit = (
                "429" in err_str
                or "ratelimit" in err_str
                or "rate_limit" in err_str
                or "rate limit" in err_str
                or "quota" in err_str
                or "too many requests" in err_str
            )
            if is_rate_limit and attempt < MAX_RETRIES:
                wait = _get_retry_wait(exc)
                print(
                    f"\n   ⏳ Rate limit hit (attempt {attempt}/{MAX_RETRIES}). "
                    f"Waiting {wait:.1f}s (server window + jitter) …",
                    flush=True,
                )
                print(f"      [Detail]: {str(exc)}", flush=True)
                time.sleep(wait)
                continue
            # Non-rate-limit error, or all retries exhausted → re-raise
            print(f"\n   ❌ Unrecoverable error or max retries reached: {str(exc)}")
            raise


# Backwards compatibility alias
_call_gemini = _call_claude


def _parse_json_safely(text: str) -> Dict[str, Any]:
    """
    Attempt to parse JSON from LLM output.
    Handles markdown code fences and common artefacts.
    """
    text = text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        import re
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            try:
                return json.loads(match.group())
            except json.JSONDecodeError:
                pass
        logger.warning("Could not parse LLM output as JSON. Raw output:\n%s", text[:500])
        return {}



# ── Pre-Screening Helper ───────────────────────────────────────────────────────

def pre_screen_paper(
    title: str = "",
    abstract: str = "",
    full_text_snippet: str = "",
) -> Tuple[bool, str, str]:
    """
    Fast, token-efficient pre-screening check to determine if the paper lies
    within the 4 target strategies:
      1. technical
      2. level_2_data
      3. fundamental
      4. macro

    Returns:
      (is_target: bool, category: str, reason: str)

    If False, the paper is dropped immediately to avoid token usage
    (the full paper is never sent to the LLM for summarization/extraction).
    """
    clean_title = (title or "").strip()
    clean_abstract = (abstract or "").strip()

    if clean_abstract and len(clean_abstract) >= 120:
        content_snippet = f"Title: {clean_title}\n\nAbstract:\n{clean_abstract}"
    else:
        # Fall back to title + first 2500 chars of paper text (contains title, abstract, intro)
        snippet = (full_text_snippet or "").strip()[:2500]
        content_snippet = f"Title: {clean_title}\n\nPaper excerpt:\n{snippet}"

    prompt = f"Examine this paper and classify its trading strategy:\n\n{content_snippet}\n\nRespond with JSON ONLY."

    raw = _call_claude(prompt, system=PRE_SCREEN_SYSTEM_PROMPT, max_tokens=256)
    parsed = _parse_json_safely(raw)

    raw_cat = str(parsed.get("category", "")).strip().lower().replace("-", "_").replace(" ", "_")
    reason = str(parsed.get("reason", "")).strip()

    norm_category = "other"
    for cat_key, cfg in STRATEGY_CATEGORY_CONFIG.items():
        if raw_cat == cat_key or raw_cat in cfg.get("aliases", []):
            norm_category = cat_key
            break

    is_target_bool = parsed.get("is_target_strategy")
    if is_target_bool is True and norm_category in STRATEGY_CATEGORY_CONFIG:
        is_target = True
    elif is_target_bool is False or norm_category not in STRATEGY_CATEGORY_CONFIG:
        is_target = False
    else:
        is_target = (norm_category in STRATEGY_CATEGORY_CONFIG)

    return is_target, norm_category, reason


# ── Main Node Function ─────────────────────────────────────────────────────────

def research_extraction_node(state: PaperState) -> Dict[str, Any]:
    """
    LangGraph Node – Research Extraction (Claude Haiku 5.5).

    Two-stage architecture:
      1. Pre-screening: Fast classification on title/abstract/intro using small
         tokens to determine if the paper lies within the 4 target strategies:
         (technical, level_2_data, fundamental, macro).
         If NOT, the paper is DROPPED immediately (no full-text summarization).
      2. Full Extraction: If approved, extracts complete trading strategy facts.
         If post-extraction verification shows the strategy is not in the 4 target
         categories, it is dropped and NOT outputted.
    """
    chunks     = state.get("chunks", [])
    basic_meta = state.get("basic_metadata", {})
    paper_url  = state.get("current_paper_url", "")

    print(f"\n[Research Extraction Node] 🤖 Processing: {paper_url}")
    print(f"   Using model: {_MODEL_NAME}")
    print(f"   Chunks received: {len(chunks)} (expected 1 – full paper)")

    if not chunks:
        return {
            "extracted_data": {},
            "error_message": "No chunks to extract from",
        }

    if not _API_KEY:
        return {
            "extracted_data": {},
            "error_message": "ANTHROPIC_API_KEY not set in environment",
        }

    full_text = "\n\n".join(chunks)

    # ── Step 1: Pre-screen strategy category to avoid token usage ────────────
    # Check if the paper describes one of the 4 target strategies:
    # 1. technical
    # 2. level_2_data
    # 3. fundamental
    # 4. macro
    # If not, drop it immediately without summarizing or extracting the full paper.
    print(f"   [Pre-Screen] Screening paper against 4 target strategy categories …", end=" ", flush=True)
    try:
        is_target, pre_cat, reason = pre_screen_paper(
            title=basic_meta.get("title", ""),
            abstract=basic_meta.get("abstract", ""),
            full_text_snippet=full_text,
        )
    except Exception as exc:
        print(f"⚠️  ({exc})")
        logger.warning("Pre-screen check failed: %s", exc)
        print("   [Identity] ⏭️  NOT registering paper (LLM error – will retry next run)")
        return {
            "extracted_data": {},
            "error_message": f"Pre-screening failed: {exc}",
        }

    if not is_target:
        print("🚫 DROPPED")
        print(f"   [Pre-Screen] Paper does NOT belong to the 4 target strategies.")
        print(f"   Category: '{pre_cat}' | Reason: {reason or 'Not in target categories'}")
        print(f"   ⏭️ DROPPED: Skipping summarization and extraction to avoid token usage.")

        # Register paper identity in DB so future runs skip this non-target paper
        ids = state.get("paper_identifiers", {})
        if ids:
            register_paper(ids, source_url=paper_url)
            print(f"   [Identity] ✅ Registered (dropped non-target paper – won't retry)")

        return {
            "extracted_data": {},
            "error_message": f"Paper dropped: category '{pre_cat}' is not in the 4 target strategies (paper returned empty)",
        }

    print(f"✅ Approved (Category: {pre_cat})")

    # ── Step 2: Full-paper extraction call ───────────────────────────────────
    approx_tokens = len(full_text) // 4
    print(f"   [Extraction] Sending full paper to LLM (~{approx_tokens:,} tokens) …",
          end=" ", flush=True)

    prompt = FULL_PAPER_PROMPT_TEMPLATE.format(
        paper_text=full_text,
        metadata_json=json.dumps(basic_meta, indent=2),
    )

    # Append synthesis/output instructions
    prompt = prompt + "\n\n" + SYNTHESIS_PROMPT_TEMPLATE.format(
        total_chunks=1,
        partial_json="(see paper text above)",
        metadata_json=json.dumps(basic_meta, indent=2),
    )

    try:
        raw           = _call_claude(prompt)
        extracted_data = _parse_json_safely(raw)
        print("✅")
    except Exception as exc:
        print(f"⚠️  ({exc})")
        logger.warning("Full-paper extraction failed: %s", exc)
        # Do NOT register paper identity on LLM error so it can be retried
        print("   [Identity] ⏭️  NOT registering paper (LLM error – will retry next run)")
        return {
            "extracted_data": {},
            "error_message": f"Extraction failed: {exc}",
        }

    # Attach source URL
    extracted_data["source_url"] = paper_url

    # ── Step 3: Strategy Classification and Tagging ───────────────────────────
    fallback_title = state.get("basic_metadata", {}).get("title", "")
    category, tagged_title = classify_and_tag_strategy(extracted_data, fallback_title=fallback_title)

    # ── Enforce 4 Target Categories Post-Extraction ───────────────────────────
    # If the strategy does NOT lie in the 4 target categories (e.g. 'other'),
    # drop it immediately. It will NOT be outputted or saved to the database.
    if category not in STRATEGY_CATEGORY_CONFIG:
        print(f"\n[Research Extraction Node] 🚫 Paper dropped post-extraction:")
        print(f"   Category '{category}' does not lie in the 4 target strategies (technical, level_2_data, fundamental, macro).")
        print(f"   ⏭️ DROPPED: Not outputting to database.")

        ids = state.get("paper_identifiers", {})
        if ids:
            register_paper(ids, source_url=paper_url)
            print(f"   [Identity] ✅ Registered (dropped non-target strategy – won't retry)")

        return {
            "extracted_data": {},
            "error_message": f"Paper dropped: category '{category}' is not in the 4 target strategies (paper returned empty)",
        }

    # Log summary for approved strategy
    strategy_type = extracted_data.get("strategy_type", "unknown")
    cfg = STRATEGY_CATEGORY_CONFIG.get(category)
    label = cfg["label"] if cfg else f"📌 {category.upper()}"
    print(f"[Research Extraction Node] ✅ Done | "
          f"Category: {category} | {label} | Strategy type: {strategy_type} | Title: {str(tagged_title)[:60]}")

    # ── Validate output – fail fast if nothing was extracted ─────────────────
    if not extracted_data or extracted_data == {"source_url": paper_url}:
        # Paper was processed but had no strategy – register so we skip it next time
        ids = state.get("paper_identifiers", {})
        if ids:
            register_paper(ids, source_url=paper_url)
            print(f"   [Identity] ✅ Registered (empty extraction – won't retry)")
        return {
            "extracted_data": {},
            "error_message": "Extraction produced no usable data – paper returned empty",
        }

    # ── Successful extraction – register paper identity ───────────────────────
    ids = state.get("paper_identifiers", {})
    if ids:
        register_paper(ids, source_url=paper_url)
        print(f"   [Identity] ✅ Registered (extraction successful)")

    return {"extracted_data": extracted_data, "error_message": None}
