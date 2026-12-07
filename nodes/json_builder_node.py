"""
Node 5 – JSON Builder Node
===========================
Converts the extracted facts from the Research Extraction Node into a
standardised, fully-typed JSON document that every paper shares.

Guarantees:
  • Every field is present (defaults to null / [] / {} / 0 / "")
  • No field depends on paper-specific quirks
  • Ready for database insertion
"""

import uuid
import logging
from datetime import datetime, timezone
from typing import Dict, Any, List, Optional

from state import PaperState

logger = logging.getLogger(__name__)


# ── Helpers ────────────────────────────────────────────────────────────────────

def _str(val, default: str = "") -> str:
    if val is None:
        return default
    return str(val).strip() or default


def _list(val, default: Optional[List] = None) -> List:
    if default is None:
        default = []
    if val is None:
        return default
    if isinstance(val, list):
        return [str(x).strip() for x in val if x]
    if isinstance(val, str) and val.strip():
        return [val.strip()]
    return default


def _dict(val, default: Optional[Dict] = None) -> Dict:
    if default is None:
        default = {}
    if isinstance(val, dict):
        return val
    return default


def _num(val, default=None):
    if val is None:
        return default
    try:
        f = float(str(val).replace("%", "").strip())
        return f
    except (ValueError, TypeError):
        return default


def _int_or_none(val):
    if val is None:
        return None
    try:
        return int(float(str(val).strip()))
    except (ValueError, TypeError):
        return None


# ── Standardised Schema Builder ────────────────────────────────────────────────

def _build_standard_json(
    data: Dict[str, Any],
    paper_url: str,
    paper_id: str,
) -> Dict[str, Any]:
    """Map extracted_data onto the canonical JSON schema."""

    basic   = _dict(data.get("basic_info"))
    rm      = _dict(data.get("risk_management"))
    bt      = _dict(data.get("backtest_requirements"))
    results = _dict(data.get("results"))
    repro   = _dict(data.get("reproducibility"))
    compl   = _dict(data.get("paper_completeness"))

    return {
        # ── Identity ──────────────────────────────────────────────────────────
        "paper_id":     paper_id,
        "source_url":   _str(data.get("source_url", paper_url)),

        # ── Basic Information ─────────────────────────────────────────────────
        "title":        _str(basic.get("title")),
        "authors":      _list(basic.get("authors")),
        "year":         _str(basic.get("year")),
        "journal":      _str(basic.get("journal")),
        "market":       _str(basic.get("market")),
        "asset_class":  _str(basic.get("asset_class")),
        "timeframe":    _str(basic.get("timeframe")),

        # ── Strategy ──────────────────────────────────────────────────────────
        "strategy_type":    _str(data.get("strategy_type")),
        "strategy_summary": _str(data.get("strategy_description")),

        # ── Indicators & Rules ────────────────────────────────────────────────
        "indicators":   _list(data.get("indicators")),
        "entry_rules":  _list(data.get("entry_rules")),
        "exit_rules":   _list(data.get("exit_rules")),

        # ── Parameters ────────────────────────────────────────────────────────
        "parameters": _dict(data.get("parameters")),

        # ── Assumptions ───────────────────────────────────────────────────────
        "assumptions": _list(data.get("assumptions")),

        # ── Risk Management ───────────────────────────────────────────────────
        "risk_management": {
            "position_sizing":      _str(rm.get("position_sizing")),
            "max_risk_per_trade":   _str(rm.get("max_risk_per_trade")),
            "portfolio_constraints":_str(rm.get("portfolio_constraints")),
            "capital_allocation":   _str(rm.get("capital_allocation")),
        },

        # ── Backtest Requirements ─────────────────────────────────────────────
        "backtest_requirements": {
            "data_required":    _str(bt.get("data_required")),
            "timeframe":        _str(bt.get("timeframe")),
            "commission":       _str(bt.get("commission")),
            "spread":           _str(bt.get("spread")),
            "slippage":         _str(bt.get("slippage")),
            "lookback_period":  _str(bt.get("lookback_period")),
            "assets":           _list(bt.get("assets")),
        },

        # ── Results ───────────────────────────────────────────────────────────
        "results": {
            "net_profit":    _num(results.get("net_profit")),
            "sharpe_ratio":  _num(results.get("sharpe_ratio")),
            "win_rate":      _num(results.get("win_rate")),
            "max_drawdown":  _num(results.get("max_drawdown")),
            "profit_factor": _num(results.get("profit_factor")),
            "cagr":          _num(results.get("cagr")),
        },

        # ── Reproducibility ───────────────────────────────────────────────────
        "reproducibility": {
            "score":  _int_or_none(repro.get("score")) or 0,
            "reason": _str(repro.get("reason")),
        },

        # ── Completeness ──────────────────────────────────────────────────────
        "paper_completeness": {
            "entry_rules_pct":      _int_or_none(compl.get("entry_rules_pct")) or 0,
            "exit_rules_pct":       _int_or_none(compl.get("exit_rules_pct")) or 0,
            "risk_management_pct":  _int_or_none(compl.get("risk_management_pct")) or 0,
            "backtest_pct":         _int_or_none(compl.get("backtest_pct")) or 0,
            "overall_pct":          _int_or_none(compl.get("overall_pct")) or 0,
            "missing_information":  _list(compl.get("missing_information")),
        },

        # ── Reusable Ideas ────────────────────────────────────────────────────
        "reusable_ideas": _list(data.get("reusable_ideas")),

        # ── Summary ───────────────────────────────────────────────────────────
        "summary": _str(data.get("summary")),
    }


# ── Main Node Function ─────────────────────────────────────────────────────────

def json_builder_node(state: PaperState) -> Dict[str, Any]:
    """
    LangGraph Node – JSON Builder.

    Takes the extracted_data dict and maps it onto the canonical schema,
    assigning a UUID paper_id.
    """
    extracted  = state.get("extracted_data", {})
    paper_url  = state.get("current_paper_url", "")
    paper_id   = str(uuid.uuid4())

    print(f"\n[JSON Builder Node] 🏗️  Building standardised JSON for: {paper_url}")

    if not extracted:
        logger.warning("No extracted data to build JSON for %s", paper_url)
        paper_json = _build_standard_json({}, paper_url, paper_id)
    else:
        paper_json = _build_standard_json(extracted, paper_url, paper_id)

    # Validate a few key fields
    title    = paper_json.get("title", "")
    n_entry  = len(paper_json.get("entry_rules", []))
    n_exit   = len(paper_json.get("exit_rules",  []))
    n_ind    = len(paper_json.get("indicators",  []))

    print(f"[JSON Builder Node] ✅ JSON built:")
    print(f"   Title      : {title or '(not found)'}")
    print(f"   Indicators : {n_ind}")
    print(f"   Entry rules: {n_entry}")
    print(f"   Exit rules : {n_exit}")
    print(f"   Paper ID   : {paper_id}")

    return {
        "paper_json": paper_json,
        "paper_id":   paper_id,
        "error_message": None,
    }
