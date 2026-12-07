import sys
import os

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

sys.path.insert(0, os.path.dirname(__file__))

from nodes.research_extraction_node import classify_and_tag_strategy, STRATEGY_CATEGORY_CONFIG

def test_strategy_tagging():
    # Test 1: Technical Strategy
    data_tech = {
        "title": "A Moving Average Strategy",
        "strategy_category": "technical",
        "strategy_type": "moving_average_crossover",
    }
    cat, tagged = classify_and_tag_strategy(data_tech)
    assert cat == "technical", f"Expected 'technical', got '{cat}'"
    assert tagged == "A Moving Average Strategy (Technical)", f"Unexpected tagged: {tagged}"
    assert data_tech["is_technical_analysis"] is True
    assert data_tech["is_level_2_data"] is False
    assert data_tech["title"] == "A Moving Average Strategy (Technical)"
    print("PASS: Test 1 - Technical")

    # Test 2: Level 2 Data Strategy (explicit category)
    data_l2 = {
        "title": "Cumulative Volume Delta Divergence in Futures",
        "strategy_category": "level_2_data",
        "strategy_type": "cumulative_volume_delta",
    }
    cat, tagged = classify_and_tag_strategy(data_l2)
    assert cat == "level_2_data", f"Expected 'level_2_data', got '{cat}'"
    assert tagged == "Cumulative Volume Delta Divergence in Futures (Level 2 Data)", f"Unexpected tagged: {tagged}"
    assert data_l2["is_technical_analysis"] is False
    assert data_l2["is_level_2_data"] is True
    assert data_l2["title"] == "Cumulative Volume Delta Divergence in Futures (Level 2 Data)"
    print("PASS: Test 2 - Level 2 Data (explicit)")

    # Test 3: Level 2 Data Strategy (alias / order book keyword fallback)
    data_l2_keyword = {
        "title": "Order Cancellation Imbalance and Bid Cancellation Shock",
        "strategy_type": "order_cancellation_imbalance",
    }
    cat, tagged = classify_and_tag_strategy(data_l2_keyword)
    assert cat == "level_2_data", f"Expected 'level_2_data', got '{cat}'"
    assert tagged == "Order Cancellation Imbalance and Bid Cancellation Shock (Level 2 Data)"
    assert data_l2_keyword["is_level_2_data"] is True
    print("PASS: Test 3 - Level 2 Data (keyword fallback)")

    # Test 4: Fundamental Strategy (explicit category)
    data_fund = {
        "title": "Consistent Earnings and Revenue Growth in Equities",
        "strategy_category": "fundamental",
        "strategy_type": "earnings_growth",
    }
    cat, tagged = classify_and_tag_strategy(data_fund)
    assert cat == "fundamental", f"Expected 'fundamental', got '{cat}'"
    assert tagged == "Consistent Earnings and Revenue Growth in Equities (Fundamental)"
    assert data_fund["is_fundamental"] is True
    assert data_fund["is_technical_analysis"] is False
    print("PASS: Test 4 - Fundamental (explicit)")

    # Test 5: Macro Strategy (explicit category)
    data_macro = {
        "title": "Trading CPI and Core CPI Surprise in Bond Markets",
        "strategy_category": "macro",
        "strategy_type": "cpi_surprise",
    }
    cat, tagged = classify_and_tag_strategy(data_macro)
    assert cat == "macro", f"Expected 'macro', got '{cat}'"
    assert tagged == "Trading CPI and Core CPI Surprise in Bond Markets (Macro)"
    assert data_macro["is_macro"] is True
    assert data_macro["is_technical_analysis"] is False
    print("PASS: Test 5 - Macro (explicit)")

    # Test 6: Retagging without tag duplication
    data_retag = {
        "title": "Market Making Liquidity Wall Rejection (Technical)",
        "strategy_category": "level_2_data",
        "strategy_type": "liquidity_wall_rejection",
    }
    cat, tagged = classify_and_tag_strategy(data_retag)
    assert cat == "level_2_data"
    assert tagged == "Market Making Liquidity Wall Rejection (Level 2 Data)", f"Unexpected retag: {tagged}"
    print("PASS: Test 6 - Clean Retagging")

    # Test 7: Title in basic_info
    data_basic_info = {
        "basic_info": {"title": "PCE Inflation Surprise Dynamics"},
        "strategy_category": "macro",
    }
    cat, tagged = classify_and_tag_strategy(data_basic_info)
    assert cat == "macro"
    assert tagged == "PCE Inflation Surprise Dynamics (Macro)"
    assert data_basic_info["basic_info"]["title"] == "PCE Inflation Surprise Dynamics (Macro)"
    print("PASS: Test 7 - basic_info Title Support")

    # Test 8: Non-target category ('other')
    data_other = {
        "title": "Corporate Governance and CEO Compensation in Banking",
        "strategy_category": "other",
        "strategy_type": "executive_compensation",
    }
    cat, tagged = classify_and_tag_strategy(data_other)
    assert cat == "other", f"Expected 'other', got '{cat}'"
    assert cat not in STRATEGY_CATEGORY_CONFIG, "Category 'other' should not be in target strategies"
    print("PASS: Test 8 - Non-target ('other') category identified")

    # Test 9: TARGET_STRATEGY_CATEGORIES contains the exact 4 target strategies
    from nodes.research_extraction_node import TARGET_STRATEGY_CATEGORIES
    expected_targets = ["technical", "level_2_data", "fundamental", "macro"]
    assert set(TARGET_STRATEGY_CATEGORIES) == set(expected_targets), f"Expected {expected_targets}, got {TARGET_STRATEGY_CATEGORIES}"
    print("PASS: Test 9 - Exact 4 target strategy categories verified")

    print("\nALL 9 TESTS PASSED SUCCESSFULLY! ✅")

def test_dropping_behavior():
    from unittest.mock import patch
    from nodes.research_extraction_node import pre_screen_paper, research_extraction_node

    # Test 10: pre_screen_paper dropping non-target strategy
    with patch("nodes.research_extraction_node._call_claude") as mock_claude:
        mock_claude.return_value = '{"is_target_strategy": false, "category": "other", "reason": "Corporate finance paper"}'
        is_target, cat, reason = pre_screen_paper(
            title="Corporate Social Responsibility and Earnings",
            abstract="We analyze CSR ratings and accounting numbers.",
        )
        assert is_target is False, "Expected is_target to be False"
        assert cat == "other", f"Expected 'other', got '{cat}'"
        print("PASS: Test 10 - pre_screen_paper drops non-target paper")

    # Test 11: pre_screen_paper approving target strategy
    with patch("nodes.research_extraction_node._call_claude") as mock_claude:
        mock_claude.return_value = '{"is_target_strategy": true, "category": "technical", "reason": "Moving average strategy"}'
        is_target, cat, reason = pre_screen_paper(
            title="SMA Crossover Trading Strategy",
            abstract="We trade moving average crossovers.",
        )
        assert is_target is True, "Expected is_target to be True"
        assert cat == "technical", f"Expected 'technical', got '{cat}'"
        print("PASS: Test 11 - pre_screen_paper approves target paper")

    # Test 12: research_extraction_node drops paper in pre-screen without full extraction
    with patch("nodes.research_extraction_node._API_KEY", "mock_key"), \
         patch("nodes.research_extraction_node.pre_screen_paper") as mock_prescreen, \
         patch("nodes.research_extraction_node.register_paper") as mock_reg, \
         patch("nodes.research_extraction_node._call_claude") as mock_claude:

        mock_prescreen.return_value = (False, "other", "Not a trading strategy")
        mock_state = {
            "chunks": ["Full paper text that should NOT be summarized or sent to LLM"],
            "basic_metadata": {"title": "ESG and Stock Performance"},
            "current_paper_url": "https://example.com/esg-paper",
            "paper_identifiers": {"title_hash": "abc123hash"},
        }
        res = research_extraction_node(mock_state)

        # Full extraction LLM call should NEVER have been called!
        assert mock_claude.call_count == 0, "Full extraction LLM call was executed but should have been skipped!"
        # Extracted data must be empty and error message must indicate paper was dropped
        assert res["extracted_data"] == {}, f"Expected empty extracted_data, got: {res['extracted_data']}"
        assert "dropped" in res["error_message"].lower()
        assert "paper returned empty" in res["error_message"].lower()
        # Identity was registered so crawler won't retry
        assert mock_reg.called, "Paper identity should have been registered upon drop"
        print("PASS: Test 12 - research_extraction_node drops pre-screened non-target paper without summarizing")

    # Test 13: research_extraction_node drops non-target strategy if post-extraction category is 'other'
    with patch("nodes.research_extraction_node._API_KEY", "mock_key"), \
         patch("nodes.research_extraction_node.pre_screen_paper") as mock_prescreen, \
         patch("nodes.research_extraction_node._call_claude") as mock_claude, \
         patch("nodes.research_extraction_node.register_paper") as mock_reg:

        mock_prescreen.return_value = (True, "technical", "Borderline paper")
        # Full extraction returns an 'other' strategy
        mock_claude.return_value = '{"title": "Theory of Corporate Capital", "strategy_category": "other", "strategy_type": "capital_structure"}'
        mock_state = {
            "chunks": ["Full text of paper"],
            "basic_metadata": {"title": "Theory of Corporate Capital"},
            "current_paper_url": "https://example.com/capital",
            "paper_identifiers": {"title_hash": "def456hash"},
        }
        res = research_extraction_node(mock_state)

        # Should be dropped and NOT outputted
        assert res["extracted_data"] == {}, f"Expected empty extracted_data, got: {res['extracted_data']}"
        assert "dropped" in res["error_message"].lower()
        assert mock_reg.called
        print("PASS: Test 13 - research_extraction_node drops post-extraction 'other' category without outputting")

    print("\nALL DROPPING & TOKEN-SAVING TESTS PASSED! ✅")

if __name__ == "__main__":
    test_strategy_tagging()
    test_dropping_behavior()
