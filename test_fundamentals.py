"""Tests for Screener fundamentals overlay (no network, copy only)."""
import os

from fundamentals import apply_quality_filter, quality_score

FUND = {"as_of": "2026-12-28", "companies": {
    "GOOD": {"score": 80.0}, "WEAK": {"score": 20.0},
    "MID": {"score": 50.0}, "HELDWEAK": {"score": 10.0}}}


def test_block_and_replace():
    r = apply_quality_filter(
        ["GOOD.NS", "WEAK.NS"], ["GOOD.NS", "WEAK.NS", "MID.NS"],
        ["HELDWEAK.NS"], FUND)
    assert r["chosen"] == ["GOOD.NS", "MID.NS"], r
    assert r["blocked_new_buys"][0]["ticker"] == "WEAK.NS"
    assert r["holdings_review"] == [
        {"ticker": "HELDWEAK.NS", "quality_score": 10.0}]


def test_held_never_blocked():
    r = apply_quality_filter(["HELDWEAK.NS"], ["HELDWEAK.NS"],
                             ["HELDWEAK.NS"], FUND)
    assert r["chosen"] == ["HELDWEAK.NS"] and not r["blocked_new_buys"]


def test_missing_data_no_filter():
    r = apply_quality_filter(["UNKNOWN.NS"], ["UNKNOWN.NS"], [], FUND)
    assert r["chosen"] == ["UNKNOWN.NS"]


def test_disable_flag():
    os.environ["FUNDAMENTALS_FILTER"] = "0"
    try:
        r = apply_quality_filter(["WEAK.NS"], ["WEAK.NS"], [], FUND)
        assert r["chosen"] == ["WEAK.NS"]
    finally:
        del os.environ["FUNDAMENTALS_FILTER"]


def test_score_formula():
    strong = quality_score(
        {"roce_pct": 30, "roe_pct": 25, "profit_growth_3y_pct": 25,
         "sales_growth_3y_pct": 25, "debt_equity": 0.1, "pe": 10}, 20)
    weak = quality_score(
        {"roce_pct": 2, "roe_pct": 2, "profit_growth_3y_pct": -10,
         "sales_growth_3y_pct": -10, "debt_equity": 2.5, "pe": 80}, 20)
    bank = quality_score(
        {"roce_pct": 7, "roe_pct": 15, "profit_growth_3y_pct": 15,
         "sales_growth_3y_pct": 15, "debt_equity": 8.0, "pe": 15}, 20)
    assert strong["score"] > 90, strong
    assert weak["score"] < 20, weak
    assert bank["parts"]["debt"] == 7.5  # financial: neutral
    missing = quality_score({}, 20)
    assert 0 < missing["score"] < 45 and missing["missing"], missing


if __name__ == "__main__":
    test_block_and_replace()
    test_held_never_blocked()
    test_missing_data_no_filter()
    test_disable_flag()
    test_score_formula()
    print("test_fundamentals: all passed")
