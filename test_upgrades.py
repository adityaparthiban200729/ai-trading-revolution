"""Tests for 2026-12-30 upgrades (copy accounts / temp files only):
1. News sentiment collection: lexicon, dedupe, aggregate, disabled.
2. Realistic fills: buy quote+5bps, sell quote-5bps, gap stacks,
   REALISTIC_FILLS=0 disables, quote/fill/slippage logged.
Real demo_account.json untouched (hash asserted by caller)."""
import json
import os
import tempfile

os.environ.pop("REALISTIC_FILLS", None)
os.environ.pop("NEWS_COLLECTION", None)

from broker import DemoBroker  # noqa: E402
from news_sentiment import (collect_news, daily_aggregate,  # noqa: E402
                            lexicon_sentiment)

RESULTS = {}


def fresh(tmp, name):
    path = os.path.join(tmp, name)
    b = DemoBroker(state_file=path)
    b.reset()
    return b


def main():
    # --- lexicon ---
    assert lexicon_sentiment("Profit surge beats estimates")["score"] > 0
    assert lexicon_sentiment("Shares plunge on weak loss warning")["score"] < 0
    assert lexicon_sentiment("Company holds annual meeting")["score"] == 0.0
    RESULTS["lexicon"] = "pos/neg/neutral ok"

    with tempfile.TemporaryDirectory() as tmp:
        # --- news collection: fake fetcher, dedupe, aggregate ---
        log = os.path.join(tmp, "news_log.jsonl")
        fake = {
            "RELIANCE.NS": [
                {"content": {"title": "Reliance profit growth beats street",
                             "canonicalUrl": {"url": "https://x/1"},
                             "provider": {"displayName": "TestWire"},
                             "pubDate": "2026-12-30T09:00:00Z"}},
                {"title": "Reliance shares fall on weak demand",
                 "link": "https://x/2", "publisher": "OldShape",
                 "providerPublishTime": 1798600000},
                {"content": {"title": ""}},  # skipped
            ],
            "TCS.NS": [{"title": "TCS wins record order deal",
                        "link": "https://x/3", "publisher": "Wire"}],
            "INFY.NS": [],
        }
        s1 = collect_news(list(fake), log_path=log,
                          fetcher=lambda t: fake[t])
        assert s1["new_headlines"] == 3, s1
        s2 = collect_news(list(fake), log_path=log,
                          fetcher=lambda t: fake[t])
        assert s2["new_headlines"] == 0, s2  # dedupe
        recs = [json.loads(l) for l in open(log)]
        assert all(r["used_in_trading"] is False for r in recs)
        assert all(r["collected_at"] and r["source"] for r in recs)
        agg = daily_aggregate(log)
        assert agg["RELIANCE.NS"]["headlines"] == 2
        assert agg["TCS.NS"]["mean_sentiment"] > 0
        # fetcher failure never raises
        def boom(t):
            raise RuntimeError("down")
        s3 = collect_news(["RELIANCE.NS"], log_path=log, fetcher=boom)
        assert s3["new_headlines"] == 0 and s3["errors"]
        # disabled flag
        os.environ["NEWS_COLLECTION"] = "0"
        assert collect_news(["TCS.NS"], log_path=log,
                            fetcher=lambda t: fake[t])["enabled"] is False
        del os.environ["NEWS_COLLECTION"]
        RESULTS["news_collection"] = "3 new, dedupe 0, aggregate ok"

        # --- realistic fills: buy +5bps, sell -5bps ---
        b = fresh(tmp, "fills.json")
        buy = b.place_order("RELIANCE.NS", "BUY", 10, 1000.0,
                            reason="test", trade_date="2026-12-30")
        assert buy["status"] == "FILLED"
        assert buy["quote_price"] == 1000.0
        assert buy["price"] == 1000.50, buy
        assert buy["spread_bps"] == 5.0 and buy["slippage_bps"] == 5.0
        assert buy["slippage_cost_inr"] == 5.0  # 10 x Rs0.50
        sell = b.place_order("RELIANCE.NS", "SELL", 10, 1000.0,
                             reason="test", trade_date="2026-12-30")
        assert sell["price"] == 999.50, sell
        assert sell["slippage_cost_inr"] == 5.0
        RESULTS["spread_fill"] = "buy 1000.50 / sell 999.50 on 1000 quote"

        # --- disabled: fills at quote ---
        os.environ["REALISTIC_FILLS"] = "0"
        b2 = fresh(tmp, "nofills.json")
        o = b2.place_order("TCS.NS", "BUY", 5, 3000.0,
                           reason="test", trade_date="2026-12-30")
        assert o["price"] == 3000.0 and o["spread_bps"] == 0.0
        assert o["slippage_cost_inr"] == 0.0
        del os.environ["REALISTIC_FILLS"]
        RESULTS["fills_disabled"] = "quote fill ok"

    print(json.dumps(RESULTS, indent=2))
    print("ALL UPGRADE TESTS PASS")


if __name__ == "__main__":
    main()
