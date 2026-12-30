"""Point-in-time news headline collection (declared 2026-12-30).

COLLECTION ONLY — sentiment is NOT used in trading, signals, or the
backtest. There is no free point-in-time news archive for NSE names
2019-2025 (checked 2026-12-27), so backfilling headlines into the
v4 backtest would be look-ahead. Instead we collect headlines from
today forward, stamped with when WE saw them (collected_at), so a
future version can validate a sentiment feature honestly on data
that genuinely existed at decision time (e.g. the Feb 2027 review).

Source: yfinance Ticker.news (Yahoo Finance aggregation). Each new
headline is appended to news_log.jsonl (dedupe on ticker+url/title)
with ticker, title, source/publisher, url, published_at (as reported
by Yahoo, may be missing), collected_at (IST, our clock), and a
simple declared lexicon sentiment score in [-1, 1]. The lexicon is
deliberately crude and frozen here — it is a measurement instrument
being logged, not a tuned signal. Do not tune it on outcomes.

Disable with NEWS_COLLECTION=0. Collection failures never raise into
the trading tick (caller also guards with try/except).
"""
from __future__ import annotations

import json
import os
import re
from datetime import datetime

from market_calendar import IST

HERE = os.path.dirname(os.path.abspath(__file__))
NEWS_LOG = os.path.join(HERE, "news_log.jsonl")

# Declared frozen lexicon (2026-12-30). Score = (pos-neg)/(pos+neg)
# over matched words, 0 when nothing matches.
POSITIVE = {
    "beat", "beats", "growth", "grow", "grows", "profit", "profits",
    "surge", "surges", "rally", "rallies", "gain", "gains", "rise",
    "rises", "jump", "jumps", "record", "strong", "upgrade",
    "upgraded", "buy", "bullish", "expansion", "expand", "win",
    "wins", "order", "orders", "dividend", "bonus", "approval",
    "approved", "launch", "launches", "partnership", "deal",
    "outperform", "positive", "robust", "soar", "soars", "high",
    "hike", "hikes", "boost", "boosts",
}
NEGATIVE = {
    "miss", "misses", "fall", "falls", "drop", "drops", "decline",
    "declines", "loss", "losses", "weak", "downgrade", "downgraded",
    "sell", "bearish", "cut", "cuts", "layoff", "layoffs", "probe",
    "penalty", "fine", "fraud", "default", "debt", "warning",
    "warns", "negative", "slump", "plunge", "plunges", "crash",
    "lawsuit", "ban", "banned", "delay", "delays", "halt", "halts",
    "resign", "resigns", "exit", "slowdown", "risk", "risks",
    "concern", "concerns", "low",
}
_WORD = re.compile(r"[a-z]+")


def lexicon_sentiment(title: str) -> dict:
    words = _WORD.findall((title or "").lower())
    pos = [w for w in words if w in POSITIVE]
    neg = [w for w in words if w in NEGATIVE]
    total = len(pos) + len(neg)
    score = (len(pos) - len(neg)) / total if total else 0.0
    return {"score": round(score, 4), "positive_words": pos,
            "negative_words": neg}


def _parse_item(ticker: str, item: dict, collected_at: str) -> dict | None:
    """Normalise yfinance news item (new nested + old flat shapes)."""
    content = item.get("content") or item
    title = content.get("title") or item.get("title")
    if not title:
        return None
    url = None
    for key in ("canonicalUrl", "clickThroughUrl"):
        v = content.get(key)
        if isinstance(v, dict) and v.get("url"):
            url = v["url"]
            break
    url = url or content.get("link") or item.get("link")
    publisher = None
    prov = content.get("provider")
    if isinstance(prov, dict):
        publisher = prov.get("displayName")
    publisher = publisher or content.get("publisher") or item.get("publisher")
    published = (content.get("pubDate") or content.get("displayTime")
                 or item.get("providerPublishTime"))
    if isinstance(published, (int, float)):  # epoch seconds
        published = datetime.fromtimestamp(
            published, tz=IST).isoformat()
    sent = lexicon_sentiment(title)
    return {
        "ticker": ticker, "title": title.strip(),
        "source": publisher, "url": url,
        "published_at": published, "collected_at": collected_at,
        "sentiment_score": sent["score"],
        "positive_words": sent["positive_words"],
        "negative_words": sent["negative_words"],
        "used_in_trading": False,
    }


def _seen_keys(log_path: str) -> set:
    seen = set()
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                seen.add((rec.get("ticker"),
                          rec.get("url") or rec.get("title")))
    return seen


def collect_news(tickers, log_path: str = NEWS_LOG,
                 fetcher=None) -> dict:
    """Fetch + append new headlines. Never raises; returns summary."""
    if os.environ.get("NEWS_COLLECTION") == "0":
        return {"enabled": False, "new_headlines": 0}
    collected_at = datetime.now(IST).isoformat()
    seen = _seen_keys(log_path)
    new_records, errors = [], []
    if fetcher is None:
        import yfinance as yf
        fetcher = lambda t: yf.Ticker(t).news or []  # noqa: E731
    for ticker in tickers:
        try:
            items = fetcher(ticker) or []
        except Exception as exc:  # noqa: BLE001 - collection only
            errors.append(f"{ticker}: {type(exc).__name__}: {exc}")
            continue
        for item in items:
            rec = _parse_item(ticker, item, collected_at)
            if rec is None:
                continue
            key = (ticker, rec["url"] or rec["title"])
            if key in seen:
                continue
            seen.add(key)
            new_records.append(rec)
    if new_records:
        with open(log_path, "a", encoding="utf-8") as fh:
            for rec in new_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return {
        "enabled": True, "collected_at": collected_at,
        "tickers": len(list(tickers)),
        "new_headlines": len(new_records),
        "by_ticker": {t: sum(1 for r in new_records
                             if r["ticker"] == t)
                      for t in {r["ticker"] for r in new_records}},
        "errors": errors,
        "log_path": log_path,
        "used_in_trading": False,
    }


def daily_aggregate(log_path: str = NEWS_LOG, day: str | None = None) -> dict:
    """Per-ticker headline count + mean lexicon score for a day
    (by collected_at date — when we honestly knew it)."""
    day = day or datetime.now(IST).date().isoformat()
    agg: dict[str, dict] = {}
    if os.path.exists(log_path):
        with open(log_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if str(rec.get("collected_at", ""))[:10] != day:
                    continue
                a = agg.setdefault(rec["ticker"],
                                   {"headlines": 0, "score_sum": 0.0})
                a["headlines"] += 1
                a["score_sum"] += float(rec.get("sentiment_score", 0.0))
    return {t: {"headlines": a["headlines"],
                "mean_sentiment": round(
                    a["score_sum"] / a["headlines"], 4)}
            for t, a in sorted(agg.items())}


if __name__ == "__main__":
    from data import TICKERS
    summary = collect_news(TICKERS)
    print(json.dumps(summary, indent=2))
    print("Today aggregate:", json.dumps(daily_aggregate(), indent=2))
