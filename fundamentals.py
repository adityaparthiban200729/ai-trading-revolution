"""Screener.in fundamentals — LIVE quality overlay only.

Honesty note (declared 2026-12-28): Screener shows a CURRENT snapshot
of fundamentals, not point-in-time history. Using today's PE/ROE to
"backtest" past years would be look-ahead bias, so this module is
used ONLY as a live quality filter/score on new demo buys. It is
never backfilled into the v4 backtest/OOS evaluation, and the hard
risk gate + live execution rules are unchanged.

Declared live rules:
  * Quality score 0-100 (formula below, fixed before first fetch).
  * NEW buys with quality < 35 are blocked (replaced by the next
    ranked candidate that passes, if any). Already-held names are
    never force-sold by this module — exits belong to the risk gate.
  * Holdings with quality < 25 are flagged "review" in the tick
    report only.
  * Missing/blocked data => no filter for that name (score None),
    warning logged, tick never crashes.
  * Disable with env FUNDAMENTALS_FILTER=0. Cache-only (no network)
    with env FUNDAMENTALS_FETCH=0.

Fetching is polite: 1 request / 2s, browser UA, results cached to
fundamentals_cache.json and reused for 7 days (fundamentals change
quarterly, not daily). No login, no bypass.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.request
from datetime import date, datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_FILE = os.path.join(HERE, "fundamentals_cache.json")
CACHE_MAX_AGE_DAYS = 7
REQUEST_GAP_SECS = 2.0
BLOCK_NEW_BUY_BELOW = 35.0
REVIEW_HOLDING_BELOW = 25.0
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
      "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36")


def _num(text):
    if text is None:
        return None
    m = re.search(r"-?[\d,]+(?:\.\d+)?", str(text).replace("\u2212", "-"))
    return float(m.group(0).replace(",", "")) if m else None


def _strip(html: str) -> str:
    return re.sub(r"\s+", " ",
                  re.sub(r"<[^>]+>", " ", html.replace("&nbsp;", " ")))


def parse_screener_page(html: str) -> dict:
    """Parse one screener.in company page (consolidated preferred)."""
    out = {}
    # Top ratios block: <span class="name">Market Cap</span> ... number
    block = re.search(r'id="top-ratios"(.*?)</ul>', html, re.S)
    ratios = {}
    if block:
        for name, val in re.findall(
                r'<span class="name">\s*([^<]+?)\s*</span>(.*?)</li>',
                block.group(1), re.S):
            nums = re.findall(r'class="number">([\d,.\-]+)<', val)
            ratios[name.strip()] = [_num(n) for n in nums]
    def first(key):
        v = ratios.get(key) or []
        return v[0] if v else None
    out["market_cap_cr"] = first("Market Cap")
    out["current_price"] = first("Current Price")
    out["pe"] = first("Stock P/E")
    out["book_value"] = first("Book Value")
    out["dividend_yield_pct"] = first("Dividend Yield")
    out["roce_pct"] = first("ROCE")
    out["roe_pct"] = first("ROE")
    text = _strip(html)
    for label, key in (("Compounded Sales Growth", "sales_growth"),
                       ("Compounded Profit Growth", "profit_growth")):
        m = re.search(label + r"\s+10 Years:\s*(-?[\d.]+)%\s+5 Years:"
                      r"\s*(-?[\d.]+)%\s+3 Years:\s*(-?[\d.]+)%\s+TTM:"
                      r"\s*(-?[\d.]+)%", text)
        if m:
            out[key + "_3y_pct"] = float(m.group(3))
            out[key + "_ttm_pct"] = float(m.group(4))
        else:
            out[key + "_3y_pct"] = out[key + "_ttm_pct"] = None
    # Balance sheet latest column: Reserves / Borrowings rows (Rs Cr).
    for label, key in (("Reserves", "reserves_cr"),
                       ("Borrowings", "borrowings_cr"),
                       ("Equity Capital", "equity_capital_cr")):
        # Row: label cell (may wrap a <button>) then value <td>s.
        m = re.search(label + r"(?:&nbsp;)?\s*(?:<[^>]+>\s*)*\+?\s*"
                      r"(?:<[^>]+>\s*)*</td>"
                      r"((?:\s*<td[^>]*>\s*[\d,.\-]*\s*</td>)+)", html)
        vals = re.findall(r"<td[^>]*>\s*([\d,.\-]+)\s*</td>",
                          m.group(1)) if m else []
        out[key] = _num(vals[-1]) if vals else None
    if out.get("borrowings_cr") is not None and out.get("reserves_cr"):
        equity = out["reserves_cr"] + (out.get("equity_capital_cr") or 0)
        out["debt_equity"] = round(out["borrowings_cr"] / equity, 3) \
            if equity else None
    else:
        out["debt_equity"] = None
    # Latest promoter holding % (first Promoters row = quarterly).
    m = re.search(r"Promoters\s*\+?\s*((?:-?[\d.]+%\s*){2,})", text)
    if m:
        pcts = re.findall(r"(-?[\d.]+)%", m.group(1))
        out["promoter_holding_pct"] = float(pcts[-1]) if pcts else None
    else:
        out["promoter_holding_pct"] = None
    return out


def _clamp01(x):
    return max(0.0, min(1.0, x))


def quality_score(f: dict, pe_median: float | None) -> dict:
    """Declared 0-100 formula. Missing component = 40% of its max.

    ROCE 25 (full at >=25%), ROE 20 (full at >=20%),
    profit growth 3y 15 (full at >=20%, zero at <=-5%),
    sales growth 3y 10 (same scale), low debt 15 (full at D/E<=0.2,
    zero at >=2; D/E>3 = bank/financial balance sheet => neutral
    half, deposits are not corporate debt), PE vs universe median
    15 (full at <=0.5x median, zero at >=2x median).
    """
    parts, missing = {}, []
    def add(name, value, fn, maxpts):
        if value is None:
            parts[name] = round(0.4 * maxpts, 1)
            missing.append(name)
        else:
            parts[name] = round(_clamp01(fn(value)) * maxpts, 1)
    add("roce", f.get("roce_pct"), lambda v: v / 25.0, 25)
    add("roe", f.get("roe_pct"), lambda v: v / 20.0, 20)
    add("profit_growth", f.get("profit_growth_3y_pct"),
        lambda v: (v + 5) / 25.0, 15)
    add("sales_growth", f.get("sales_growth_3y_pct"),
        lambda v: (v + 5) / 25.0, 10)
    de = f.get("debt_equity")
    if de is not None and de > 3:
        parts["debt"] = 7.5  # bank/NBFC: neutral, declared above
        parts["debt_note"] = "financial balance sheet, neutral"
    else:
        add("debt", de, lambda v: (2.0 - v) / 1.8, 15)
    if f.get("pe") is None or not pe_median:
        parts["pe"] = 6.0
        missing.append("pe")
    else:
        parts["pe"] = round(
            _clamp01(1.5 - f["pe"] / (2.0 * pe_median)) * 15, 1)
    total = round(sum(v for v in parts.values()
                      if isinstance(v, (int, float))), 1)
    return {"score": total, "parts": parts, "missing": missing}


def _fetch_one(symbol: str) -> dict:
    last_err = None
    for suffix in ("consolidated/", ""):
        url = f"https://www.screener.in/company/{symbol}/{suffix}"
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=20) as r:
                html = r.read().decode("utf-8", "ignore")
            data = parse_screener_page(html)
            if data.get("market_cap_cr") is None and \
                    data.get("current_price") is None:
                raise ValueError("page parsed empty (blocked/layout?)")
            data["source_url"] = url
            return data
        except Exception as exc:  # noqa: BLE001 - graceful by design
            last_err = f"{type(exc).__name__}: {exc}"
    return {"error": last_err}


def load_cache() -> dict | None:
    try:
        with open(CACHE_FILE) as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError):
        return None


def _cache_fresh(cache) -> bool:
    if not cache or not cache.get("as_of"):
        return False
    try:
        age = (date.today()
               - date.fromisoformat(cache["as_of"][:10])).days
    except ValueError:
        return False
    return age < CACHE_MAX_AGE_DAYS


def get_fundamentals(tickers, allow_fetch=True, force=False) -> dict:
    """Return {as_of, source, companies:{TICKER.NS:{...score}}}.

    Never raises: on any failure returns whatever cache exists
    (possibly empty) with warnings, so a tick cannot crash here.
    """
    cache = load_cache()
    symbols = [t.replace(".NS", "") for t in tickers]
    if not force and _cache_fresh(cache) and all(
            s in cache.get("companies", {}) for s in symbols):
        return cache
    if not allow_fetch or os.environ.get("FUNDAMENTALS_FETCH") == "0":
        return cache or {"as_of": None, "companies": {},
                         "warnings": ["no cache and fetching disabled"]}
    companies, warnings = {}, []
    for i, sym in enumerate(symbols):
        if i:
            time.sleep(REQUEST_GAP_SECS)
        data = _fetch_one(sym)
        if "error" in data:
            warnings.append(f"{sym}: {data['error']}")
            # Keep stale cached values rather than losing the name.
            old = (cache or {}).get("companies", {}).get(sym)
            if old:
                companies[sym] = old
            continue
        companies[sym] = data
    pes = sorted(c["pe"] for c in companies.values() if c.get("pe"))
    pe_median = pes[len(pes) // 2] if pes else None
    for data in companies.values():
        if "error" not in data:
            data.update(quality_score(data, pe_median))
    result = {
        "as_of": datetime.now(timezone.utc).date().isoformat(),
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "screener.in company pages (consolidated), "
                  "current snapshot — live overlay only, not "
                  "point-in-time history",
        "pe_median_universe": pe_median,
        "block_new_buy_below": BLOCK_NEW_BUY_BELOW,
        "review_holding_below": REVIEW_HOLDING_BELOW,
        "companies": companies,
        "warnings": warnings,
    }
    try:
        with open(CACHE_FILE, "w") as fh:
            json.dump(result, fh, indent=1)
    except OSError as exc:
        result["warnings"].append(f"cache write failed: {exc}")
    return result


def apply_quality_filter(chosen, ranked_candidates, current_holdings,
                         fundamentals) -> dict:
    """Declared rule: block NEW buys scoring <35, replace from the
    ranked candidate list; flag holdings <25 for review (no sell)."""
    companies = (fundamentals or {}).get("companies", {})
    def score(ticker):
        c = companies.get(ticker.replace(".NS", "")) or {}
        return c.get("score")
    blocked, kept = [], []
    for t in chosen:
        s = score(t)
        if (os.environ.get("FUNDAMENTALS_FILTER") != "0"
                and t not in current_holdings
                and s is not None and s < BLOCK_NEW_BUY_BELOW):
            blocked.append({"ticker": t, "quality_score": s,
                            "reason": f"new buy blocked: quality {s} "
                                      f"< {BLOCK_NEW_BUY_BELOW:g}"})
        else:
            kept.append(t)
    for t in ranked_candidates:  # replacements, in signal rank order
        if len(kept) >= len(chosen):
            break
        if t in kept or t in current_holdings:
            continue
        s = score(t)
        if s is None or s >= BLOCK_NEW_BUY_BELOW:
            kept.append(t)
    review = [{"ticker": t, "quality_score": score(t)}
              for t in current_holdings
              if score(t) is not None
              and score(t) < REVIEW_HOLDING_BELOW]
    return {"chosen": kept, "blocked_new_buys": blocked,
            # Slots left empty because every replacement also failed
            # the filter: broker pairs these with full-exit sells and
            # defers the rotation instead of half-executing it.
            "unfilled_slots": max(0, len(chosen) - len(kept)),
            "holdings_review": review,
            "scores": {t: score(t) for t in
                       dict.fromkeys(list(chosen) + list(kept)
                                     + list(current_holdings))}}


if __name__ == "__main__":
    from data import TICKERS
    fund = get_fundamentals(TICKERS, force="--force" in os.sys.argv)
    print(f"as_of={fund.get('as_of')} pe_median="
          f"{fund.get('pe_median_universe')} warnings={fund.get('warnings')}")
    rows = sorted(fund["companies"].items(),
                  key=lambda kv: -(kv[1].get("score") or -1))
    for sym, c in rows:
        print(f"{sym:12s} score={c.get('score')} PE={c.get('pe')} "
              f"ROCE={c.get('roce_pct')} ROE={c.get('roe_pct')} "
              f"PG3y={c.get('profit_growth_3y_pct')} "
              f"SG3y={c.get('sales_growth_3y_pct')} "
              f"D/E={c.get('debt_equity')} "
              f"prom={c.get('promoter_holding_pct')}")
