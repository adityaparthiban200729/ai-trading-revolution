"""FastAPI service for the self-evolving DEMO trading agent.

Run:  uvicorn api:app --reload --port 8000
Docs: http://localhost:8000/docs    Dashboard: http://localhost:8000/

Demo money only. There is NO real-broker execution path: the Zerodha
adapter is a hard-blocked stub (see broker.py). Optional API-key auth:
set env var TRADING_API_KEY; clients then send header X-API-Key.
If the env var is unset (local dev), auth is disabled — set it before
exposing the API beyond localhost. No secrets are hardcoded.
"""
from __future__ import annotations

import json
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from agent_live import agent_tick, latest_signals, load_genome
from broker import DemoBroker

HERE = os.path.dirname(os.path.abspath(__file__))
# DEMO_STATE_FILE lets tests run the API on a COPY of the demo account
# without touching the real demo_account.json.
broker = DemoBroker(
    os.environ.get("DEMO_STATE_FILE",
                   os.path.join(HERE, "demo_account.json")),
    cost_model=os.environ.get("DEMO_COST_MODEL", "india_delivery"))

app = FastAPI(
    title="AI Trading Revolution — Demo Agent API",
    description="Self-evolving AI trading agent on DEMO money. "
                "Paper orders only; real broker hard-blocked.",
    version="4.0.0",
)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"],
    allow_headers=["*"])


def require_api_key(x_api_key: str | None = Header(default=None)):
    expected = os.environ.get("TRADING_API_KEY")
    if expected and x_api_key != expected:
        raise HTTPException(status_code=401, detail="invalid API key")


def _load_json(name: str):
    path = os.path.join(HERE, name)
    if not os.path.exists(path):
        raise HTTPException(404, f"{name} not found — run python main.py")
    with open(path) as f:
        return json.load(f)


class PaperOrder(BaseModel):
    ticker: str = Field(..., examples=["RELIANCE.NS"])
    side: str = Field(..., pattern="^(BUY|SELL)$")
    quantity: float = Field(..., gt=0)
    price: float = Field(..., gt=0)


@app.get("/health")
def health():
    return {"status": "ok", "mode": "DEMO", "agent": broker.state["status"],
            "real_broker": "not connected (hard-blocked)"}


@app.get("/signals", dependencies=[Depends(require_api_key)])
def signals():
    sig = latest_signals()
    for key in list(sig):
        if key.startswith("_"):
            sig.pop(key, None)
    return sig


@app.get("/portfolio", dependencies=[Depends(require_api_key)])
def portfolio():
    return {"account": broker.account(), "positions": broker.positions()}


@app.get("/metrics", dependencies=[Depends(require_api_key)])
def metrics():
    results = _load_json("results.json")
    keys = ["version", "oos_paper_trading_period",
            "self_evolving_agent_v4", "default_v4_no_evolution",
            "v4_mistake_rectification",
            "buy_and_hold_equal_weight", "momentum_top5",
            "recorded_history_same_oos", "sharpe_significance",
            "validation_summary"]
    return {k: results.get(k) for k in keys}


@app.get("/evolution", dependencies=[Depends(require_api_key)])
def evolution():
    return {"champion_history": _load_json("champion_history.json"),
            "current_genome": load_genome()}


@app.get("/fundamentals", dependencies=[Depends(require_api_key)])
def fundamentals():
    """Cached Screener.in fundamentals + quality scores (live overlay).

    Cache-only: never fetches in-request. Refresh happens on agent
    ticks when the cache is >7 days old (or `python fundamentals.py`).
    """
    from fundamentals import load_cache
    cache = load_cache()
    if not cache:
        return {"as_of": None, "companies": {},
                "note": "no cache yet — run python fundamentals.py"}
    return cache


@app.get("/market-status")
def market_status_now():
    from datetime import datetime

    from market_calendar import IST, market_status
    return market_status(datetime.now(IST))


@app.get("/risk", dependencies=[Depends(require_api_key)])
def risk():
    return broker.risk_status()


@app.post("/paper/trade", dependencies=[Depends(require_api_key)])
def paper_trade(order: PaperOrder):
    """Simulate ONE paper order through the risk gate. Demo only."""
    try:
        return broker.place_order(order.ticker, order.side,
                                  order.quantity, order.price,
                                  reason="api manual paper order")
    except ValueError as exc:
        raise HTTPException(422, str(exc))


# ---- live demo account ----
@app.get("/demo/account", dependencies=[Depends(require_api_key)])
def demo_account():
    return broker.account()


@app.get("/demo/positions", dependencies=[Depends(require_api_key)])
def demo_positions():
    return broker.positions()


@app.get("/demo/orders", dependencies=[Depends(require_api_key)])
def demo_orders(limit: int = 50):
    return broker.orders(limit=min(limit, 200))


@app.get("/demo/activity", dependencies=[Depends(require_api_key)])
def demo_activity(limit: int = 50):
    return broker.activity(limit=min(limit, 200))


@app.post("/demo/start", dependencies=[Depends(require_api_key)])
def demo_start():
    return broker.start()


@app.post("/demo/stop", dependencies=[Depends(require_api_key)])
def demo_stop():
    return broker.stop()


@app.post("/demo/reset", dependencies=[Depends(require_api_key)])
def demo_reset():
    return broker.reset()


@app.post("/demo/tick", dependencies=[Depends(require_api_key)])
def demo_tick():
    """Run one agent tick on latest data: signals -> paper rebalance."""
    if broker.state["status"] != "running":
        broker.start()
    return agent_tick(broker)


DASHBOARD = """<!doctype html><html><head><meta charset="utf-8">
<title>AI Trading Revolution — Live Demo</title>
<style>body{font-family:system-ui;background:#0b1020;color:#e8ecf8;margin:24px}
.card{background:#151c33;border-radius:12px;padding:16px;margin:12px 0}
table{width:100%;border-collapse:collapse}td,th{padding:6px;text-align:left}
.pos{color:#4ade80}.neg{color:#f87171}button{background:#2563eb;color:#fff;
border:0;border-radius:8px;padding:8px 14px;margin-right:8px;cursor:pointer}
small{color:#94a3b8}</style></head><body>
<h1>🤖 AI Trading Revolution — Live DEMO</h1>
<p><small>Demo money only (₹1,00,000 paper). No real broker, no real orders.
Auto-refreshes every 10s.</small></p>
<button onclick="post('/demo/start')">▶ Start</button>
<button onclick="post('/demo/tick')">⚡ Agent tick</button>
<button onclick="post('/demo/stop')">⏸ Stop</button>
<button onclick="if(confirm('Reset demo account?'))post('/demo/reset')">↺ Reset</button>
<div class="card" id="account">Loading…</div>
<div class="card"><h3>Positions</h3><div id="positions"></div></div>
<div class="card"><h3>Top signals</h3><div id="signals"></div></div>
<div class="card"><h3>Recent orders</h3><div id="orders"></div></div>
<div class="card"><h3>Activity</h3><div id="activity"></div></div>
<script>
const fmt=n=>'₹'+Number(n).toLocaleString('en-IN',{maximumFractionDigits:2});
async function post(p){await fetch(p,{method:'POST'});refresh();}
async function j(p){const r=await fetch(p);return r.json();}
function table(rows,cols){if(!rows.length)return '<small>none yet</small>';
 return '<table><tr>'+cols.map(c=>'<th>'+c+'</th>').join('')+'</tr>'+
 rows.map(r=>'<tr>'+cols.map(c=>'<td>'+r[c]+'</td>').join('')+'</tr>').join('')+'</table>';}
async function refresh(){
 const a=await j('/demo/account');
 document.getElementById('account').innerHTML=
  `<h3>Equity ${fmt(a.equity_inr)} <span class="${a.pnl_inr>=0?'pos':'neg'}">
   (${a.pnl_inr>=0?'+':''}${fmt(a.pnl_inr)}, ${a.pnl_pct}%)</span></h3>
   Cash ${fmt(a.cash_inr)} · Status <b>${a.status}</b> · Ticks ${a.ticks}
   · Orders ${a.orders_count}`;
 const p=await j('/demo/positions');
 document.getElementById('positions').innerHTML=table(p.map(x=>({
  Ticker:x.ticker,Qty:x.quantity,Avg:x.avg_price,Last:x.last_price,
  Value:fmt(x.value_inr),'Wt%':x.weight_pct,
  PnL:fmt(x.unrealised_pnl_inr)})),
  ['Ticker','Qty','Avg','Last','Value','Wt%','PnL']);
 const o=await j('/demo/orders?limit=15');
 document.getElementById('orders').innerHTML=table(o.map(x=>({
  Time:x.ts.slice(0,19).replace('T',' '),Ticker:x.ticker,Side:x.side,
  Qty:x.quantity,Price:x.price,Value:fmt(x.value_inr),Status:x.status})),
  ['Time','Ticker','Side','Qty','Price','Value','Status']);
 const act=await j('/demo/activity?limit=15');
 document.getElementById('activity').innerHTML=
  act.map(x=>'<div><small>'+x.ts.slice(0,19).replace('T',' ')+'</small> '+
  x.message+'</div>').join('')||'<small>none yet</small>';
}
async function signals(){try{const s=await j('/signals');
 document.getElementById('signals').innerHTML=
  '<small>as of '+s.as_of+'</small>'+table(s.signals.slice(0,10).map(x=>({
  Rank:x.rank,Ticker:x.ticker,Score:x.score,Price:x.last_price,
  'Vol%':x.vol_20_pct,'60d%':x.ret_60_pct})),
  ['Rank','Ticker','Score','Price','Vol%','60d%']);
 }catch(e){document.getElementById('signals').textContent='signals unavailable';}}
refresh();signals();setInterval(refresh,10000);
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def dashboard():
    return DASHBOARD
