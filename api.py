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


# Presentation only: green-black terminal ledger, mono data, flat hairlines,
# inline SVG icons. Element ids, endpoints and the script below are unchanged.
DASHBOARD = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>AI Trading Revolution — Live Demo</title>
<style>
:root{--bg:#101613;--panel:#171e1a;--line:#2b362f;--ink:#e6ebe4;
--muted:#9aa79d;--amber:#d9a441;--pos:#5fb878;--neg:#e06c5a;
--mono:ui-monospace,"SF Mono",Menlo,Consolas,monospace;
--sans:"Avenir Next",Avenir,"Segoe UI",system-ui,sans-serif}
*{box-sizing:border-box}
body{font-family:var(--sans);background:var(--bg);color:var(--ink);
margin:0 auto;max-width:1080px;padding:32px 24px 56px;line-height:1.5}
header{border-top:4px solid var(--amber);padding-top:20px;margin-bottom:20px}
h1{font-family:var(--mono);font-size:clamp(22px,4vw,32px);font-weight:700;
letter-spacing:-.5px;margin:0 0 6px}
h3{font-family:var(--mono);font-size:15px;font-weight:700;margin:0 0 12px}
small{color:var(--muted)}
header p{margin:0}
.controls{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 24px}
button{display:inline-flex;align-items:center;gap:7px;background:transparent;
color:var(--ink);border:1px solid var(--line);border-radius:4px;
padding:8px 14px;font:inherit;font-size:14.5px;font-weight:600;cursor:pointer}
button svg{flex:0 0 auto}
button:hover{border-color:var(--amber);color:var(--amber)}
button:focus-visible{outline:2px solid var(--amber);outline-offset:2px}
button.primary{background:var(--amber);border-color:var(--amber);color:#1a1405}
button.primary:hover{background:#c2912f;color:#1a1405}
button.danger{color:var(--neg)}
button.danger:hover{border-color:var(--neg);color:var(--neg)}
.card{background:var(--panel);border:1px solid var(--line);border-radius:4px;
padding:20px 24px;margin:0 0 16px;overflow-x:auto}
#account{border-left:4px solid var(--amber);font-family:var(--mono);
font-size:14.5px}
#account h3{font-size:20px;margin-bottom:6px}
table{width:100%;border-collapse:collapse;font-family:var(--mono);
font-size:13.5px;font-variant-numeric:tabular-nums;white-space:nowrap}
th{color:var(--muted);font-weight:600;text-align:left;
padding:6px 16px 8px 0;border-bottom:1px solid var(--line)}
td{padding:7px 16px 7px 0;border-bottom:1px solid #212a24;text-align:left}
tr:last-child td{border-bottom:0}
.pos{color:var(--pos)}.neg{color:var(--neg)}
#activity{font-size:14px}
#activity div{padding:5px 0;border-bottom:1px solid #212a24}
#activity div:last-child{border-bottom:0}
#activity small{font-family:var(--mono);font-size:12.5px;margin-right:8px}
@media(max-width:640px){body{padding:24px 16px 40px}.card{padding:16px}}
</style></head><body>
<header>
<h1>AI Trading Revolution — Live DEMO</h1>
<p><small>Demo money only (₹1,00,000 paper). No real broker, no real orders.
Auto-refreshes every 10s.</small></p>
</header>
<div class="controls">
<button class="primary" onclick="post('/demo/start')"><svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M6 4l14 8-14 8z"/></svg>Start</button>
<button onclick="post('/demo/tick')"><svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" aria-hidden="true"><path d="M13 2L4 14h6l-1 8 9-12h-6l1-8z"/></svg>Agent tick</button>
<button onclick="post('/demo/stop')"><svg width="13" height="13" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true"><path d="M6 4h4v16H6zM14 4h4v16h-4z"/></svg>Stop</button>
<button class="danger" onclick="if(confirm('Reset demo account?'))post('/demo/reset')"><svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M3 12a9 9 0 1 0 3-6.7"/><path d="M3 4v5h5"/></svg>Reset</button>
</div>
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
