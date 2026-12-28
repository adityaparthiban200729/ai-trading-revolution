# AI Autonomous Algorithmic Trading — Self-Evolving Paper-Trading Agent

An honest, research-grade system: ML models rank 20 liquid NIFTY 50
stocks, a **genetic algorithm evolves the strategy every quarter**, a
**hard risk gate** can veto any trade, and everything runs on
**demo/paper money (₹1,00,000)** — backtest, live demo account and API.
No broker, no real orders, no API keys for trading.

> ⚠️ **Not financial advice.** Learning/research project. Past
> performance does not predict future returns. Do not trade real money
> based on this.

## Run the backtest + evolution (Mac / VS Code)

```bash
cd ai-trading-revolution
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

One command: real NSE data (yfinance, cached), **pre-OOS design
validation**, 6 generations of evolution, out-of-sample paper trading,
baselines, charts. Takes ~4 minutes on a small machine.

## Run the live DEMO account + API + dashboard

```bash
uvicorn api:app --reload --port 8000
# Dashboard:  http://localhost:8000/
# API docs:   http://localhost:8000/docs
```

The demo account is a proper live-running paper account: state
(cash, positions, orders, activity, equity history) persists in
`demo_account.json`; an agent **tick** fetches latest prices,
generates signals with the validated model, and rebalances the demo
portfolio through the risk gate. Watch equity/positions/orders update
on the dashboard.

```bash
curl -X POST localhost:8000/demo/reset     # fresh ₹1,00,000 demo money
curl -X POST localhost:8000/demo/start     # start agent
curl -X POST localhost:8000/demo/tick      # signals -> paper rebalance
curl localhost:8000/demo/account           # cash / equity / PnL
curl localhost:8000/demo/positions
curl localhost:8000/demo/orders
curl localhost:8000/demo/activity
curl localhost:8000/signals                # latest ranked predictions
curl localhost:8000/portfolio
curl localhost:8000/metrics                # backtest metrics
curl localhost:8000/evolution              # champion history
curl localhost:8000/risk                   # risk gate status/limits
curl -X POST localhost:8000/paper/trade -H 'Content-Type: application/json' \
  -d '{"ticker":"RELIANCE.NS","side":"BUY","quantity":1,"price":1228.8}'
```

Optional API-key auth: set `TRADING_API_KEY` in the environment and
send header `X-API-Key: <key>`. Unset = local-dev open. No secrets in
code. CORS enabled; request validation via pydantic.

### Live execution rules (added 2026-12-28, after first live day)

First live day evidence: **35 orders in 4 intraday ticks on one daily
signal**, 24 orders under ₹500 (smallest ₹9.70), LT bought 09:15 →
sold 13:00 → re-bought 15:00 (~₹60 costs), cash always ~₹0. The
backtest's monthly rebalance never churned like this; the live tick
path had no execution discipline. Fixes (declared in `broker.py`,
live-demo only — **not** backtest parameters, v4 OOS not rerun/tuned):

| Live mistake | Fix |
|---|---|
| Tiny ₹10–400 trims bleed costs | Minimum trade size max(₹500, 0.5% equity); full/risk exits exempt |
| Rebalancing on <2pp drift | 2pp no-trade band per holding |
| LT flip-flop same day | Fully sold → no re-buy for 2 trading days; new buy → no same-day full exit (risk-forced exempt); blocked flip-flops logged to activity |
| 4 ticks churned on same daily signal | Signal-date guard: repeat-signal intraday ticks only mark-to-market + risk checks (act only on >5pp drift/risk breach); max 1 rebalance per trading day |
| Unbounded daily churn | Daily one-way turnover cap 30% of equity (risk/full exits and initial deployment exempt) |

Diversified top-8 and the hard 25%/stock risk gate are unchanged.
Skipped/blocked counts are returned as `execution_report` on every
tick and shown at `/risk`. Replay of 2026-12-28 through the new rules
(`.venv/bin/python test_live_rules.py`, copy account only):
**35 orders / ₹128.20 costs / 24 tiny orders → 5 orders / ₹74.54 /
0 tiny**, LT bought once and held, 8 final positions, ₹1,045 cash.
Honest trade-off: rules can leave some cash idle and delay a genuine
rotation by the cooldown — that is the price of not churning.

**Broker adapter:** `broker.py` defines a `BrokerAdapter` interface.
`DemoBroker` is implemented (demo money). `ZerodhaKiteAdapter` is a
**hard-blocked stub** — not connected, no credentials, raises if used.
A real broker plugs in later only with Aditya's explicit approval and
his own credentials via a secure flow, risk gate still in front.

## How it works (v4 — mistake rectification)

1. **Features (no lookahead)** — v3 ranks + v4 earnings/vol-event
   proxies (downside vol, vol shock, |return| z, volume spike,
   results-season flag). **No news sentiment**: checked 2026-12-27,
   yfinance news returns only ~10 recent items/ticker — no free
   point-in-time archive for NSE 2019–2025, so sentiment is NOT
   faked. Future work: collect headlines point-in-time going
   forward, FinBERT-score, lag 1 day, validate pre-OOS before use.
2. **Models** — XGBoost + ExtraTrees + Ridge rank-averaged ensemble,
   stronger regularisation options; optional **meta-labelling**
   secondary logistic filter (calibrated P(beat median)).
3. **Pre-OOS validation** — 70 v4 configs, folds ending 2025-06-30,
   **purged + embargoed** training (+5d), **benchmark-aware
   variance-penalised fitness** (Sharpe + 0.5·excess vs buy&hold
   − DD − turnover; robust = 0.35·mean + 0.45·worst − 0.5·std).
   OOS evaluated once, never tuned on.
4. **Evolution** — simpler genome, mutation 0.10, promotion margin
   0.30 (champion persistence), champion starts as validated default.
5. **Portfolio options validated pre-OOS** — core-satellite,
   continuous regime exposure scaling, abstention, cost swap-margin,
   turnover-cap gene, monthly rebalance.
6. **Risk gate (hard, non-evolvable)** — unchanged: 25% max/stock,
   −20% kill-switch, >65% vol veto, −12% stop-loss.
7. **Statistics** — PSR, deflated Sharpe (cumulative ~197 trials),
   block-bootstrap 95% CIs.

### Mistake → fix → validation verdict → OOS result

| Mistake | Fix tried | Validation (pre-OOS) | OOS outcome |
|---|---|---|---|
| Overfits past | purge+embargo, simpler genome, strong reg, variance-penalised fitness, margin 0.30 | ✅ strong-reg ens3 won Stage A (+0.366 vs v3 baseline −0.165) | Evolved +7.47% vs v3 +2.58%; but one quarter −13.81% — overfit reduced, not cured |
| Weak prediction 56% | meta-labelling, abstention, min-edge hurdle | ❌ meta/abstain/edge rejected for default (meta configs −0.072/−0.043 < winner); evolution later used meta gens 3–5 | Direction accuracy 54.5% — still weak, honest |
| Trails buy&hold | benchmark-aware fitness, core-satellite | ✅ fitness adopted; ❌ core rejected (core 0.3 fitness 0.376 < 0.401) | +7.47% finally beats buy&hold +3.87% on return |
| Costs eat profit | swap margin, turnover cap, monthly rebalance | ✅ monthly won; ❌ margin/cap rejected (near-tie 0.670 vs 0.675) | Turnover 19.4%/wk (v3 21.8%, v1 103%) |
| Regime blindness | continuous exposure scaling | ⚠️ regime accepted but binary `half` beat `scale` in Stage B | Default (half) −2.83%; evolved champions mostly regime=none |
| No news/sentiment | event proxies; sentiment checked, not faked | ✅ event features in winning config | FinBERT sentiment = future work |
| Statistically weak | PSR/DSR cumulative + bootstrap CI | — | PSR 0.74, **deflated Sharpe 0.013**, Sharpe 95% CI [−1.48, +2.30] — **still not significant** |

## v4 result (honest)

Validation winner: **ens3 + v4 event features + strong regularisation,
top-8, monthly, inverse-vol, regime=half** (core/abstain/meta/margin
rejected by validation — kept in genome space for evolution).

OOS 2025-07-01 → 2026-12-24, ₹1,00,000 virtual, 15 bps/side:

| Strategy | Return | Sharpe | Sortino | MaxDD | Win% | Turnover/wk | Final ₹ |
|---|---|---|---|---|---|---|---|
| **Self-evolving v4** | **+7.47%** | **0.521** | 1.090 | −16.56% | 52.0 | 19.4% | 107,472 |
| v4 validated default (no evolution) | −2.83% | −0.029 | −0.043 | −14.66% | 48.6 | 14.7% | 97,171 |
| Self-evolving v3 | +2.58% | 0.417 | 0.743 | −9.96% | 46.7 | 21.8% | 102,583 |
| Self-evolving v2 | −10.51% | −0.307 | −0.555 | −25.06% | 46.7 | 33.5% | 89,491 |
| Self-evolving v1 | −16.70% | −0.256 | −0.358 | −26.39% | 52.0 | 103.0% | 83,299 |
| Default XGBoost v2 (no evolution) | +5.87% | 0.832 | 1.670 | −18.08% | 50.0 | 121.9% | 105,869 |
| Buy & hold equal-weight | +3.87% | 0.264 | 0.471 | −14.96% | 54.1 | 0% | 103,866 |
| Momentum top-5 | −13.95% | −0.382 | −0.584 | −25.20% | 40.5 | 50.5% | 86,054 |

Read honestly: v4 evolved is the best return yet and finally beats
buy-and-hold, with lower turnover — but drawdown is worse than v3
(−16.56% vs −9.96%), one OOS quarter lost −13.81%, direction
accuracy is 54.5%, and **deflated Sharpe probability is 0.013**
(PSR 0.74; bootstrap Sharpe CI includes zero): still NOT
statistically convincing evidence of skill. The validated default
lost money OOS despite winning validation — regime/selection bias
remains the central finding. Further tuning on this OOS would be
overfitting; next honest step is live demo trading on future data.

## Architecture

```
data.py         Real NIFTY50 daily data (yfinance) + labelled synthetic fallback
features.py     Rank/sector/regime features, rank target — NO lookahead
model.py        XGBoost / ExtraTrees / Ridge rank-averaged ensemble
validation.py   Pre-OOS nested walk-forward design selection
backtest.py     Walk-forward engine, inv-vol sizing, regime filter, costs
evolution.py    Genetic algorithm, robust fitness, champion hysteresis
risk.py         Hard risk gate with veto power (non-evolvable)
paper_trade.py  Backtest paper simulator (ledger, costs, equity)
broker.py       Broker interface + live DEMO broker + Zerodha stub (blocked)
agent_live.py   Latest signals + live demo agent tick
api.py          FastAPI service + live dashboard (demo money only)
memory.py       Agent memory: every decision + outcome
metrics.py      Return/Sharpe/Sortino/maxDD + PSR/deflated Sharpe
main.py         Validation -> evolution -> OOS -> outputs
```

## Outputs

`results.json` (v1–v4 comparison, significance, bootstrap CIs), `validation.json`
(every config tried pre-OOS), `equity_curve.png`,
`evolution_fitness.png`, `trades.csv`, `evolution_log.csv`,
`champion_history.json`, `agent_memory.csv`, `demo_account.json`
(live demo state).

## Honest limitations

- Survivorship bias (today's constituents applied to history).
- Close-price fills; no intraday slippage/liquidity beyond 15 bps.
- No taxes/STT/brokerage slabs beyond flat cost.
- 70 v4 + 55 v3 validation configs on shared folds → winner's score biased up;
  deflated Sharpe reported for exactly this reason.
- Market prediction is genuinely hard; expect stretches of losing to
  buy-and-hold. That honesty is the point of the project.
