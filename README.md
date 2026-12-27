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
baselines, charts. Takes ~10 minutes on a small machine.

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

**Broker adapter:** `broker.py` defines a `BrokerAdapter` interface.
`DemoBroker` is implemented (demo money). `ZerodhaKiteAdapter` is a
**hard-blocked stub** — not connected, no credentials, raises if used.
A real broker plugs in later only with Aditya's explicit approval and
his own credentials via a secure flow, risk gate still in front.

## How it works

1. **Features (no lookahead)** — returns/momentum (5–120d), MA
   distances, RSI, volatility, volume, 52-week-high distance,
   sector-relative momentum, market-regime features (index vs 200DMA,
   index vol, breadth), all as cross-sectional ranks.
2. **Models** — XGBoost, ExtraTrees, Ridge; ensembles average
   cross-sectional prediction ranks. Target = cross-sectional rank of
   next-5-day return (relative performance, matching top-k portfolios).
3. **Pre-OOS validation** — every design choice is selected on inner
   walk-forward folds ending **2025-06-30** (`validation.py`,
   `validation.json`). The final OOS period is evaluated **once** and
   never used for tuning.
4. **Evolution** — population of strategy genomes scored walk-forward
   with costs on trailing 36 months (3 robust sub-periods); champion
   starts as the validated default; challenger needs +0.20 fitness to
   replace it; champion trades the next quarter out-of-sample.
5. **Portfolio** — top-k, buffer/no-trade band, turnover cap,
   inverse-vol or equal sizing, biweekly/monthly rebalance, optional
   index<200DMA regime filter (validated pre-OOS).
6. **Risk gate (hard, non-evolvable)** — max 25% per stock, −20%
   drawdown kill-switch (halt 4 cycles), >65% vol veto, −12% weekly
   stop-loss. Evolution proposes; the gate disposes.
7. **Memory** — every decision logged (`agent_memory.csv`).

## v3 result (honest)

Validation (pre-OOS folds 2021-07→2025-06): Stage A winner
**ExtraTrees + rank target + v3 features** (fitness +0.863; ens3 close
behind +0.849, best mean Sharpe 1.825). Stage B winner: **top-8,
biweekly, inverse-vol, regime filter off** (fitness +1.237; regime=half
nearly tied +1.218 — the filter did not earn its place pre-OOS).

OOS 2025-07-01 → 2026-12-24, ₹1,00,000 virtual, 15 bps/side:

| Strategy | Return | Sharpe | Sortino | MaxDD | Win% | Turnover/wk | Final ₹ |
|---|---|---|---|---|---|---|---|
| **Self-evolving v3** | **+2.58%** | **0.417** | 0.743 | **−9.96%** | 46.7 | **21.8%** | 102,583 |
| v3 validated default (no evolution) | −8.46% | −0.198 | −0.340 | −18.50% | 48.6 | 30.4% | 91,542 |
| Self-evolving v2 | −10.51% | −0.307 | −0.555 | −25.06% | 46.7 | 33.5% | 89,491 |
| Self-evolving v1 | −16.70% | −0.256 | −0.358 | −26.39% | 52.0 | 103.0% | 83,299 |
| Default XGBoost v2 (no evolution) | +5.87% | 0.832 | 1.670 | −18.08% | 50.0 | 121.9% | 105,869 |
| Buy & hold equal-weight | +3.87% | 0.264 | 0.471 | −14.96% | 54.1 | 0% | 103,866 |
| Momentum top-5 | −13.95% | −0.382 | −0.584 | −25.20% | 40.5 | 50.5% | 86,054 |

Read honestly: v3 evolution finally beats its own validated default,
v1 and v2, with the lowest drawdown and turnover — but it still
trails buy-and-hold on return and the old default XGBoost overall.
**Deflated Sharpe probability is 0.021** (PSR vs zero 0.69; ~91
configs tried): not statistically convincing evidence of skill.
Validation-fold returns were far stronger than OOS — regime change /
selection bias is real, and that gap is itself the finding. Further
tuning against this OOS period would be overfitting; the honest next
step is live demo trading on future data (now running via the API).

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

`results.json` (v1/v2/v3 comparison, significance), `validation.json`
(every config tried pre-OOS), `equity_curve.png`,
`evolution_fitness.png`, `trades.csv`, `evolution_log.csv`,
`champion_history.json`, `agent_memory.csv`, `demo_account.json`
(live demo state).

## Honest limitations

- Survivorship bias (today's constituents applied to history).
- Close-price fills; no intraday slippage/liquidity beyond 15 bps.
- No taxes/STT/brokerage slabs beyond flat cost.
- 55 validation configs on shared folds → winner's score biased up;
  deflated Sharpe reported for exactly this reason.
- Market prediction is genuinely hard; expect stretches of losing to
  buy-and-hold. That honesty is the point of the project.
