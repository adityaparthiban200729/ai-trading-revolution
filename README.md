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
| Paired rotation half-executes (simulated 2026-12-28 evening: queued sell LT ~₹13,012 → buy UltraTech ~₹10,142 would half-execute at the Tue expiry tick — expiry rule blocks the buy after 14:00, sell fills, ~₹12,983 idle cash in 7 holdings) | **Paired-rotation deferral**: when a replacement new buy is blocked (expiry / fundamentals filter with no passing replacement / circuit block / re-buy cooldown), the paired full-exit sell defers to the next trading day too and the whole rotation is re-queued (`execute_on_or_after`, logged in activity + `deferred_rotations` in the tick report). Risk-gate-forced sells (stop-loss/kill-switch/vol veto/cap breach) never defer. Capped at 3 deferrals so a stale target cannot loop forever |
| Turnover-cap rotation half-executes (daily mistake review 2026-12-29: Tue tick itself 0 orders — expiry deferral worked — but simulating Wed's queued 3-name rotation showed the SBIN replacement buy cap-skipped after all 3 full-exit sells filled, ~₹10,436 idle cash in 7 holdings; the cap was only checked in the execution loop, after sells filled) | **Turnover-cap pre-check** in `broker.py`: simulate the candidate sequence before executing; a replacement new buy the 30% one-way cap would block joins the paired-rotation deferral (paired largest full-exit sell defers too, whole rotation re-queued). Wed simulation after fix: 5 orders (SELL HINDUNILVR/KOTAKBANK, BUY ULTRACEMCO/TITAN/BHARTIARTL top-up), SBIN buy + ASIANPAINT sell deferred to Thu, 8 holdings, ₹0 idle cash, one-way turnover 22.33%. Test case 7 in `test_paired_rotation.py` (copy account only) |

| Fresh daily signal silently dropped (preflight 2026-12-29 morning: when a queued T+1 target executed, `agent_tick` never queued that day's fresh signal — Tue signal dropped, Wed would execute Mon's two-day-old target and drop Wed's signal too) | **Signal pipeline fix** (`queue_fresh_signal` in `agent_live.py`): after executing a pending target, the fresh signal is queued for the next trading day; a fresher signal supersedes a paired-rotation deferral queued during execution (logged in activity), and same/older signals are never re-queued. Test: `.venv/bin/python test_signal_pipeline.py` (copy account only) — Tue expiry 0 orders/8 holdings, Tue signal queued for Wed superseding the deferred Mon rotation; Wed both legs execute and Wed signal queues for Thu |
| Morning tick defeated by stale price stamp (preflight 2026-12-29: daily tick moved ~16:38 → ~09:40 IST so Tuesday expiry no-new-buys-after-14:00 stops blocking every Tuesday — but guards judged on the price timestamp alone: at 09:40 Yahoo (~15m delayed) can still show yesterday's last bar, and the daily fallback stamps today 15:30, a future time that re-triggers the expiry block and leaves a due rotation unexecuted another day) | **Effective execution time** (`effective_trade_datetime` in `agent_live.py`): a tick running inside today's session executes at run time when the price stamp is stale (earlier day) or future (15:30 daily stamp); fresh in-session stamps and post-close close-fill modelling unchanged, real price timestamp still reported. Test: `.venv/bin/python test_morning_tick.py` (copy only) — Wed 2026-12-30 09:40 sim: 5 orders, 8 holdings, ₹0 idle, SBIN+ASIANPAINT deferred Thu; Tue expiry 09:40 new buy allowed. Morning pipeline: at 09:40 the latest complete signal is yesterday's, so a fresher T+1-eligible signal supersedes a stale deferred queue and executes that morning (`supersede_stale_pending`) instead of pushing the fresh signal another day out |
| Queued-execution orders stamped with queue-time prices (daily mistake review 2026-12-30: Wed 09:40 tick filled 5 orders at fresh Wed prices, but every order/activity reason said "prices as of 2026-12-29 15:25" — `execute_pending` reused the pending target's queue-time reason, so the audit trail claimed stale prices that were never traded at) | **Execution price stamp** (`execute_pending(price_as_of=...)` in `broker.py`, passed by `agent_tick`): queued T+1 order reasons now read "signals as of <queued signal date>, prices as of <actual execution price timestamp> [queued T+1 execution]". Test: `.venv/bin/python test_signal_pipeline.py` (copy account only) asserts the exact reason string on both rotation legs |

Diversified top-8 and the hard 25%/stock risk gate are unchanged.
Skipped/blocked counts are returned as `execution_report` on every
tick and shown at `/risk`. Replay of 2026-12-28 through the new rules
(`.venv/bin/python test_live_rules.py`, copy account only):
**35 orders / ₹128.20 costs / 24 tiny orders → 5 orders / ₹74.54 /
0 tiny**, LT bought once and held, 8 final positions, ₹1,045 cash.
Paired-rotation test (`.venv/bin/python test_paired_rotation.py`,
copy account only): Tue 2026-12-29 expiry tick **before** = 1 order
(SELL LT ₹13,012), ₹12,983 idle cash, 7 holdings → **after** = 0
orders, ₹0 idle, 8 holdings retained, rotation queued; Wed
2026-12-30 both legs execute (SELL LT ₹13,012 + BUY UltraTech
₹10,142, 8 holdings). Risk-forced (stop-loss) sell still executes
on expiry day; fundamentals-blocked replacement also defers.

Honest trade-off: rules can leave some cash idle and delay a genuine
rotation by the cooldown — that is the price of not churning.
(Replaying that day under the Indian cost stack below: 5 orders /
₹85.87 — DP charges make small sells dearer than flat 15 bps did.)

### Indian-market realism (added 2026-12-28)

From the Indian-market deep-research report (2026-12-28; Zerodha
charges verified live at https://zerodha.com/charges; NSE holiday
circulars 172/2025 + 212/2025 for 2026 and 173/2026 + 179/2026 for
2027). Live-demo only — the v4 backtest keeps its declared flat
15 bps/side and was **not** rerun or retuned with any of this.

| Indian-market lesson | Implementation |
|---|---|
| Delivery costs are tax-dominated, not flat 15 bps | Real stack in `india_costs.py`: STT 0.1% both sides, stamp 0.015% buy, NSE txn 0.00307%, SEBI ₹10/crore, GST 18% on brokerage+txn+SEBI, brokerage ₹0, DP ₹15.34/scrip/day on sells (once per ticker per day). ₹1L round trip = **₹237.82** (buy ₹118.74 + sell ₹119.08). `DEMO_COST_MODEL=flat15` keeps the old model for comparison |
| Market has a clock and a calendar | `market_calendar.py`: NSE holidays 2026–2027 hardcoded with sources, session 09:15–15:30 IST. A tick whose **price timestamp** is on a holiday/weekend or outside the session is mark-to-market only — no orders. (Price timestamp, not run time, so a post-close run valuing at the 15:30 close still models a close fill; stale weekend prices can never trade. Exception since the ~09:40 morning tick: an in-session run with a stale/future price stamp executes at run time — see morning-tick row above.) Muhurat sessions not modelled — agent sits them out |
| NIFTY expiry is Tuesday; late expiry flow is large-player hedging | Expiry-day flag in every tick report (shifts to previous trading day if Tuesday is a holiday); declared rule: **no new buys after 14:00 IST on expiry day** |
| Gaps and circuits: stops may not fill | Declared thresholds vs last tick price: move >5% → fills take 10 bps adverse slippage; move >10% → sells of that name blocked that tick and logged. (NIFTY 50 names have no fixed band, only a dynamic operating range — this is a conservative model, not an exchange rule) |
| Decision at bar *t* executes at *t+1*, never at *t* close | No-look-ahead guard: signals dated D cannot trade before the next trading day. Same-day signals are **queued** (`pending_rebalance`) and executed by a later tick at that day's prices; signal date vs execution date logged in every report |

Tests (`.venv/bin/python test_india_realism.py`, copy accounts only):
₹1L round trip ₹237.82 vs flat15 ₹300; DP charged once per scrip per
day; holiday and after-hours ticks place 0 orders; expiry-after-14:00
new buy blocked; −12% move blocks the sell; +6.7% gap fill slips
₹1600 → ₹1601.60; same-day signal blocked, queued target executes
next trading day. Real `demo_account.json` untouched by tests.

Honest trade-offs: real costs are *lower* than flat 15 bps on large
delivery orders but *higher* on small sells (DP ₹15.34 flat), so
tiny exits are punished more — by design. The T+1 queue means the
agent always trades one day behind its freshest signal; that is the
honest price of no look-ahead, and it will sometimes miss a move.
Expiry/circuit guards can block a genuine exit for a tick; the risk
gate still forces exits on later ticks once the move settles.

### Screener.in fundamentals overlay (added 2026-12-28)

The price model never asked whether a company is actually good.
`fundamentals.py` fetches each universe stock's screener.in
consolidated page (market cap, PE, book value, dividend yield, ROCE,
ROE, 3y/TTM sales & profit growth, borrowings/reserves → D/E,
promoter holding), politely (1 req/2s, 7-day cache in
`fundamentals_cache.json`, no login) and computes a declared
0–100 quality score: ROCE 25 + ROE 20 + profit growth 15 + sales
growth 10 + low debt 15 (bank/NBFC balance sheets neutral) + PE vs
universe median 15; missing data scores 40% of that component.

**Honesty:** Screener is a *current snapshot*, not point-in-time
history. Backfilling today's PE/ROE into past years would be
look-ahead, so this is a **live overlay only** — never in the v4
backtest/OOS, which was not rerun or retuned. Declared live rules:
new buys scoring **<35 are blocked** (replaced by next ranked
candidate), holdings **<25 are flagged for review** (never
force-sold; exits belong to the risk gate), missing/blocked data
means no filter for that name and the tick never crashes.
`FUNDAMENTALS_FILTER=0` disables; `FUNDAMENTALS_FETCH=0` is
cache-only. Scores appear in every tick report (`fundamentals`)
and at `GET /fundamentals`.

First fetch 2026-12-28: all 20 names, no warnings, universe PE
median 24.2. Scores ranged INFY 87.6 / TCS 87.2 down to RELIANCE
57.7 / KOTAKBANK 57.0 — i.e. **nothing in this blue-chip universe
currently trips the <35 block**; it is a guardrail against weak
fundamentals entering, not an active signal. Bank D/E and a few
promoter holdings (ITC/L&T have no promoter) parse as missing and
score neutrally. Tests: `.venv/bin/python test_fundamentals.py`.

### Upgrades (added 2026-12-30, Aditya delegated "do things which you like")

Both are live-demo only; the v4 model, backtest and OOS are untouched
and nothing was tuned on results. Agent is still v4, not v5.

**1. News sentiment collection — collection only, NOT traded.**
No free point-in-time news archive exists for NSE 2019–2025, so
backfilling headlines would be look-ahead. `news_sentiment.py`
instead collects from today forward: each tick (guarded try/except,
never crashes the tick; `NEWS_COLLECTION=0` disables) fetches
yfinance headlines for the 20 universe stocks and appends new ones
(dedupe on ticker+url/title) to `news_log.jsonl` with ticker, title,
source/publisher, url, `published_at` (as Yahoo reports it),
`collected_at` (IST — when we honestly knew it), and a simple
declared frozen lexicon score in [−1, 1] ((pos−neg)/(pos+neg) over
matched words). `daily_aggregate()` gives per-ticker count + mean
score by collected date. Seeded 2026-12-30 10:20 IST: **164
headlines, 19/20 tickers** (ITC returned none; some published dates
are days old — the collected_at stamp is the honest one). By the
Feb 2027 review there will be ~5 weeks of genuine point-in-time
data to validate a sentiment feature on, instead of guessing.
Sentiment does not affect signals, weights, or orders.

**2. Realistic paper fills — spread drag.**
Orders previously filled exactly at the quote, flattering the demo.
Declared model in `broker.py`: **BUY fills at quote +5 bps, SELL at
quote −5 bps** (liquid NIFTY names, half-spread + impact at our
size), on top of the existing >5% gap slippage (10 bps). Quantity
is decided at the quote; every order logs `quote_price`, fill
`price`, `spread_bps`, `gap_slippage_bps`, total `slippage_bps`
and `slippage_cost_inr`. No partial fills — a ~₹10k order is far
below 2% of any universe name's daily volume, so partials would be
theatre. `REALISTIC_FILLS=0` disables the spread (gap slippage
stays). Replay of Wed 2026-12-30's 5 orders on a copy: gross
₹44,779, spread drag **₹22.38** (e.g. UltraTech quote ₹11,820 →
fill ₹11,825.91). Small per day, honest in aggregate — exactly the
cost a real market order pays that the demo was hiding.

Tests (copy accounts/temp files only, real demo hash unchanged):
`.venv/bin/python test_upgrades.py` (lexicon, dedupe, aggregate,
disabled flags, buy 1000→1000.50 / sell 1000→999.50);
`test_india_realism.py` updated for 10+5 bps gap fills (1600 →
1602.40) and flat15 cost on the fill value. Note:
`test_morning_tick.py` section 2 is state-dependent — it simulates
Wed 09:40 on a copy of the live demo, so after Wed's real tick
executed it no longer applies (fails identically with
`REALISTIC_FILLS=0`; pre-existing, not caused by these upgrades).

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
india_costs.py  Real Indian delivery cost stack (STT/stamp/txn/SEBI/GST/DP)
market_calendar.py  NSE holidays 2026-27, session + Tuesday expiry guards
fundamentals.py Screener.in quality score overlay (live only, no look-ahead)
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
- Backtest: close-price fills, flat 15 bps/side, no STT/DP slabs.
  Live demo now uses the real delivery stack + calendar/gap/T+1
  guards (above); backtest and live costs therefore differ, on
  purpose, until a future version revalidates with real costs.
- 70 v4 + 55 v3 validation configs on shared folds → winner's score biased up;
  deflated Sharpe reported for exactly this reason.
- Market prediction is genuinely hard; expect stretches of losing to
  buy-and-hold. That honesty is the point of the project.
