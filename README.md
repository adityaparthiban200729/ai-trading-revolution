# AI Autonomous Algorithmic Trading — Self-Evolving Paper-Trading MVP

An honest, research-grade MVP: an XGBoost model predicts next-week returns
for 20 liquid NIFTY 50 stocks, a **genetic algorithm evolves the strategy
every quarter**, a **hard risk gate** can veto any trade, and everything is
**paper trading with virtual money (₹1,00,000)** — no broker, no real
orders, no API keys.

> ⚠️ **Not financial advice.** This is a learning/research project.
> Past performance does not predict future returns. Do not trade real
> money based on this.

## Run it on your Mac (VS Code)

```bash
cd ai-trading-revolution
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

That's it — one command runs the whole thing: data download (real NSE
daily prices via `yfinance`, cached in `data_cache.csv` after first run),
feature engineering, 6 generations of evolution, out-of-sample paper
trading, baselines, charts and reports. Takes a few minutes.

> Tip: delete `data_cache.csv` to force a fresh data download.
> If `xgboost` install fails on your Mac, install Xcode command-line tools
> (`xcode-select --install`) and retry; the code also falls back to
> scikit-learn's gradient boosting automatically if XGBoost is missing.

## How the self-evolving loop works (simple version)

Think of it like breeding racehorses, but for trading strategies:

1. **Population** — 8 strategy "variants" (genomes). Each genome is a set
   of genes: XGBoost hyper-parameters, which feature set to use, how many
   stocks to hold (top-k), and how strong a signal must be before buying.
2. **Fitness test** — every quarter (one *generation*), each variant is
   scored by walk-forward paper trading on the **trailing 36 months**
   (three 12-month sub-periods), with transaction costs (15 bps per
   side) included. Robust fitness = 0.5×mean + 0.5×worst sub-period of
   (Sharpe − 1.5×drawdown − 1.0×turnover), so a variant can't win by
   churning trades, taking huge risks, or fitting one lucky year.
3. **Champion / challenger** — last quarter's champion always enters the
   arena. A challenger is promoted only if it **beats the champion by +0.20
   fitness** (hysteresis). The default genome starts as incumbent.
4. **Breed** — the top variants survive (elites); the rest of the next
   population is made by crossover (mixing genes of two parents) +
   mutation (random small gene changes). Weak variants die.
5. **Trade out-of-sample** — the champion then paper-trades the **next
   quarter** — data it has never seen — retraining every rebalance (biweekly) on a rolling
   4-year window as new data arrives. Its real score is that quarter's
   result (self-evaluation), logged in `champion_history.json`.
6. **Memory** — every single decision (date, stock, prediction, features,
   whether it was bought, what actually happened) is logged to
   `agent_memory.csv`, so you can audit exactly what the agent thought vs
   what the market did.

### Anti-overfitting guards (why this isn't hype)

- Evolution only ever sees data **before** the quarter it trades.
- Fitness includes **transaction costs** and penalises drawdown/turnover.
- Generations are **capped** (6) and the population is small.
- The **risk gate is not evolvable**: max 25% in one stock, −20% drawdown
  kill-switch (halt 4 weeks), stocks with >65% annualised volatility are
  vetoed, −12% weekly stop-loss excludes a stock next cycle. Evolution
  proposes; the risk gate disposes.
- Results are reported **against baselines** (buy-and-hold, momentum,
  non-evolved XGBoost) over the identical period — even if the agent loses.

## Architecture

```
data.py         Real NIFTY50 daily data (yfinance) + labelled synthetic fallback
features.py     Returns, MAs, RSI, volatility, volume — NO lookahead.
                Target = next 5-trading-day return.
model.py        XGBoost regressor (sklearn fallback)
risk.py         Deterministic risk gate with veto power (hard limits)
paper_trade.py  Virtual-money simulator: ledger, costs, equity curve
backtest.py     Walk-forward engine: biweekly rebalance + buffer band + turnover cap,
                training samples only if their target window already ended
evolution.py    Genetic algorithm: population, fitness, crossover, mutation,
                champion/challenger promotion
memory.py       Agent memory: every decision + outcome, accuracy summary
metrics.py      Return, Sharpe, Sortino, max drawdown, win rate, turnover
main.py         Runs everything end-to-end and writes all outputs
```

## Outputs (after `python main.py`)

| File | What it is |
|---|---|
| `results.json` | All metrics vs baselines, memory summary, veto log |
| `equity_curve.png` | Equity curves: agent vs baselines |
| `evolution_fitness.png` | Best/mean fitness per generation |
| `evolution_log.csv` | Every variant, every generation: genes + fitness |
| `champion_history.json` | Champion genome + out-of-sample score per quarter |
| `trades.csv` | Every paper trade (date, stock, buy/sell, ₹ value, cost) |
| `agent_memory.csv` / `.json` | Every decision: prediction vs actual outcome |
| `data_cache.csv` | Cached real price data |

## Honest limitations

- **Survivorship bias**: today's NIFTY 50 constituents, applied to history.
- **Weekly, close-price fills**: no intraday slippage, gaps, or liquidity
  limits modelled beyond the 15 bps cost.
- **No taxes / STT / brokerage slabs** beyond the flat cost assumption.
- Evolution can still overfit the trailing window (v2 reduced but did
  not eliminate this — see below); that's exactly why the
  traded quarter is always out-of-sample and baselines are shown.
- Market prediction is genuinely hard — the research behind this project
  found even the best published ML models explain only ~0.3–0.4% of
  monthly return variance. Expect the agent to sometimes lose to simply
  buying and holding. That honesty is the point.

## v2: evolution-overfitting fixes (Dec 2026)

v1 result: self-evolving agent **−16.70%** vs default XGBoost +5.87%,
buy & hold +3.87%, momentum −13.95% (same OOS period below). Diagnosis:
overfitting the trailing 12-month fitness window, ~103%/week turnover
bleeding costs, champion replaced every generation.

Fixes were **declared before running v2 and not tuned on the OOS
period**: biweekly rebalance + top-k buffer/no-trade band + 60%
turnover cap per rebalance; fitness on trailing 36 months as three
sub-periods (0.5×mean + 0.5×worst, stronger drawdown/turnover
penalties); +0.20 promotion hysteresis with the default genome as
incumbent champion; regularised genome (depth ≤ 3, lr ≤ 0.05, stronger
`reg_lambda`/`min_child_weight`, top-k ≥ 4); slower adjacent-step
mutation (0.15), 3 elites, champion persistence. Risk gate unchanged
and still non-evolvable.

### Honest v2 result (OOS 2025-07-01 → 2026-12-24, ₹1,00,000, 15 bps/side)

| Strategy | Return | Sharpe | Sortino | MaxDD | Win% | Turnover/wk | Final ₹ |
|---|---|---|---|---|---|---|---|
| Self-evolving agent **v2** | **−10.51%** | −0.307 | −0.555 | −25.06% | 46.7 | **33.5%** | 89,491 |
| Self-evolving agent v1 | −16.70% | −0.256 | −0.358 | −26.39% | 52.0 | 103.0% | 83,299 |
| Default XGBoost (no evolution) | +5.87% | 0.832 | 1.67 | −18.08% | 50.0 | 121.9% | 105,869 |
| Buy & hold equal-weight | +3.87% | 0.264 | 0.471 | −14.96% | 54.1 | 0% | 103,866 |
| Momentum top-5 | −13.95% | −0.382 | −0.584 | −25.20% | 40.5 | 50.5% | 86,054 |

What improved: loss shrank by ~6.2 points, turnover fell 103% → 33.5%
per week, champion promotions fell from 6/6 to 4/6 generations.
What did **not** fix: v2 still loses to the non-evolved default and to
buy & hold. Generation 3's champion had the best robust fitness
(1.07) yet lost −17.59% in its traded quarter — evolution still
selects for past regimes that don't persist. That negative result is
reported as-is; further "fixes" tuned against this same OOS period
would themselves be overfitting. The honest next step is live paper
trading on truly unseen future data, not more backtest tuning.

Note: XGBoost training has small run-to-run nondeterminism (parallel
histogram building), so reruns may differ slightly.

## Ideas to extend (your revolution roadmap)

1. Add FinBERT news-sentiment features and see if evolution keeps them.
2. Add LSTM/Transformer genomes and let evolution choose the model family.
3. Live paper trading: run weekly on fresh data, append to agent memory.
4. Multi-objective fitness (return vs drawdown Pareto front).
5. Only after months of live paper-trading proof: broker API (e.g. Zerodha
   Kite Connect) — with the same risk gate in front. Never before.
