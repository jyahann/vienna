# Vienna

**A personal ML research project for perpetual futures.**

Can a simple model forecast the next hourly return better than predicting
zero? Do its signals survive the cost of opening and closing a position?
Vienna follows a single experiment from historical exchange data to an
auditable report.

![Vienna’s BTCUSDT experiment report showing 4,440 evaluated hours, 146 Ridge trades and an equity chart](docs/vienna-report.png)

## What Vienna does

- Downloads hourly USD-M futures candles from Binance, verifies archive
  checksums and rejects gaps or duplicate timestamps.
- Runs a walk-forward evaluation of a lagged ridge model and compares its
  forecast error with zero and persistence baselines.
- Simulates hourly positions with entry and exit costs and exports a
  standalone HTML report, metrics and every hourly prediction.

## First experiment

On 4,440 evaluated BTCUSDT hours from June 30 through December 31, 2025,
Ridge’s error was slightly higher than the zero baseline. Its 146 simulated
trades returned **−7.84%** after 6 bps of costs per side. The full run used
8,760 hourly candles, with the earlier hours used for initial training.

| Model or baseline | MAE (bps) | RMSE (bps) | Trades | Net return |
| --- | ---: | ---: | ---: | ---: |
| Ridge | 27.64 | 41.79 | 146 | −7.84% |
| Persistence | 39.87 | 58.90 | 2,859 | −96.86% |
| Zero / flat | 27.45 | 41.62 | 0 | 0.00% |
| Always long (hourly round trips) | — | — | 4,440 | −99.61% |

Ridge’s direction accuracy across all evaluated forecasts was 51.67%. Its
maximum drawdown in the simulation was 10.95%.

## Run the default experiment

Use Python 3.10–3.13. The run below uses Binance USD-M BTCUSDT hourly candles
from January through December 2025.

```sh
python3.13 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/vienna
open runs/BTCUSDT_2025-01_2025-12/report.html
```

The first run downloads and SHA-256 verifies the monthly archives from
[Binance Public Data](https://github.com/binance/binance-public-data). Subsequent
runs can reuse the verified cache in `data/binance` without a connection.
`vienna --help` lists the symbol, dates, model and cost options.

Each experiment writes three files.

| File | Contents |
| --- | --- |
| `report.html` | Standalone report with equity curves and a comparison table |
| `metrics.json` | Configuration, data provenance, forecasts and simulation metrics |
| `predictions.csv` | Hourly returns, predictions, positions, costs reflected in net returns, and equity |

## Method

- **Target.** The current hour’s close divided by its open minus one. The model
  predicts this return at the hour boundary using the 48 preceding completed
  candles. Times are UTC. The loader rejects missing, duplicate or unordered
  hours instead of silently filling them.
- **Evaluation.** The model starts with 4,320 historical hours and refits
  every 168 hours using only observations completed before each refit. Within a
  block it uses newly completed candles as lag inputs. Standardization uses
  each training window. Ridge alpha is 25.
- **Baselines.** Zero predicts no price change. Persistence predicts the
  previous hour’s return. In the simulation, zero stays flat and always-long
  opens and closes a long each hour. All series start with the same equity.
- **Simulation.** Model-based strategies trade only when the forecast clears
  the applicable long or short breakeven. A position opens at the candle open
  and closes at its close at 1× entry equity. A fixed 6 bps per side is charged
  on the corresponding fill notional. Fill prices assume zero execution delay.
  Funding, liquidation mechanics and variable market impact are outside the
  simulation.

The default experiment covers one market and one fixed parameter set. Raw
archives and generated run files stay in the local cache and output directories.

## Research roadmap

The [literature review](docs/futures-research.md) and
[implementation roadmap](docs/research-roadmap.md) cover perpetual futures
data, execution, and the first experiments to run. Both are written in Russian.

## Run the multi-market study

```sh
.venv/bin/vienna inventory
.venv/bin/vienna research --phase validation
.venv/bin/vienna research --phase holdout
```

The inventory records the published SHA-256 for each available Binance archive.
The study uses 2021–2024 for initial training, January–December 2025 for
validation, and January–November 2026 for the historical holdout. It refits
weekly using outcomes available at each refit. The trade simulation uses the
same BTCUSDT, ETHUSDT, and SOLUSDT signals under boundary fills, one-minute
delayed fills, and stressed costs. Spot–perp carry also tests a delayed spot leg
and adverse funding and basis scenarios.

Each phase writes `metrics.json`, forecast CSVs and execution ledgers under
`runs/research-<phase>/`. The metrics include the data hashes, source revision,
cost assumptions, missing observations and paired comparisons. The compressed
ledgers reconcile signed price and funding cash flows with commissions, spread,
slippage, execution timing and equity. See `vienna research --help` for a
custom date window or output directory. The [first-pass results](docs/first-pass-results.md)
summarize both historical windows.

## Study funding microstructure

```sh
.venv/bin/vienna microstructure inventory
.venv/bin/vienna microstructure run
```

The [funding-window study](docs/funding-microstructure.md) matches settlements
to later control windows and measures trade flow, delayed price movement, and
top-of-book spreads. The run exports `events.csv`, `open-interest.csv`, and
`metrics.json` under `runs/funding-microstructure/`.

## Compare maker and taker execution

```sh
.venv/bin/vienna maker
```

The [maker execution study](docs/maker-execution.md) replays Binance five-level
books and trades under two queue assumptions. The run separates price and fee
effects and records each partial fill and its source trade in `runs/maker/`.

## Compare carry across venues

```sh
.venv/bin/vienna inventory
.venv/bin/vienna carry-venues
```

The [Binance and Bybit comparison](docs/carry-venues.md) runs identical carry
rules on common dates. It exports funding, signals, execution ledgers, and
paired statistics under `runs/carry-venues/`.

## Run the dated-futures study

```sh
.venv/bin/vienna dated
```

The [CL and VX study](docs/dated-futures.md) compares trend, curve carry, and
calendar spreads using individual contract settlements. Its outputs under
`runs/dated-futures/` include expiration metadata, both sides of each roll, and
daily variation margin.

## Study cross-sectional perpetual signals

```sh
.venv/bin/vienna cross-section data
.venv/bin/vienna cross-section run
```

The [Binance cross-sectional study](docs/cross-section.md) ranks a historical
sample using basis, funding and momentum. The run exports weekly membership,
delisting decisions, positions, funding cash flows, and symbol attribution under
`runs/cross-section/`.

## Stress-test isolated margin

```sh
.venv/bin/vienna margin
```

The [isolated-margin study](docs/margin-stress.md) compares minute mark-price
extremes with minute closes and trade-price extremes. It exports liquidation
checks, funding cash flows, and collateral balances under `runs/margin/`.

## Check the preregistered prospective study

```sh
.venv/bin/vienna prospective status
.venv/bin/vienna prospective rehearsal
```

The [preregistered study](docs/prospective.md) fixes the January–March 2027
UTC window and two comparisons for BTC, ETH and SOL. `vienna prospective run`
opens after the window closes and the March archives are expected, no earlier
than April 5. The rehearsal uses November 2026 data and records no confirmatory
decision.

## Verify

```sh
.venv/bin/python -m unittest discover -s tests -v
```

## Credits

Vienna adapts the walk-forward evaluation and lagged ridge regression from
Saurav Singla’s Time_Series. Vienna adds the futures data loader, cost-aware
position simulation, CLI and report. The repository preserves the upstream
history and license. [Time_Series source](https://github.com/sauravsingla/Time_Series/tree/b24119bec4715c84c4328dc8ea1a73907048803e) · [MIT license](LICENSE)
