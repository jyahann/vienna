# Vienna

Vienna is a Python research project for hourly perpetual futures. The first
experiment asks whether a ridge model trained on past candle returns improves
the next-hour forecast over zero and last-hour baselines. A separate simulation
measures how the model’s signals fare after two-sided execution costs.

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

## First experiment

The default run used 8,760 BTCUSDT candles and evaluated 4,440 hours from
June 30 through December 31, 2025 (UTC). The simulation used 6 bps per side.

| Model or baseline | MAE (bps) | RMSE (bps) | Trades | Net return |
| --- | ---: | ---: | ---: | ---: |
| Ridge | 27.64 | 41.79 | 146 | −7.84% |
| Persistence | 39.87 | 58.90 | 2,859 | −96.86% |
| Zero / flat | 27.45 | 41.62 | 0 | 0.00% |
| Always long (hourly round trips) | — | — | 4,440 | −99.61% |

Zero had the lowest forecast error. Ridge’s direction accuracy was 51.67%
across all evaluated forecasts. Its maximum drawdown in the simulation was
10.95%.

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

The default run is an exploratory historical comparison. It evaluates one
market over one period with one fixed parameter set. The data and chart are
generated locally and are excluded from Git.

## Verify

```sh
.venv/bin/python -m unittest discover -s tests -v
```

Vienna adapts the walk-forward evaluation and lagged ridge regression from
[Saurav Singla’s Time_Series](https://github.com/sauravsingla/Time_Series/tree/b24119bec4715c84c4328dc8ea1a73907048803e).
The original commit history and [MIT license](LICENSE) are preserved.
