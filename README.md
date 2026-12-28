# Sector ETF Allocation: Walk-Forward ML Backtest

Can momentum and macro signals improve on simply holding every US sector equally? This project forecasts 13-week returns for 11 sector ETFs with Ridge regression, builds a constrained maximum-Sharpe portfolio each quarter, and tests it out of sample from 2017 to 2026.

> **Finding:** The ML signals added little or no value over equal weighting, and neither approach beat `SPY`.

---

## Results (2017–2026)

| Strategy ($10,000 invested) | Ending Value | Approx. Annual Return | Sharpe | Max Drawdown |
| :--- | :---: | :---: | :---: | :---: |
| **Quarterly ML + Macro** | $32,183 | 12.4% | 0.55 | -30.80% |
| **Equal-Weight Sectors** | $32,371 | 12.5% | 0.55 | -33.83% |
| **Core-Satellite (70% SPY / 30% ML)** | $36,723 | 13.9% | 0.62 | -31.52% |
| **SPY** | $38,676 | 14.5% | 0.63 | -31.83% |

### Key Takeaways
* The ML portfolio matched equal weighting on Sharpe (**0.55**) and beat it in **5 of 10** calendar years.
* Its maximum drawdown was about **3 percentage points smaller** than equal weighting's (**-30.80%** vs. **-33.83%**).
* In the latest fit, cross-validation chose the strongest available regularization for **7 of 11** sectors. The model leaned mostly on each sector's historical average return rather than the signals.

---

## Methodology

* **Data:** Weekly returns from Yahoo Finance, starting in 2000 or at each ETF's launch.
* **Features:** Trailing 4-, 12-, 26-, and 52-week returns; the 12-week change in the 10-year Treasury yield (`^TNX`); and the VIX level (`^VIX`).
* **Forecast:** One standardized Ridge regression model per sector, predicting the next 13 weeks' return.
* **Tuning:** Time-series cross-validation on training data only, with a **13-week gap** so overlapping targets do not leak between folds.
* **Portfolio:** Maximum Sharpe ratio optimization (`SLSQP`), with each eligible sector constrained between **2% and 17%**.
* **Backtest:** Retrained each quarter using only prior data. Weights drift naturally between rebalances.
* **Costs:** **5 basis points** on every buy and sell. `SPY` is shown without transaction costs.
* **Eligibility:** Sectors require **3 years of history** before entering the universe, which delays Real Estate (`XLRE`) and Communication Services (`XLC`).

---

## Limitations

* Ten years is a short test covering only a few market regimes.
* The Sharpe ratio assumes a constant **4% risk-free rate**, although actual rates varied widely over 2017–2026.
* Drawdowns are calculated using weekly closes, so they miss larger intra-week moves.
* Weight limits and features were chosen by hand and could influence the results.
* Taxes and market impact are not modeled.

---


## How to Run

```bash
pip install -r requirements.txt
python sector-etf-ml-backtest.py
```

The script prints the results and saves a formatted Excel workbook. Results may shift slightly as Yahoo Finance revises its data.

*For research and education only. Not investment advice.*
