import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
import yfinance as yf
from scipy.optimize import minimize
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# ==========================================
# 1. Configuration (Single Source of Truth)
# ==========================================
start_date = "2000-01-01"
end_date = "2027-01-01"
risk_free_rate = 0.04       # 4% annual risk-free rate assumption
min_weight = 0.02           # 2% min per active sector
max_weight = 0.17           # 17% max per active sector
horizon_weeks = 13          # 1-quarter (13-week) forward forecast & holding period
min_history_weeks = 156     # Require 3 years of weekly data before including a sector (e.g., XLC)
tc_bps = 5.0                # One-way transaction cost in basis points (0.05%)
tc_rate = tc_bps / 10000.0
alphas = np.logspace(-1, 4, 20)  # Tuned strictly on training data via TimeSeriesSplit
output_path = "/Users/chaseparsons/Desktop/sector_performance.xlsx"

bounds_label = f"{min_weight*100:.0f}% Min / {max_weight*100:.0f}% Max"

sector_map = {
    "XLK": "INFORMATION TECH",
    "XLV": "HEALTH CARE",
    "XLF": "FINANCIALS",
    "XLY": "CONSUMER DISCRETIONARY",
    "XLC": "COMMUNICATION SERVICES",
    "XLI": "INDUSTRIALS",
    "XLP": "CONSUMER STAPLES",
    "XLE": "ENERGY",
    "XLU": "UTILITIES",
    "XLRE": "REAL ESTATE",
    "XLB": "MATERIALS",
}
sector_tickers = list(sector_map.keys())

# ==========================================
# 2. Download & Prepare Weekly Data
# ==========================================
print("Downloading weekly data for Sectors, SPY, ^TNX, and ^VIX...")
raw_sectors = yf.download(sector_tickers, start=start_date, end=end_date, progress=False)["Close"]
raw_sectors = raw_sectors.rename(columns=sector_map)

raw_spy = yf.download("SPY", start=start_date, end=end_date, progress=False)["Close"].squeeze()
raw_macro = yf.download(["^TNX", "^VIX"], start=start_date, end=end_date, progress=False)["Close"]

# Drop incomplete current week (prevents W-FRI from labeling Dec 28, 2026 as Jan 1, 2027)
last_daily_date = raw_spy.index.max()
wk_sector_px = raw_sectors.resample("W-FRI").last()
wk_spy_px = raw_spy.resample("W-FRI").last()
wk_macro_raw = raw_macro.resample("W-FRI").last().ffill()

if wk_spy_px.index[-1] > last_daily_date:
    cutoff = wk_spy_px.index[-2]
    print(f"Dropping incomplete week ending {wk_spy_px.index[-1].date()} (last daily data: {last_daily_date.date()}).")
    wk_sector_px = wk_sector_px.loc[:cutoff]
    wk_spy_px = wk_spy_px.loc[:cutoff]
    wk_macro_raw = wk_macro_raw.loc[:cutoff]

wk_sector_ret = wk_sector_px.pct_change(fill_method=None).dropna(how="all")
wk_spy_ret = wk_spy_px.pct_change(fill_method=None).dropna()

wk_macro = pd.DataFrame(index=wk_macro_raw.index)
wk_macro["tnx_chg_12w"] = wk_macro_raw["^TNX"].diff(12)  # ~3-month change in 10Y Treasury yield
wk_macro["vix_level"] = wk_macro_raw["^VIX"]

common_idx = wk_sector_ret.index.intersection(wk_spy_ret.index)
all_ret = wk_sector_ret.reindex(common_idx)
all_sectors = list(all_ret.columns)
spy_m = wk_spy_ret.reindex(common_idx)
macro_m = wk_macro.reindex(common_idx).ffill().fillna(0.0)

# ==========================================
# 3. Scaled 13-Week ML + Max Sharpe Optimizer
# ==========================================
def run_quarterly_ml_weights(train_r, train_mac):
    """
    1. Excludes sectors with < min_history_weeks (no pre-launch 0% fills).
    2. Predicts forward 13-week (1-quarter) return using StandardScaler + RidgeCV.
    3. Uses gap=horizon_weeks in TimeSeriesSplit to prevent overlapping target leakage.
    4. Optimizes 13-week Sharpe ratio over active sectors only.
    """
    active_sectors = [s for s in all_sectors if train_r[s].dropna().shape[0] >= min_history_weeks]
    n_act = len(active_sectors)
    feat_cols = ["ret_4w", "ret_12w", "ret_26w", "ret_52w", "tnx_chg_12w", "vix_level"]
    q_mu = {}
    chosen_alphas = {}

    for sector in active_sectors:
        s = train_r[sector].dropna()
        tm = train_mac.reindex(s.index).ffill().fillna(0.0)

        # Forward 13-week cumulative return target: r(t+1 ... t+13)
        fwd_13w = (1 + s).rolling(horizon_weeks).apply(np.prod, raw=True).shift(-horizon_weeks) - 1

        df_f = pd.DataFrame({
            "ret_4w": s.rolling(4).sum(),
            "ret_12w": s.rolling(12).sum(),
            "ret_26w": s.rolling(26).sum(),
            "ret_52w": s.rolling(52).sum(),
            "tnx_chg_12w": tm["tnx_chg_12w"],
            "vix_level": tm["vix_level"],
            "target": fwd_13w,
        }).dropna()

        pipe = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=alphas, cv=TimeSeriesSplit(n_splits=5, gap=horizon_weeks)),
        )
        pipe.fit(df_f[feat_cols], df_f["target"])
        chosen_alphas[sector] = pipe.named_steps["ridgecv"].alpha_

        latest = pd.DataFrame([{
            "ret_4w": s.iloc[-4:].sum(),
            "ret_12w": s.iloc[-12:].sum(),
            "ret_26w": s.iloc[-26:].sum(),
            "ret_52w": s.iloc[-52:].sum(),
            "tnx_chg_12w": tm["tnx_chg_12w"].iloc[-1],
            "vix_level": tm["vix_level"].iloc[-1],
        }])
        q_mu[sector] = pipe.predict(latest)[0]

    mu_q = pd.Series(q_mu).reindex(active_sectors).fillna(0.0)
    cov_q = train_r[active_sectors].cov().fillna(0.0) * horizon_weeks
    rf_q = (1 + risk_free_rate) ** (horizon_weeks / 52.0) - 1

    def neg_sharpe(w):
        port_ret = np.dot(w, mu_q)
        port_vol = np.sqrt(np.dot(w.T, np.dot(cov_q, w)))
        return -(port_ret - rf_q) / port_vol if port_vol > 0 else 0.0

    # Ensure bounds remain feasible if fewer sectors are active
    eff_min = min(min_weight, 1.0 / n_act)
    eff_max = max(max_weight, 1.0 / n_act)

    res = minimize(
        neg_sharpe,
        np.ones(n_act) / n_act,
        method="SLSQP",
        bounds=tuple((eff_min, eff_max) for _ in range(n_act)),
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )

    w_full = pd.Series(0.0, index=all_sectors)
    w_full.loc[active_sectors] = res.x

    mu_full = pd.Series(np.nan, index=all_sectors)
    mu_full.loc[active_sectors] = mu_q

    alpha_full = pd.Series(np.nan, index=all_sectors)
    alpha_full.loc[active_sectors] = pd.Series(chosen_alphas)

    return w_full, mu_full, active_sectors, alpha_full


def simulate_quarterly_hold(test_r, target_w, prev_w):
    """
    Buy-and-hold drift inside the quarter (no silent weekly rebalancing)
    with one-way transaction costs applied to both buys and sells.
    """
    turnover = np.abs(target_w - prev_w).sum()
    cost = turnover * tc_rate

    drifted_w = target_w.copy()
    port_rets = []
    for i, (_, row) in enumerate(test_r[all_sectors].fillna(0.0).iterrows()):
        gross_r = float(np.dot(drifted_w.values, row.values))
        if i == 0:
            net_r = (1.0 - cost) * (1.0 + gross_r) - 1.0
        else:
            net_r = gross_r
        port_rets.append(net_r)

        # Let weights drift naturally with realized returns
        new_vals = drifted_w.values * (1.0 + row.values)
        total_val = new_vals.sum()
        if total_val > 0:
            drifted_w = pd.Series(new_vals / total_val, index=all_sectors)

    return np.array(port_rets), drifted_w

# ==========================================
# 4. Compute Current Forward Q1 2027 Allocation
# ==========================================
w_next, mu_q_next, active_next, alphas_next = run_quarterly_ml_weights(all_ret, macro_m)

alloc_df = pd.DataFrame({
    "Sector": all_sectors,
    "Pure ML Weight (%)": np.round(w_next.values * 100, 2),
    "Core-Satellite 30% Sleeve (%)": np.round(w_next.values * 30, 2),
    "Est. 13-Wk Return (%)": np.round(mu_q_next.values * 100, 2),
    "Ridge Alpha": np.round(alphas_next.values, 2),
}).sort_values("Pure ML Weight (%)", ascending=False).reset_index(drop=True)

print(f"\n=== Forward 13-Week Allocation ({bounds_label} | Data through {all_ret.index[-1].date()}) ===")
print("Note: For Core-Satellite, pair the 30% Sleeve below with 70.00% SPY.")
print(alloc_df.to_string(index=False))

# ==========================================
# 5. Walk-Forward Backtest (2017–2026)
# ==========================================
test_dates = all_ret.loc["2017-01-01":].index
quarters = sorted(list(set(zip(test_dates.year, test_dates.quarter))))

strat_names = ["Quarterly ML + Macro", "Core-Satellite (70/30)", "Equal-Weight Sectors", "SPY"]
strat_ret = {k: [] for k in strat_names}
bt_dates = []

prev_w_ml = pd.Series(0.0, index=all_sectors)
prev_w_ew = pd.Series(0.0, index=all_sectors)
prev_cs_spy = 0.0

for (yr, q) in quarters:
    q_mask = (all_ret.index.year == yr) & (all_ret.index.quarter == q)
    if q_mask.sum() == 0:
        continue
    q_start = all_ret.index[q_mask][0]

    train_r = all_ret[all_ret.index < q_start]
    test_r = all_ret[q_mask]
    spy_q = spy_m[q_mask].fillna(0.0)
    train_mac = macro_m[macro_m.index < q_start]

    if len(train_r) < min_history_weeks:
        continue

    w_q, _, active_q, _ = run_quarterly_ml_weights(train_r, train_mac)

    # Active-only equal-weight sector benchmark
    w_ew = pd.Series(0.0, index=all_sectors)
    w_ew.loc[active_q] = 1.0 / len(active_q)

    # Quarterly buy-and-hold drift + transaction costs
    r_ml, prev_w_ml = simulate_quarterly_hold(test_r, w_q, prev_w_ml)
    r_ew, prev_w_ew = simulate_quarterly_hold(test_r, w_ew, prev_w_ew)
    r_spy = spy_q.values

    # Core-Satellite: 70% SPY / 30% ML Sleeve
    # Sleeve costs are already inside r_ml; charge rebalance cost only for 70/30 sleeve drift
    cs_cost = 2 * abs(0.70 - prev_cs_spy) * tc_rate
    val_spy = 0.70
    val_ml = 0.30
    r_cs = []
    for i in range(len(test_r)):
        total_before = val_spy + val_ml
        new_spy = val_spy * (1.0 + r_spy[i])
        new_ml = val_ml * (1.0 + r_ml[i])
        gross_cs = (new_spy + new_ml) / total_before - 1.0
        r_cs.append((1.0 - cs_cost) * (1.0 + gross_cs) - 1.0 if i == 0 else gross_cs)
        val_spy, val_ml = new_spy, new_ml
    prev_cs_spy = val_spy / (val_spy + val_ml)

    strat_ret["Quarterly ML + Macro"].extend(r_ml)
    strat_ret["Core-Satellite (70/30)"].extend(r_cs)
    strat_ret["Equal-Weight Sectors"].extend(r_ew)
    strat_ret["SPY"].extend(r_spy)
    bt_dates.extend(test_r.index)

bt_df = pd.DataFrame(strat_ret, index=pd.to_datetime(bt_dates))
annual_df = (((1 + bt_df).groupby(bt_df.index.year).prod() - 1) * 100).round(2)
annual_df.index.name = "Year"
annual_df = annual_df.reset_index()

# Performance & Risk Metrics
summary_rows = []
for col in bt_df.columns:
    r = bt_df[col]
    cum = (1 + r).cumprod()
    end_val = 10000 * cum.iloc[-1]
    total_gain = (cum.iloc[-1] - 1) * 100

    ann_ret = r.mean() * 52
    ann_vol = r.std() * np.sqrt(52)
    sharpe = (ann_ret - risk_free_rate) / ann_vol if ann_vol > 0 else 0.0

    running_max = cum.cummax()
    max_dd = ((cum / running_max) - 1).min() * 100

    summary_rows.append({
        "Strategy ($10,000 Invested)": col,
        "Ending Value": round(end_val, 2),
        "Total Gain (%)": round(total_gain, 2),
        "Sharpe Ratio": round(sharpe, 2),
        "Max Drawdown (%)": round(max_dd, 2),
    })

summary_df = pd.DataFrame(summary_rows)

print(f"\n=== Annual Returns (2017–2026 | Net of {tc_bps:.0f} bps Costs) ===")
print(annual_df.to_string(index=False))
print("\n=== Summary & Risk Metrics ===")
print(summary_df.to_string(index=False))

# ==========================================
# 6. Export Clean, Styled Excel Workbook
# ==========================================
navy_fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
alt_blue = PatternFill(start_color="EDF2F8", end_color="EDF2F8", fill_type="solid")
white_fill = PatternFill(start_color="FFFFFF", end_color="FFFFFF", fill_type="solid")
green_fill = PatternFill(start_color="E2EFDA", end_color="E2EFDA", fill_type="solid")
red_fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
gold_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
gray_fill = PatternFill(start_color="EDEDED", end_color="EDEDED", fill_type="solid")

white_bold = Font(color="FFFFFF", bold=True)
dark_bold = Font(color="1F4E78", bold=True)
center_align = Alignment(horizontal="center", vertical="center")
thin_border = Border(
    top=Side(style="thin", color="1F4E78"),
    bottom=Side(style="thin", color="1F4E78"),
    left=Side(style="thin", color="1F4E78"),
    right=Side(style="thin", color="1F4E78"),
)

with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
    # --- Tab 1: Forward Allocation ---
    alloc_df.to_excel(writer, sheet_name="2027 Allocation", index=False, startrow=1)
    ws1 = writer.sheets["2027 Allocation"]
    ws1["A1"] = f"Forward 13-Wk Sector Allocation — Scaled RidgeCV (^TNX, ^VIX) | {bounds_label} | Data thru {all_ret.index[-1].date()}"
    ws1["A1"].font = Font(color="1F4E78", bold=True, italic=True, size=11)

    for cell in ws1[2]:
        cell.fill = navy_fill
        cell.font = white_bold
        cell.alignment = center_align
        cell.border = thin_border

    for r in range(3, ws1.max_row + 1):
        row_fill = alt_blue if r % 2 == 1 else white_fill
        for c in range(1, ws1.max_column + 1):
            cell = ws1.cell(row=r, column=c)
            cell.border = thin_border
            cell.fill = row_fill
            cell.alignment = center_align if c > 1 else Alignment(horizontal="left", vertical="center")
            if c == 1:
                cell.font = dark_bold
            elif c in (2, 3, 4):
                cell.number_format = '0.00"%"'
            else:
                cell.number_format = '0.00'

    # --- Tab 2: Quarterly ML Backtest ---
    annual_df.to_excel(writer, sheet_name="Quarterly ML Backtest", index=False, startrow=1)
    ws2 = writer.sheets["Quarterly ML Backtest"]
    ws2["A1"] = f"Quarterly ML Backtest (2017–2026): 13-Wk ML (^TNX/^VIX) | {bounds_label} | {tc_bps:.0f} bps Cost"
    ws2["A1"].font = Font(color="1F4E78", bold=True, italic=True, size=11)

    for cell in ws2[2]:
        cell.fill = navy_fill
        cell.font = white_bold
        cell.alignment = center_align
        cell.border = thin_border

    for r in range(3, ws2.max_row + 1):
        row_fill = alt_blue if r % 2 == 1 else white_fill
        for c in range(1, ws2.max_column + 1):
            cell = ws2.cell(row=r, column=c)
            cell.alignment = center_align
            cell.border = thin_border
            if c == 1:
                cell.fill = row_fill
                cell.font = dark_bold
            else:
                cell.number_format = '0.00"%"'
                val = cell.value if isinstance(cell.value, (int, float)) else 0
                cell.fill = green_fill if val >= 0 else red_fill

    # Summary & Risk Table
    sr = ws2.max_row + 2
    for c_idx, col_name in enumerate(summary_df.columns, start=1):
        cell = ws2.cell(row=sr, column=c_idx, value=col_name)
        cell.fill = navy_fill
        cell.font = white_bold
        cell.alignment = center_align
        cell.border = thin_border

    fills = [green_fill, gold_fill, gray_fill, alt_blue]
    for i, row in summary_df.iterrows():
        r = sr + 1 + i
        for c_idx, col_name in enumerate(summary_df.columns, start=1):
            cell = ws2.cell(row=r, column=c_idx, value=row[col_name])
            cell.fill = fills[i % len(fills)]
            cell.border = thin_border
            cell.alignment = center_align if c_idx > 1 else Alignment(horizontal="left", vertical="center")
            if c_idx in (1, 2):
                cell.font = dark_bold
            if c_idx == 2:
                cell.number_format = '"$"#,##0'
            elif c_idx in (3, 5):
                cell.number_format = '0.00"%"'
            elif c_idx == 4:
                cell.number_format = '0.00'

    # Auto-fit column widths on both sheets
    for ws in (ws1, ws2):
        for col in ws.columns:
            max_len = 0
            col_letter = get_column_letter(col[0].column)
            for cell in col:
                if cell.coordinate == "A1":
                    continue
                if cell.value is not None:
                    max_len = max(max_len, len(str(cell.value)))
            ws.column_dimensions[col_letter].width = max_len + 5

print(f"\nSaved clean workbook to {output_path}")
