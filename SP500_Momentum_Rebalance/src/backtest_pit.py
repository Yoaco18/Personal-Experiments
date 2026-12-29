import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from pathlib import Path

DATA_DIR = Path("data")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

EXCLUSIONS = {
    "S&P 475 (Sin 25 peores)": 25,
    "S&P 450 (Sin 50 peores)": 50,
    "S&P 400 (Sin 100 peores)": 100,
}

TX_COST = 0.001        # 0.1% costo por rotación
RISK_FREE_RATE = 0.03  # 3% anual para Sharpe Ratio


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1 + returns).cumprod()
    peak = wealth.cummax()
    return ((wealth - peak) / peak).min()


def compute_metrics(returns: pd.Series, name: str) -> dict:
    n_years = len(returns)
    total_return = (1 + returns).prod() - 1
    cagr = (1 + total_return) ** (1 / n_years) - 1
    vol = returns.std(ddof=1)
    sharpe = (cagr - RISK_FREE_RATE) / vol if vol > 0 else np.nan
    mdd = max_drawdown(returns)

    return {
        "Estrategia": name,
        "Retorno Total (%)": round(total_return * 100, 2),
        "CAGR (%)": round(cagr * 100, 2),
        "Volatilidad (%)": round(vol * 100, 2),
        "Sharpe": round(sharpe, 2),
        "Max Drawdown (%)": round(mdd * 100, 2),
    }


def main():
    meta = pd.read_csv(DATA_DIR / "sp500_constituents_dates.csv")
    meta["Date added"] = pd.to_datetime(meta["Date added"], errors="coerce")

    prices = pd.read_csv(DATA_DIR / "sp500_prices.csv", index_col=0, parse_dates=True)
    yearly_prices = prices.resample("YE").last()
    yearly_returns = yearly_prices.pct_change().dropna(how="all")

    spy_returns = yearly_returns["SPY"].dropna()
    stock_returns = yearly_returns.drop(columns=["SPY"])

    valid_years = spy_returns.index.tolist()

    series_data = {name: {} for name in EXCLUSIONS.keys()}
    series_data["S&P 500 Normal (SPY)"] = {}

    for i in range(1, len(valid_years)):
        prev_idx = valid_years[i - 1]
        curr_idx = valid_years[i]
        yr = curr_idx.year

        # Solo acciones que YA pertenecían al índice al cierre del año anterior (t-1)
        eligible = meta[meta["Date added"] <= prev_idx]["Symbol"].tolist()
        eligible = [t for t in eligible if t in stock_returns.columns]

        prev_r = stock_returns.loc[prev_idx, eligible].dropna()
        curr_r = stock_returns.loc[curr_idx, eligible].dropna()
        common = prev_r.index.intersection(curr_r.index)

        if len(common) <= max(EXCLUSIONS.values()):
            continue

        prev_r = prev_r[common]
        curr_r = curr_r[common]

        series_data["S&P 500 Normal (SPY)"][yr] = spy_returns.loc[curr_idx]

        for name, drop_n in EXCLUSIONS.items():
            worst_tickers = prev_r.nsmallest(drop_n).index
            kept_tickers = common.difference(worst_tickers)

            turnover_frac = drop_n / len(common)
            tx_drag = turnover_frac * TX_COST * 2

            series_data[name][yr] = curr_r[kept_tickers].mean() - tx_drag

    results = pd.DataFrame({k: pd.Series(v) for k, v in series_data.items()})

    metrics_df = pd.DataFrame([compute_metrics(results[c], c) for c in results.columns])
    metrics_df.to_csv(OUTPUT_DIR / "summary_date_filtered.csv", index=False)

    print(f"\n=== RESULTADOS FILTRADO POR 'DATE ADDED' ({results.index.min()} - {results.index.max()}) ===")
    print(metrics_df.to_string(index=False))

    # Gráfico en porcentaje (%)
    cum_pct = ((1 + results).cumprod() - 1) * 100
    cum_pct.loc[cum_pct.index.min() - 1] = 0.0
    cum_pct = cum_pct.sort_index()

    colors = {
        "S&P 400 (Sin 100 peores)": "#1f77b4",
        "S&P 450 (Sin 50 peores)": "#2ca02c",
        "S&P 475 (Sin 25 peores)": "#ff7f0e",
        "S&P 500 Normal (SPY)": "#111111",
    }

    plt.figure(figsize=(12, 6))
    for col in cum_pct.columns:
        lw = 2.5 if "SPY" in col else 2.0
        plt.plot(
            cum_pct.index,
            cum_pct[col],
            label=col,
            color=colors.get(col),
            linewidth=lw,
            marker="o",
            markersize=3.5,
        )

    plt.yscale("symlog", linthresh=50)
    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    plt.title("S&P 500 vs S&P 475 / 450 / 400 (Filtrado por fecha de ingreso 'Date added')")
    plt.xlabel("Año")
    plt.ylabel("Retorno Acumulado (%)")
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sp_date_filtered_pct.png", dpi=150)
    plt.close()

    print("\nGráfico guardado en outputs/sp_date_filtered_pct.png")

# Gráfico en escala LINEAL (%)
    plt.figure(figsize=(12, 6))
    for col in cum_pct.columns:
        lw = 2.5 if "SPY" in col else 2.0
        plt.plot(
            cum_pct.index,
            cum_pct[col],
            label=col,
            color=colors.get(col),
            linewidth=lw,
            marker="o",
            markersize=3.5,
        )

    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    plt.title("S&P 500 vs S&P 475 / 450 / 400 (Filtrado por 'Date added' - Escala Lineal)")
    plt.xlabel("Año")
    plt.ylabel("Retorno Acumulado (%)")
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sp_date_filtered_pct_linear.png", dpi=150)
    plt.close()

    print(" - outputs/sp_date_filtered_pct_linear.png")

if __name__ == "__main__":
    main()