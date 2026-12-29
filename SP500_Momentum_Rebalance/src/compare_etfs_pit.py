import pandas as pd
import numpy as np
import yfinance as yf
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

ETFS = ["SPY", "RSP", "MTUM", "SPMO"]
TX_COST = 0.001
RISK_FREE_RATE = 0.03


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
    # 1. Descargar ETFs reales (desde 2015 para tener retornos desde 2016)
    print("Descargando ETFs:", ETFS)
    etf_prices = yf.download(
        ETFS,
        start="2015-01-01",
        end="2026-12-28",
        auto_adjust=True,
        progress=False,
    )["Close"]

    etf_yearly = etf_prices.resample("YE").last().pct_change().dropna()

    # 2. Cargar metadatos de 'Date added' y precios históricos
    meta = pd.read_csv(DATA_DIR / "sp500_constituents_dates.csv")
    meta["Date added"] = pd.to_datetime(meta["Date added"], errors="coerce")

    stock_prices = pd.read_csv(DATA_DIR / "sp500_prices.csv", index_col=0, parse_dates=True)
    stock_yearly = stock_prices.resample("YE").last().pct_change()
    if "SPY" in stock_yearly.columns:
        stock_yearly = stock_yearly.drop(columns=["SPY"])

    common_years = etf_yearly.index.intersection(stock_yearly.index)

    series_data = {name: {} for name in EXCLUSIONS.keys()}

    # 3. Calcular retornos filtrados por 'Date added' en 2016–2026
    for i in range(1, len(common_years)):
        prev_idx = common_years[i - 1]
        curr_idx = common_years[i]
        yr = curr_idx.year

        eligible = meta[meta["Date added"] <= prev_idx]["Symbol"].tolist()
        eligible = [t for t in eligible if t in stock_yearly.columns]

        prev_r = stock_yearly.loc[prev_idx, eligible].dropna()
        curr_r = stock_yearly.loc[curr_idx, eligible].dropna()
        common_tickers = prev_r.index.intersection(curr_r.index)

        if len(common_tickers) <= max(EXCLUSIONS.values()):
            continue

        prev_r = prev_r[common_tickers]
        curr_r = curr_r[common_tickers]

        for name, drop_n in EXCLUSIONS.items():
            worst = prev_r.nsmallest(drop_n).index
            kept = common_tickers.difference(worst)
            tx_drag = (drop_n / len(common_tickers)) * TX_COST * 2
            series_data[name][yr] = curr_r[kept].mean() - tx_drag

    # 4. Unir todo en un solo DataFrame (2016–2026)
    df = etf_yearly.loc[common_years[1:]].copy()
    df.index = df.index.year

    for name, vals in series_data.items():
        df[name] = pd.Series(vals)

    # 5. Tabla de métricas
    metrics_df = pd.DataFrame([compute_metrics(df[c], c) for c in df.columns])
    metrics_df.to_csv(OUTPUT_DIR / "summary_pit_vs_etfs.csv", index=False)

    print(f"\n=== MÉTRICAS PIT VS ETFs ({df.index.min()}–{df.index.max()}) ===")
    print(metrics_df.to_string(index=False))

    # 6. Correlación de cada ETF con tu S&P 475
    corr = df.corr()["S&P 475 (Sin 25 peores)"].drop(list(EXCLUSIONS.keys())).sort_values(ascending=False)
    print("\n=== CORRELACIÓN ANUAL CON S&P 475 (PIT) ===")
    print(corr.round(4).to_string())

    # 7. Gráfico en escala lineal con porcentajes (%)
    cum_pct = ((1 + df).cumprod() - 1) * 100
    cum_pct.loc[cum_pct.index.min() - 1] = 0.0
    cum_pct = cum_pct.sort_index()

    plt.figure(figsize=(12, 6))
    for col in cum_pct.columns:
        is_model = "Sin " in col
        lw = 2.4 if is_model else 1.8
        style = "-" if is_model else "--"
        plt.plot(
            cum_pct.index,
            cum_pct[col],
            label=col,
            linewidth=lw,
            linestyle=style,
            marker="o",
            markersize=3.5,
        )

    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    plt.title(f"Modelos PIT (Date added) vs ETFs Reales ({df.index.min()}–{df.index.max()})")
    plt.xlabel("Año")
    plt.ylabel("Retorno Acumulado (%)")
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sp_pit_vs_etfs_pct.png", dpi=150)
    plt.close()

    print("\nGráfico guardado en outputs/sp_pit_vs_etfs_pct.png")


if __name__ == "__main__":
    main()