import pandas as pd
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
from pathlib import Path

DATA_PATH = Path("data/sp500_prices.csv")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

DROP_N = 25
TX_COST = 0.001
ETFS = ["SPY", "RSP", "MTUM", "SPMO"]

def main():
    # 1. Descargar ETFs reales
    print("Descargando ETFs:", ETFS)
    etf_prices = yf.download(
        ETFS,
        start="2015-01-01",
        end="2026-12-28",
        auto_adjust=True,
        progress=False
    )["Close"]

    etf_yearly = etf_prices.resample("YE").last().pct_change().dropna()

    # 2. Cargar tus acciones y calcular S&P 475 en el mismo periodo (2016–2026)
    stock_prices = pd.read_csv(DATA_PATH, index_col=0, parse_dates=True)
    stock_yearly = stock_prices.resample("YE").last().pct_change()
    if "SPY" in stock_yearly.columns:
        stock_yearly = stock_yearly.drop(columns=["SPY"])

    common_years = etf_yearly.index.intersection(stock_yearly.index)
    sp475 = {}

    for i in range(1, len(common_years)):
        prev_idx = common_years[i - 1]
        curr_idx = common_years[i]
        yr = curr_idx.year

        prev_r = stock_yearly.loc[prev_idx].dropna()
        curr_r = stock_yearly.loc[curr_idx].dropna()
        common_tickers = prev_r.index.intersection(curr_r.index)

        worst = prev_r[common_tickers].nsmallest(DROP_N).index
        kept = common_tickers.difference(worst)

        tx_drag = (DROP_N / len(common_tickers)) * TX_COST * 2
        sp475[yr] = curr_r[kept].mean() - tx_drag

    # 3. Unir todo en un solo DataFrame (2016–2026)
    df = etf_yearly.loc[common_years[1:]].copy()
    df.index = df.index.year
    df["S&P 475 (Tu modelo)"] = pd.Series(sp475)

    # 4. Mostrar correlación y error medio contra tu modelo
    corr = df.corr()["S&P 475 (Tu modelo)"].drop("S&P 475 (Tu modelo)").sort_values(ascending=False)
    print("\n=== CORRELACIÓN ANUAL CON TU MODELO S&P 475 (2016–2026) ===")
    print(corr.round(4).to_string())

    # 5. Retorno acumulado (%)
    cum_pct = ((1 + df).cumprod() - 1) * 100
    cum_pct.loc[cum_pct.index.min() - 1] = 0.0
    cum_pct = cum_pct.sort_index()

    print("\n=== RETORNO ACUMULADO FINAL (%) ===")
    print(cum_pct.iloc[-1].round(2).sort_values(ascending=False).to_string())

    # 6. Gráfico
    plt.figure(figsize=(12, 6))
    for col in cum_pct.columns:
        lw = 2.8 if "Tu modelo" in col else 2.0
        style = "-" if "Tu modelo" in col else "--"
        plt.plot(cum_pct.index, cum_pct[col], label=col, linewidth=lw, linestyle=style, marker="o", markersize=4)

    plt.gca().yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    plt.title("Tu Modelo S&P 475 vs ETFs Reales (2016–2026)")
    plt.xlabel("Año")
    plt.ylabel("Retorno Acumulado (%)")
    plt.axhline(0, color="gray", linewidth=0.8)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "sp475_vs_etfs.png", dpi=150)
    plt.close()

    print("\nGráfico guardado en outputs/sp475_vs_etfs.png")

if __name__ == "__main__":
    main()