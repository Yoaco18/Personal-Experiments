import pandas as pd
import yfinance as yf
import urllib.request
from io import StringIO
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)

def get_sp500_tickers():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        html = resp.read().decode("utf-8")
    table = pd.read_html(StringIO(html))[0]
    # Yahoo Finance usa '-' en lugar de '.' (ej: BRK-B)
    return table["Symbol"].str.replace(".", "-", regex=False).tolist()

def main():
    tickers = get_sp500_tickers()
    print(f"Descargando {len(tickers)} tickers + SPY...")

    raw = yf.download(
        tickers + ["SPY"],
        start="1995-12-01",
        end="2026-12-28",
        auto_adjust=True,
        progress=True
    )["Close"]

    # Guardar en CSV
    raw.to_csv(DATA_DIR / "sp500_prices.csv")
    print("Listo. Guardado en data/sp500_prices.csv")

if __name__ == "__main__":
    main()