import pandas as pd
import yfinance as yf
import urllib.request
from io import StringIO
from pathlib import Path

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)


def main():
    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp:
        html = resp.read().decode("utf-8")

    # Tabla 0: componentes actuales con su columna 'Date added'
    df = pd.read_html(StringIO(html))[0]
    df["Symbol"] = df["Symbol"].astype(str).str.strip().str.replace(".", "-", regex=False)
    df["Date added"] = pd.to_datetime(df["Date added"], errors="coerce")

    # Guardar tabla de fechas de ingreso
    df[["Symbol", "Security", "GICS Sector", "Date added"]].to_csv(
        DATA_DIR / "sp500_constituents_dates.csv", index=False
    )

    tickers = df["Symbol"].tolist()
    print(f"Guardado data/sp500_constituents_dates.csv con {len(tickers)} empresas.")
    print("Si ya tienes data/sp500_prices.csv (1995-2026), no necesitas re-descargar precios.")


if __name__ == "__main__":
    main()