# S&P 500 Annual Worst-Performer Exclusion Backtest (S&P 475 / 450 / 400)

Análisis cuantitativo en Python que evalúa una hipótesis simple de inversión: **¿qué ocurre si cada año se excluyen las peores acciones del S&P 500 del año anterior ($N = 25, 50, 100$) y se mantiene el resto del índice?**

El proyecto compara el rendimiento histórico (1997–2026) frente al S&P 500 tradicional (`SPY`), incorpora un filtro por fecha de ingreso (`Date added`) para mitigar sesgos de inclusiones futuras, y contrasta el modelo contra ETFs reales factoriales y equiponderados (`SPMO`, `MTUM`, `RSP`) en el periodo 2016–2026.

---

## Estructura del Proyecto

```text
SP500_Momentum_Rebalance/
├── data/
│   ├── sp500_prices.csv                 # Precios históricos ajustados (yfinance, 1995–2026)
│   └── sp500_constituents_dates.csv     # Metadatos y 'Date added' desde Wikipedia
├── outputs/
│   ├── summary_sp_comparison.csv        # Métricas base (1997–2026)
│   ├── summary_date_filtered.csv        # Métricas filtradas por 'Date added'
│   ├── summary_pit_vs_etfs.csv          # Comparación PIT vs ETFs (2016–2026)
│   ├── sp_comparison_pct_linear.png     # Retorno acumulado (%) - escala lineal
│   ├── sp_comparison_pct_log.png        # Retorno acumulado (%) - escala symlog
│   ├── sp_date_filtered_pct_linear.png  # Modelo filtrado por 'Date added' - lineal
│   └── sp_pit_vs_etfs_pct.png           # Comparación vs SPY, RSP, MTUM y SPMO
└── src/
    ├── download_data.py                 # Descarga de precios históricos ajustados
    ├── download_pit_data.py             # Extracción de fechas de ingreso ('Date added')
    ├── backtest.py                      # Backtest base S&P 475 / 450 / 400 vs SPY
    ├── backtest_pit.py                  # Backtest con filtro 'Date added' y costos (0.1%)
    └── compare_etfs_pit.py              # Comparación contra ETFs reales (2016–2026)
```

---

## Metodología

1. **Regla de Exclusión Anual:** Al cierre de cada año $t-1$, se identifican las $N$ acciones con peor retorno anual ($N \in \{25, 50, 100\}$) y se excluyen del portafolio para el año $t$, formando los índices simulados **S&P 475**, **S&P 450** y **S&P 400**.
2. **Costos de Transacción:** Se descuenta un costo estimado del `0.1%` (`TX_COST = 0.001`) proporcional a la fracción del portafolio que rota anualmente (compra y venta).
3. **Métricas Evaluadas:** Retorno Total (%), CAGR (%), Volatilidad Anual (%), Sharpe Ratio (tasa libre de riesgo `3%`) y Max Drawdown (%).
4. **Mitigación de Sesgos (`Date added`):** En `backtest_pit.py`, cada año solo son elegibles las empresas cuya fecha oficial de incorporación al índice cumple `Date added <= cierre de t - 1`.
5. **Comparación con Instrumentos Reales (2016–2026):** Se evalúa la correlación anual y el desempeño acumulado del modelo frente a:
   - `SPY`: S&P 500 tradicional (ponderado por capitalización de mercado).
   - `RSP`: S&P 500 equiponderado.
   - `MTUM`: iShares MSCI USA Momentum Factor ETF.
   - `SPMO`: Invesco S&P 500 Momentum ETF.

---

## Resultados

### 1. Corrida Inicial (1997–2026 — sin filtro de fecha de ingreso)

| Estrategia | Retorno Total (%) | CAGR (%) | Volatilidad (%) | Sharpe | Max Drawdown (%) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **S&P 475 (Sin 25 peores)** | 10,250.14 | 16.73 | 16.37 | 0.84 | -32.38 |
| **S&P 450 (Sin 50 peores)** | 10,274.91 | 16.73 | 16.09 | 0.85 | -32.59 |
| **S&P 400 (Sin 100 peores)** | 10,830.67 | 16.94 | 16.05 | 0.87 | -33.37 |
| **S&P 500 Normal (SPY)** | 1,572.83 | 9.85 | 17.58 | 0.39 | -37.55 |

![Comparación S&P 500 vs S&P 475/450/400](outputs/sp_comparison_pct_linear.png)

### 2. Comparación vs ETFs Reales (2016–2026)

![Modelos PIT vs ETFs Reales](outputs/sp_pit_vs_etfs_pct.png)

*(Los valores exactos de correlación y métricas se exportan en `outputs/summary_pit_vs_etfs.csv`.)*

---

## Hallazgos Principales y Limitaciones

1. **Impacto marginal de la exclusión:** Entre excluir 25, 50 o 100 acciones la diferencia de rendimiento es mínima (`16.73%`, `16.73%` y `16.94%` de CAGR respectivamente en el periodo base). El filtro elimina a los peores rezagados, pero no altera drásticamente el perfil riesgo-retorno entre los tres niveles.
2. **Limitaciones metodológicas (Transparencia):**
   - ***Survivorship Bias*:** Al utilizar datos gratuitos de `yfinance` y la lista actual de Wikipedia, no se incluyen empresas históricas que quebraron o fueron deslistadas (p. ej. Enron o Lehman Brothers). El filtro `Date added` elimina las inclusiones futuras, pero no resuelve por completo el sesgo de salidas/quiebras.
   - **Ponderación (*Equal-Weight* vs *Market-Cap*):** Los modelos simulados promedian con igual peso las acciones restantes, mientras que `SPY` pondera por capitalización de mercado.
3. **Aplicación práctica:** Replicar manualmente la exclusión anual de cientos de acciones no resulta eficiente para un inversionista individual debido a comisiones, *spreads* e impuestos por cada venta. En el periodo analizado (**2016–2026**), **`SPMO`** (*Invesco S&P 500 Momentum ETF*) superó de forma consistente tanto al modelo de exclusión como al S&P 500 tradicional (`SPY`) mediante un único instrumento pasivo y eficiente en costos.

---

## Cómo Ejecutar

```bash
# 1. Crear entorno virtual e instalar dependencias
python -m venv venv
pip install pandas numpy yfinance matplotlib lxml

# 2. Descargar precios y fechas de ingreso
python src/download_data.py
python src/download_pit_data.py

# 3. Ejecutar backtests y generar gráficos
python src/backtest.py
python src/backtest_pit.py
python src/compare_etfs_pit.py
```

---

## Tecnologías

`Python` · `pandas` · `NumPy` · `yfinance` · `Matplotlib`