# Historical material (original internship project)

Everything in this folder is the **unchanged original work** from the first version of DemandIQ
(`SnV19/SalesForecasting_Sneha`). It is kept for reference and for the legacy dashboard `app_legacy.py`; the new application
does **not** read any file from this folder.

| Item | What it is |
|---|---|
| `analysis.ipynb` | Original 164-cell notebook (EDA, SARIMA / Prophet / XGBoost, Isolation Forest, Z-score, KMeans, PCA) |
| `summary.pdf` | Original project summary |
| `README_original.md`, `requirements_original.txt` | Original documentation and dependency list |
| `data/` | Original raw data (`train.csv`, `vgsales.csv`) and processed CSVs used by the legacy app |
| `outputs/`, `charts/`, `models/` | Original precomputed results, 28 PNG charts and pickled models |

Run the legacy dashboard from the project root with `streamlit run app_legacy.py` (only its data paths were updated).
Note: the legacy dashboard shows precomputed Superstore results only - see `docs/methodology.md` for why the new version replaced this approach.
