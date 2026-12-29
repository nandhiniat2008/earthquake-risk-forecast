# Global M5.5+ Earthquake Risk Forecast

An exploratory annual risk-ranking project for global earthquakes of magnitude
5.5 and above. It estimates which 2° × 2° grid cells have higher relative
historical risk; it does **not** predict the exact day or location of an
earthquake.

## What the project does

- Loads and deduplicates earthquake records from two CSV files.
- Divides the globe into 16,200 cells and counts events in each cell by year.
- Builds features using only data from years before the year being scored:
  historical average, previous-year count, and previous-five-year count,
  including neighbor-smoothed versions at 250 km and 700 km.
- Trains a `HistGradientBoostingClassifier` on 2000–2014.
- Evaluates on 2018–2025. The 2015–2017 period is left out of training and
  evaluation.
- Exports metrics and visualization data for a Globe.gl page.

## Results

The checked-in metrics snapshot reports these pooled 2018–2025 results:

| Metric | Model | Past-average baseline |
|---|---:|---:|
| ROC AUC | 0.9710 | 0.9461 |
| Top-5% capture | 78.62% | 79.80% |

The model has higher ROC AUC, but the past-average baseline captures a slightly
larger share of positive cell-years in the pooled top-5% metric. The top-5%
values are computed over all test cell-years concatenated together; they are
not the result of selecting the top 5% of the map independently for each year.
Per-year values and other metrics are in [`outputs/metrics.json`](outputs/metrics.json).

These are retrospective metrics on the supplied catalog snapshot, not a
guarantee of future performance. The 2026 results are marked partial in the
metrics and are excluded from the 2018–2025 test metrics.

## Data

The training script expects these USGS catalog CSV files:

- `data/eq_1990_2008.csv`
- `data/eq_2009_2026.csv`

The catalog must cover the whole world, use a minimum magnitude of 5.5, and
include the fields `id`, `time`, `latitude`, `longitude`, `mag`, and `place`.
The script does not download the data automatically. Obtain the catalog from
the [USGS Earthquake Catalog](https://earthquake.usgs.gov/earthquakes/search/),
using UTC date ranges that do not overlap, and retain the original CSVs for
reproducibility. The script deduplicates records by event ID and writes a
normalized combined catalog to `data/earthquakes_m55_1990_2026.csv`.

## Requirements and setup

Python 3. Install the pinned dependencies in a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run the pipeline

From the project directory, with both input CSVs in `data/`:

```powershell
python train_forecast.py
```

The pipeline writes:

- `outputs/metrics.json` — evaluation metrics and per-year results.
- `outputs/globe_data.json` — metrics, forecast risk scores, and event
  locations consumed by the visualization.

## View the globe

After running the pipeline, start a static web server in the project directory:

```powershell
python -m http.server 8000
```

Open <http://localhost:8000>. The page loads Globe.gl and map imagery from
external CDNs, so viewing it requires an internet connection.

## Method and limitations

The target for each cell-year is whether that cell had at least one M5.5+
earthquake during the year. Features are restricted to earlier years to avoid
using that year's events as predictors. The baseline ranks cells by their
average annual event count so far. The reported top-5% capture is a ranking
metric, not a probability calibration measure.

Earthquake catalogs may be revised, the data snapshot can affect results, and
this statistical model is not a substitute for official seismic hazard
assessments or emergency guidance.

## Data and asset attribution

Earthquake catalog data: [USGS Earthquake Catalog](https://earthquake.usgs.gov/earthquakes/search/).
The visualization also loads Globe.gl and imagery from external CDNs; consult
their respective terms and licenses before redistributing those assets.
