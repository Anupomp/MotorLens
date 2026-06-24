# MotorLens 🚗

Used-car price prediction and market analysis. Trains an XGBoost regression model in Python, runs exploratory analysis in R, stores listings and predictions in PostgreSQL, and serves everything through a Streamlit dashboard.

**Stack:** Python (pandas, XGBoost, scikit-learn, joblib) · R (ggplot2, dplyr) · PostgreSQL · Streamlit · Docker Compose

## Project structure

```
motorlens/
├── pipeline.py            # clean data, train + evaluate model, save artifacts
├── analysis.R             # 4 ggplot2 charts -> plots/*.png
├── app.py                 # Streamlit dashboard (Predict / Analysis / History)
├── sql/
│   ├── schema.sql         # vehicles, listings, predictions tables
│   └── queries.sql        # 3 analytical queries (CTEs + window functions)
├── scripts/
│   ├── get_data.py        # download real Kaggle dataset
│   └── make_sample_data.py# generate synthetic sample (no download needed)
├── docker-compose.yml     # app + postgres
├── Dockerfile
├── requirements.txt
└── install.R
```

## Setup

### 1. Get the data

**Option A — real Kaggle dataset** (Craigslist Cars+Trucks, ~1.4 GB):

```bash
pip install kagglehub
python scripts/get_data.py            # full dataset
python scripts/get_data.py --sample 100000   # or a 100k-row sample for faster iteration
```

This requires Kaggle credentials (kaggle.com → Settings → Create New Token, save as `~/.kaggle/kaggle.json`).

**Option B — synthetic sample** (instant, same schema):

```bash
python scripts/make_sample_data.py
```

Either way you end up with `data/cars.csv`. The pipeline automatically maps the Craigslist column names (`manufacturer` → make, `odometer` → mileage, `fuel` → fuel_type).

### 2. Train the model

```bash
pip install -r requirements.txt
python pipeline.py
```

Prints test RMSE and R², writes `data/cars_clean.csv` and `models/price_model.pkl`.

### 3. Generate the R visualizations

```bash
Rscript install.R     # one-time package install
Rscript analysis.R    # writes 4 PNGs to plots/
```

### 4. Run the app

**With Docker (app + database):**

```bash
docker compose up --build
```

Streamlit at http://localhost:8501, PostgreSQL on port 5432. The schema initializes automatically on first startup.

**Without Docker:**

```bash
docker compose up db -d      # or point DB_HOST/DB_USER/etc. at your own postgres
streamlit run app.py
```

The app degrades gracefully if PostgreSQL is down — predictions still work, they just aren't saved to history.

### 5. Analytical queries

```bash
docker compose exec db psql -U motorlens -d motorlens -f /sql/queries.sql
```

1. Brand ranking by average listing price (`RANK`, `PERCENT_RANK`)
2. Rolling 3-month average price per brand (windowed `AVG ... ROWS BETWEEN`)
3. Listing price vs predicted price, with over/under-priced verdicts (`DISTINCT ON` CTE)

## Model notes

- Cleaning drops null essentials, $0/joke prices (kept range: $1k–$150k), years outside 1990–2026, and odometer readings over 400k.
- Features: car age, raw mileage, miles per year, mileage buckets, one-hot fuel/transmission, and smoothed target encoding for make and model (fit on the training split only, to avoid leakage).
- Evaluation: 80/20 train/test split, reported as RMSE and R².
