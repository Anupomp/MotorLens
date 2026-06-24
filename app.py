"""MotorLens Streamlit dashboard.

Tabs:
  1. Predict  - input form, runs the saved XGBoost model, logs to PostgreSQL
  2. Explore  - interactive market analysis: filters + live plotly charts
  3. R Plots  - the 4 static ggplot2 visualizations
  4. History  - recent predictions from PostgreSQL

Run locally:   streamlit run app.py
Run in Docker: docker compose up --build
"""
import os
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "price_model.pkl"
CLEAN_PATH = ROOT / "data" / "cars_clean.csv"
PLOTS_DIR = ROOT / "plots"

DB_CONFIG = {
    "host": os.getenv("DB_HOST", "localhost"),
    "port": int(os.getenv("DB_PORT", "5432")),
    "dbname": os.getenv("DB_NAME", "motorlens"),
    "user": os.getenv("DB_USER", "motorlens"),
    "password": os.getenv("DB_PASSWORD", "motorlens"),
}

PLOTLY_TEMPLATE = "plotly_white"
ACCENT_SEQ = px.colors.qualitative.Bold

st.set_page_config(page_title="MotorLens", page_icon="🚗", layout="wide")


# ---------------------------------------------------------------- data access

@st.cache_resource
def load_bundle():
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_clean_data() -> pd.DataFrame | None:
    if not CLEAN_PATH.exists():
        return None
    df = pd.read_csv(CLEAN_PATH)
    if "posting_date" in df.columns:
        df["posting_date"] = pd.to_datetime(df["posting_date"], errors="coerce", utc=True)
        df["month"] = df["posting_date"].dt.tz_localize(None).dt.to_period("M").dt.to_timestamp()
    return df


def get_connection():
    import psycopg2
    return psycopg2.connect(**DB_CONFIG)


def predict_price(bundle, make, model, year, mileage, fuel_type, transmission) -> float:
    from pipeline import engineer_features, apply_encoding, build_matrix

    row = pd.DataFrame([{
        "make": make, "model": model, "year": float(year),
        "mileage": float(mileage), "price": 0.0,
        "fuel_type": fuel_type, "transmission": transmission,
    }])
    row = engineer_features(row)
    row = apply_encoding(row, bundle["encoding"])
    X, _ = build_matrix(row, bundle["feature_cols"])
    return float(bundle["model"].predict(X)[0])


def log_prediction(make, model, year, fuel_type, transmission, mileage, predicted):
    try:
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO vehicles (make, model, year, fuel_type, transmission)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (make, model, year, fuel_type, transmission)
                DO UPDATE SET make = EXCLUDED.make
                RETURNING id
                """,
                (make, model, year, fuel_type, transmission),
            )
            vehicle_id = cur.fetchone()[0]
            cur.execute(
                "INSERT INTO predictions (vehicle_id, mileage, predicted_price) VALUES (%s, %s, %s)",
                (vehicle_id, mileage, round(predicted, 2)),
            )
        return None
    except Exception as e:
        return str(e)


def fetch_history(limit=25) -> pd.DataFrame | None:
    try:
        with get_connection() as conn:
            return pd.read_sql(
                """
                SELECT p.created_at, v.make, v.model, v.year,
                       p.mileage, p.predicted_price
                FROM predictions p
                JOIN vehicles v ON v.id = p.vehicle_id
                ORDER BY p.created_at DESC
                LIMIT %(limit)s
                """,
                conn, params={"limit": limit},
            )
    except Exception:
        return None


# ---------------------------------------------------------------- UI

st.title("🚗 MotorLens")
st.caption("Used-car price prediction and market analysis")

bundle = load_bundle()
if bundle is None:
    st.error("No trained model found. Run `python pipeline.py` first.")
    st.stop()

m = bundle["metrics"]
st.sidebar.metric("Model RMSE", f"${m['rmse']:,.0f}")
st.sidebar.metric("Model R²", f"{m['r2']:.3f}")

tab_predict, tab_explore, tab_rplots, tab_history = st.tabs(
    ["Predict", "Explore", "R Plots", "History"]
)

# ---------------------------------------------------------------- Predict

with tab_predict:
    col1, col2 = st.columns(2)
    with col1:
        make = st.selectbox("Make", bundle["makes"])
        model_options = bundle["models_by_make"].get(make, [])
        model = st.selectbox("Model", model_options)
        year = st.number_input("Year", min_value=1990, max_value=bundle["current_year"], value=2020)
    with col2:
        mileage = st.number_input("Mileage", min_value=0, max_value=400_000, value=45_000, step=1_000)
        fuel_type = st.selectbox("Fuel type", ["gas", "diesel", "hybrid", "electric"])
        transmission = st.selectbox("Transmission", ["automatic", "manual", "other"])

    if st.button("Predict price", type="primary"):
        price = predict_price(bundle, make, model, year, mileage, fuel_type, transmission)
        st.success(f"Estimated price: **${price:,.0f}**")
        lo, hi = price - m["rmse"], price + m["rmse"]
        st.caption(f"Typical range given model error: ${max(lo, 0):,.0f} – ${hi:,.0f}")

        err = log_prediction(make, model, int(year), fuel_type, transmission, int(mileage), price)
        if err is None:
            st.toast("Saved to prediction history")
        else:
            st.info("Database unavailable, prediction not saved to history.")

# ---------------------------------------------------------------- Explore

with tab_explore:
    cars = load_clean_data()
    if cars is None:
        st.warning("No cleaned dataset found. Run `python pipeline.py` first.")
    else:
        # ---- filters
        with st.container(border=True):
            f1, f2, f3 = st.columns([2, 1, 1])
            with f1:
                top_makes = cars["make"].value_counts().head(15).index.tolist()
                sel_makes = st.multiselect(
                    "Brands", sorted(cars["make"].unique()),
                    default=top_makes[:6],
                    help="Defaults to the most-listed brands",
                )
            with f2:
                yr_min, yr_max = int(cars["year"].min()), int(cars["year"].max())
                sel_years = st.slider("Year range", yr_min, yr_max, (yr_min, yr_max))
            with f3:
                sel_fuel = st.multiselect(
                    "Fuel", sorted(cars["fuel_type"].unique()),
                    default=sorted(cars["fuel_type"].unique()),
                )
            p_lo, p_hi = int(cars["price"].min()), int(cars["price"].max())
            sel_price = st.slider("Price range ($)", p_lo, p_hi, (p_lo, p_hi), step=500)

        mask = (
            cars["make"].isin(sel_makes if sel_makes else cars["make"].unique())
            & cars["year"].between(*sel_years)
            & cars["fuel_type"].isin(sel_fuel if sel_fuel else cars["fuel_type"].unique())
            & cars["price"].between(*sel_price)
        )
        view = cars[mask]

        if view.empty:
            st.info("No listings match these filters.")
        else:
            # ---- headline metrics
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Listings", f"{len(view):,}")
            k2.metric("Median price", f"${view['price'].median():,.0f}")
            k3.metric("Avg mileage", f"{view['mileage'].mean():,.0f} mi")
            k4.metric("Avg age", f"{view['car_age'].mean():.1f} yrs")

            chart = st.selectbox(
                "Trend to analyze",
                [
                    "Price trend over time",
                    "Depreciation by brand",
                    "Mileage vs price",
                    "Brand comparison",
                    "Price distribution",
                ],
            )

            if chart == "Price trend over time":
                if "month" not in view.columns or view["month"].isna().all():
                    st.info("This dataset has no posting dates, so time trends aren't available.")
                else:
                    monthly = (
                        view.groupby(["month", "make"], as_index=False)["price"].median()
                    )
                    fig = px.line(
                        monthly, x="month", y="price", color="make",
                        labels={"price": "Median price ($)", "month": "", "make": "Brand"},
                        template=PLOTLY_TEMPLATE, color_discrete_sequence=ACCENT_SEQ,
                    )
                    st.plotly_chart(fig, use_container_width=True)
                    st.caption("Median listing price per month. Toggle brands by clicking the legend.")

            elif chart == "Depreciation by brand":
                dep = (
                    view[view["car_age"] <= 20]
                    .groupby(["car_age", "make"], as_index=False)["price"].median()
                )
                fig = px.line(
                    dep, x="car_age", y="price", color="make", markers=True,
                    labels={"car_age": "Car age (years)", "price": "Median price ($)", "make": "Brand"},
                    template=PLOTLY_TEMPLATE, color_discrete_sequence=ACCENT_SEQ,
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption("How each brand holds value as vehicles age.")

            elif chart == "Mileage vs price":
                sample = view.sample(n=min(4000, len(view)), random_state=1)
                fig = px.scatter(
                    sample, x="mileage", y="price", color="make",
                    opacity=0.45, trendline="ols", trendline_scope="overall",
                    labels={"mileage": "Mileage", "price": "Price ($)", "make": "Brand"},
                    template=PLOTLY_TEMPLATE, color_discrete_sequence=ACCENT_SEQ,
                    hover_data=["model", "year"],
                )
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Each point is a listing (sampled to 4k for speed). Black line is the overall linear fit.")

            elif chart == "Brand comparison":
                comp = (
                    view.groupby("make", as_index=False)
                    .agg(median_price=("price", "median"), listings=("price", "size"))
                    .sort_values("median_price")
                )
                fig = px.bar(
                    comp, x="median_price", y="make", orientation="h",
                    text_auto=".2s", hover_data=["listings"],
                    labels={"median_price": "Median price ($)", "make": ""},
                    template=PLOTLY_TEMPLATE, color_discrete_sequence=ACCENT_SEQ,
                )
                st.plotly_chart(fig, use_container_width=True)

            elif chart == "Price distribution":
                fig = px.box(
                    view, x="make", y="price", color="make",
                    labels={"price": "Price ($)", "make": ""},
                    template=PLOTLY_TEMPLATE, color_discrete_sequence=ACCENT_SEQ,
                )
                fig.update_layout(showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

            with st.expander("View filtered data"):
                st.dataframe(
                    view[["make", "model", "year", "mileage", "price", "fuel_type", "transmission"]]
                    .sort_values("price", ascending=False),
                    use_container_width=True, hide_index=True,
                )

# ---------------------------------------------------------------- R Plots

with tab_rplots:
    st.subheader("Static analysis (generated in R)")
    pngs = sorted(PLOTS_DIR.glob("*.png"))
    if not pngs:
        st.warning("No plots found. Run `Rscript analysis.R` to generate them.")
    else:
        cols = st.columns(2)
        for i, png in enumerate(pngs):
            cols[i % 2].image(str(png), use_container_width=True)

# ---------------------------------------------------------------- History

with tab_history:
    st.subheader("Recent predictions")
    hist = fetch_history()
    if hist is None:
        st.info("Could not connect to PostgreSQL. Start it with `docker compose up db`.")
    elif hist.empty:
        st.caption("No predictions yet. Make one in the Predict tab.")
    else:
        hist["predicted_price"] = hist["predicted_price"].astype(float)
        st.dataframe(hist, use_container_width=True, hide_index=True)
