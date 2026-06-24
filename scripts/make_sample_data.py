"""Generate a realistic synthetic sample at data/cars.csv that mimics the
Craigslist used-cars dataset schema (austinreese/craigslist-carstrucks-data).

Lets you run the full pipeline + app without downloading the 1.4 GB original.
Column names match the real file so pipeline.py works identically on both.
"""
import numpy as np
import pandas as pd
from pathlib import Path

rng = np.random.default_rng(42)
N = 8000

BRANDS = {
    "toyota":   (1.00, ["camry", "corolla", "rav4", "tacoma", "highlander"]),
    "honda":    (0.98, ["civic", "accord", "cr-v", "pilot", "odyssey"]),
    "ford":     (0.90, ["f-150", "escape", "explorer", "fusion", "mustang"]),
    "chevrolet":(0.88, ["silverado", "equinox", "malibu", "tahoe", "cruze"]),
    "bmw":      (1.45, ["3 series", "5 series", "x3", "x5"]),
    "mercedes-benz": (1.50, ["c-class", "e-class", "glc", "gle"]),
    "nissan":   (0.85, ["altima", "rogue", "sentra", "frontier"]),
    "hyundai":  (0.82, ["elantra", "sonata", "tucson", "santa fe"]),
    "jeep":     (0.95, ["wrangler", "grand cherokee", "cherokee"]),
    "subaru":   (0.97, ["outback", "forester", "impreza", "crosstrek"]),
}

brand_names = list(BRANDS)
brand_p = np.array([0.14, 0.12, 0.13, 0.12, 0.07, 0.06, 0.10, 0.09, 0.08, 0.09])
brand_p = brand_p / brand_p.sum()

make = rng.choice(brand_names, N, p=brand_p)
model = np.array([rng.choice(BRANDS[m][1]) for m in make])
mult = np.array([BRANDS[m][0] for m in make])

year = rng.integers(2002, 2026, N)
age = 2026 - year
odometer = np.clip(rng.normal(12000, 4000, N) * age + rng.normal(0, 8000, N), 500, 350000)

fuel = rng.choice(["gas", "diesel", "hybrid", "electric"], N, p=[0.82, 0.08, 0.07, 0.03])
transmission = rng.choice(["automatic", "manual", "other"], N, p=[0.85, 0.12, 0.03])
condition = rng.choice(["excellent", "good", "fair", "like new", np.nan], N, p=[0.3, 0.35, 0.1, 0.1, 0.15])

base = 42000 * mult
price = base * np.exp(-0.12 * age) * (1 - 0.35 * odometer / 350000)
price *= np.where(fuel == "electric", 1.25, np.where(fuel == "hybrid", 1.1, np.where(fuel == "diesel", 1.08, 1.0)))
price *= rng.lognormal(0, 0.18, N)
price = np.round(np.clip(price, 800, None), -2)

start = pd.Timestamp("2024-06-01")
posting_date = start + pd.to_timedelta(rng.integers(0, 540, N), unit="D")

df = pd.DataFrame({
    "id": np.arange(7_000_000_000, 7_000_000_000 + N),
    "region": rng.choice(["new york", "north jersey", "philadelphia", "central NJ", "boston"], N),
    "price": price.astype(int),
    "year": year.astype(float),
    "manufacturer": make,
    "model": model,
    "condition": condition,
    "cylinders": rng.choice(["4 cylinders", "6 cylinders", "8 cylinders", np.nan], N, p=[0.5, 0.3, 0.1, 0.1]),
    "fuel": fuel,
    "odometer": odometer.round().astype(float),
    "title_status": rng.choice(["clean", "salvage", "rebuilt"], N, p=[0.93, 0.04, 0.03]),
    "transmission": transmission,
    "drive": rng.choice(["fwd", "rwd", "4wd", np.nan], N, p=[0.45, 0.2, 0.25, 0.1]),
    "type": rng.choice(["sedan", "SUV", "pickup", "coupe", "hatchback"], N),
    "paint_color": rng.choice(["white", "black", "silver", "blue", "red", np.nan], N, p=[0.25, 0.25, 0.2, 0.1, 0.1, 0.1]),
    "state": rng.choice(["nj", "ny", "pa", "ma"], N),
    "posting_date": posting_date.strftime("%Y-%m-%dT%H:%M:%S-0400"),
})

# inject realistic dirt: nulls, $0 prices, absurd outliers
dirty = rng.choice(N, 300, replace=False)
df.loc[dirty[:100], "price"] = 0
df.loc[dirty[100:140], "price"] = rng.integers(1_000_000, 100_000_000, 40)
df.loc[dirty[140:220], "odometer"] = np.nan
df.loc[dirty[220:], "year"] = np.nan

out = Path(__file__).resolve().parents[1] / "data" / "cars.csv"
out.parent.mkdir(exist_ok=True)
df.to_csv(out, index=False)
print(f"Wrote {len(df):,} rows -> {out}")
