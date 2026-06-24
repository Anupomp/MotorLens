"""Download the Craigslist used-cars dataset from Kaggle and place it at data/cars.csv.

Requires Kaggle credentials. Two options:

Option A (recommended) - kagglehub:
    pip install kagglehub
    python scripts/get_data.py

Option B - kaggle CLI:
    pip install kaggle
    # put kaggle.json in ~/.kaggle/ (Account > Settings > Create New Token)
    kaggle datasets download -d austinreese/craigslist-carstrucks-data -p data/ --unzip
    mv data/vehicles.csv data/cars.csv

The full file is ~1.4 GB. If you want a faster dev loop, pass --sample N to
keep a random sample of N rows.
"""
import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def main(sample: int | None):
    import kagglehub  # pip install kagglehub

    path = kagglehub.dataset_download("austinreese/craigslist-carstrucks-data")
    src = Path(path) / "vehicles.csv"
    DATA.mkdir(exist_ok=True)
    dest = DATA / "cars.csv"

    if sample:
        import pandas as pd
        df = pd.read_csv(src)
        df.sample(n=min(sample, len(df)), random_state=42).to_csv(dest, index=False)
        print(f"Wrote {sample:,}-row sample to {dest}")
    else:
        shutil.copy(src, dest)
        print(f"Copied full dataset to {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", type=int, default=None, help="keep only N random rows")
    main(ap.parse_args().sample)
