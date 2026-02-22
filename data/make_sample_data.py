#!/usr/bin/env python3

import argparse
import numpy as np
import pandas as pd

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))

def make_data(n: int, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    industries = np.array(["Retail", "Finance", "Healthcare", "Manufacturing", "Tech", "Public Sector"])
    regions = np.array(["Midwest", "South", "Northeast", "West"])
    segments = np.array(["SMB", "Mid-Market", "Enterprise"])
    products = np.array(["Compute", "Storage", "Networking", "Security", "Data Platform"])

    df = pd.DataFrame({
        "industry": rng.choice(industries, size=n, replace=True),
        "region": rng.choice(regions, size=n, replace=True),
        "segment": rng.choice(segments, size=n, replace=True),
        "primary_product": rng.choice(products, size=n, replace=True),
        "arr_usd": np.round(rng.lognormal(mean=10.5, sigma=0.7, size=n), 2),  # skewed
        "discount_pct": np.round(rng.uniform(0, 0.35, size=n), 3),
        "sales_cycle_days": rng.integers(7, 240, size=n),
        "meetings_count": rng.integers(0, 20, size=n),
        "exec_sponsor": rng.integers(0, 2, size=n),
        "poc_completed": rng.integers(0, 2, size=n),
        "competitor_present": rng.integers(0, 2, size=n),
        "renewal": rng.integers(0, 2, size=n),
    })

    # Construct a ground-truth-ish probability for "won"
    # Intuition: higher meetings + exec sponsor + POC + renewal -> more likely won
    # Longer cycles, competitor present, huge discount -> less likely won
    # Enterprise deals are harder but higher ARR
    segment_effect = df["segment"].map({"SMB": 0.25, "Mid-Market": 0.10, "Enterprise": -0.10}).astype(float)
    industry_effect = df["industry"].map({
        "Tech": 0.10, "Finance": 0.05, "Retail": 0.00, "Healthcare": -0.02, "Manufacturing": -0.03, "Public Sector": -0.08
    }).astype(float)

    arr_scaled = (np.log(df["arr_usd"].values) - 10.5) / 1.2
    cycle_scaled = (df["sales_cycle_days"].values - 90) / 70
    meetings_scaled = (df["meetings_count"].values - 6) / 4

    z = (
        0.25
        + 0.55 * meetings_scaled
        + 0.60 * df["exec_sponsor"].values
        + 0.75 * df["poc_completed"].values
        + 0.40 * df["renewal"].values
        - 0.70 * df["competitor_present"].values
        - 0.85 * df["discount_pct"].values
        - 0.40 * cycle_scaled
        + 0.25 * arr_scaled
        + segment_effect.values
        + industry_effect.values
        + rng.normal(0, 0.35, size=n)
    )

    p = sigmoid(z)
    df["won"] = (rng.uniform(0, 1, size=n) < p).astype(int)

    return df

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=str, default="data/opportunities.csv")
    args = ap.parse_args()

    df = make_data(args.rows, seed=args.seed)
    out = args.out
    df.to_csv(out, index=False)
    print(f"Wrote {len(df):,} rows to {out}")

if __name__ == "__main__":
    main()
