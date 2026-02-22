
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from typing import List

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "won"

def build_preprocessor(cat_cols: List[str], num_cols: List[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
            ("num", Pipeline([("scaler", StandardScaler())]), num_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to opportunities CSV")
    ap.add_argument("--out", default="models", help="Output directory for artifacts")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.data)
    if TARGET not in df.columns:
        raise ValueError(f"Missing target column '{TARGET}' in data")

    y = df[TARGET].astype(int).values
    Xdf = df.drop(columns=[TARGET])

    cat_cols = ["industry", "region", "segment", "primary_product"]
    num_cols = [c for c in Xdf.columns if c not in cat_cols]

    pre = build_preprocessor(cat_cols, num_cols)

    # Simple, strong baseline model
    model = LogisticRegression(
        max_iter=2000,
        solver="lbfgs",
        n_jobs=None,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        Xdf, y, test_size=0.2, random_state=args.seed, stratify=y
    )

    pipeline = Pipeline([("pre", pre), ("model", model)])
    pipeline.fit(X_train, y_train)

    # Metrics
    p_test = pipeline.predict_proba(X_test)[:, 1]
    yhat = (p_test >= 0.5).astype(int)
    auc = roc_auc_score(y_test, p_test)
    acc = accuracy_score(y_test, yhat)

    # Save artifacts
    outdir = args.out
    os.makedirs(outdir, exist_ok=True)

    # split pipeline for easier explanation in app
    fitted_pre = pipeline.named_steps["pre"]
    fitted_model = pipeline.named_steps["model"]

    # Feature names for explanations
    # OneHotEncoder adds columns; we extract them:
    cat_ohe = fitted_pre.named_transformers_["cat"]
    cat_names = cat_ohe.get_feature_names_out(cat_cols).tolist()
    feature_names = cat_names + num_cols

    joblib.dump(fitted_model, f"{outdir}/model.joblib")
    joblib.dump(fitted_pre, f"{outdir}/preprocessor.joblib")
    joblib.dump(
        {"feature_names": feature_names, "class_index": 1, "auc": float(auc), "acc": float(acc)},
        f"{outdir}/meta.joblib",
    )

    print(f"Saved artifacts to: {outdir}")
    print(f"Test AUC: {auc:.3f} | Test Acc@0.5: {acc:.3f}")

if __name__ == "__main__":
    main()
