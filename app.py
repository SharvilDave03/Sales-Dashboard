
from __future__ import annotations

import os
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

from src.model.predict import load_bundle, predict_proba, top_feature_contributions

st.set_page_config(page_title="AI Sales Intelligence", layout="wide")

st.title("AI Sales Intelligence Dashboard")
st.caption("Predict deal win probability from opportunity attributes. Portfolio demo using Python + scikit-learn + Streamlit.")

MODELS_DIR = "models"
SAMPLE_PATH = "data/opportunities.csv"
TARGET = "won"

@st.cache_resource
def _load_bundle():
    return load_bundle(MODELS_DIR)

def _require_artifacts():
    missing = [p for p in [f"{MODELS_DIR}/model.joblib", f"{MODELS_DIR}/preprocessor.joblib", f"{MODELS_DIR}/meta.joblib"] if not os.path.exists(p)]
    return missing

missing = _require_artifacts()
if missing:
    st.warning(
    """Model artifacts not found. Run training first:

1) python src/data/make_sample_data.py --rows 5000 --out data/opportunities.csv
2) python src/model/train.py --data data/opportunities.csv --out models
"""
)
    st.stop()

bundle = _load_bundle()

with st.sidebar:
    st.header("Data input")
    uploaded = st.file_uploader("Upload opportunities CSV", type=["csv"])
    use_sample = st.checkbox("Use sample data (if available)", value=(uploaded is None))
    threshold = st.slider("Win threshold", 0.05, 0.95, 0.50, 0.01)
    top_k = st.slider("Top factors shown per deal", 3, 10, 6, 1)

def load_data() -> pd.DataFrame:
    if uploaded is not None:
        return pd.read_csv(uploaded)
    if use_sample and os.path.exists(SAMPLE_PATH):
        return pd.read_csv(SAMPLE_PATH)
    return pd.DataFrame()

df = load_data()
if df.empty:
    st.info("Upload a CSV or generate sample data at `data/opportunities.csv`.")
    st.stop()

has_target = TARGET in df.columns
Xdf = df.drop(columns=[TARGET]) if has_target else df.copy()

# Predict
proba = predict_proba(bundle, Xdf)
out = df.copy()
out["win_proba"] = proba
out["predicted_won"] = (out["win_proba"] >= threshold).astype(int)

# Layout
colA, colB, colC = st.columns([1, 1, 1])

with colA:
    st.metric("Deals", f"{len(out):,}")
with colB:
    st.metric("Avg win probability", f"{out['win_proba'].mean():.2%}")
with colC:
    st.metric(f"Predicted wins (>= {threshold:.0%})", f"{int(out['predicted_won'].sum()):,}")

st.divider()

left, right = st.columns([1.2, 0.8])

with left:
    st.subheader("Leaderboard")
    show_cols = [c for c in ["industry", "region", "segment", "primary_product", "arr_usd", "discount_pct", "sales_cycle_days", "meetings_count", "exec_sponsor", "poc_completed", "competitor_present", "renewal"] if c in out.columns]
    table = out[show_cols + ["win_proba", "predicted_won"]].sort_values("win_proba", ascending=False)
    st.dataframe(table.head(50), use_container_width=True)

with right:
    st.subheader("Win probability distribution")
    fig = plt.figure()
    plt.hist(out["win_proba"].values, bins=20)
    plt.xlabel("Win probability")
    plt.ylabel("Count")
    st.pyplot(fig, clear_figure=True)

st.divider()

st.subheader("Explain a single deal")
idx = st.number_input("Pick a row index", min_value=0, max_value=len(out)-1, value=0, step=1)
row = Xdf.iloc[[int(idx)]]
p = float(out.iloc[int(idx)]["win_proba"])
st.write(f"**Win probability:** {p:.2%}")

contrib = top_feature_contributions(bundle, row, top_k=int(top_k))
if not contrib:
    st.info("Explanation unavailable for this model type.")
else:
    ex = pd.DataFrame(contrib, columns=["feature", "contribution(log-odds)"])
    st.dataframe(ex, use_container_width=True)
    st.caption("Note: This is a simple linear contribution approximation (coef × value), not SHAP.")
