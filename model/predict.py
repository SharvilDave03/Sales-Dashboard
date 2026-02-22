
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd

@dataclass
class ModelBundle:
    model: object
    preprocessor: object
    feature_names: List[str]
    class_index: int  # probability column for "won=1"

def load_bundle(models_dir: str) -> ModelBundle:
    model = joblib.load(f"{models_dir}/model.joblib")
    pre = joblib.load(f"{models_dir}/preprocessor.joblib")
    meta = joblib.load(f"{models_dir}/meta.joblib")
    return ModelBundle(
        model=model,
        preprocessor=pre,
        feature_names=meta["feature_names"],
        class_index=meta["class_index"],
    )

def predict_proba(bundle: ModelBundle, df: pd.DataFrame) -> np.ndarray:
    X = bundle.preprocessor.transform(df)
    proba = bundle.model.predict_proba(X)[:, bundle.class_index]
    return proba

def top_feature_contributions(bundle: ModelBundle, df_row: pd.DataFrame, top_k: int = 6) -> List[Tuple[str, float]]:
    """
    Lightweight explanation for linear models: contribution ~= coef * feature_value (after preprocessing).
    This is NOT SHAP; it's a simple, intuitive approximation for portfolio/demo use.
    Works when bundle.model has `coef_` (e.g., LogisticRegression).
    """
    X = bundle.preprocessor.transform(df_row)
    if not hasattr(bundle.model, "coef_"):
        return []
    coefs = bundle.model.coef_[0]
    # contribution in log-odds space
    contrib = (X.toarray()[0] if hasattr(X, "toarray") else X[0]) * coefs
    idx = np.argsort(np.abs(contrib))[::-1][:top_k]
    return [(bundle.feature_names[i], float(contrib[i])) for i in idx]
