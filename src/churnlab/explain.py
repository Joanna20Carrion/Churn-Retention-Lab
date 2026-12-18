"""SHAP values grouped into business levers and turned into reason codes."""
import numpy as np
import pandas as pd
import shap

from .features import lever_of


def shap_frame(model, X):
    explainer = shap.TreeExplainer(model)
    values = explainer.shap_values(X)
    if isinstance(values, list):       # older shap returns one array per class
        values = values[1]
    return pd.DataFrame(values, columns=X.columns, index=X.index)


def lever_shap(shap_df: pd.DataFrame) -> pd.DataFrame:
    groups = {c: lever_of(c) for c in shap_df.columns}
    return shap_df.T.groupby(groups).sum().T


def lever_importance(lever_df: pd.DataFrame) -> pd.Series:
    imp = lever_df.abs().mean()
    return (imp / imp.sum()).sort_values(ascending=False)


def reason_codes(lever_df: pd.DataFrame, top=2) -> pd.Series:
    """For each customer, the levers that push churn risk up the most."""
    def pick(row):
        pos = row[row > 0].sort_values(ascending=False)
        return " + ".join(pos.index[:top]) if len(pos) else "No clear driver"
    return lever_df.apply(pick, axis=1)


def main_reason(lever_df: pd.DataFrame) -> pd.Series:
    return lever_df.idxmax(axis=1).where(lever_df.max(axis=1) > 0, "No clear driver")
