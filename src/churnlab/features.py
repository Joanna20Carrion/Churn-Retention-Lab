"""Business features for the Iranian churn data.

All inputs are totals over the first nine months of the observation window,
so ratios describe how a customer uses the service rather than how much.
"""
import numpy as np
import pandas as pd

# Each model input is mapped to the business area a retention team can act on.
LEVERS = {
    "Network quality": ["call_failures", "failure_rate"],
    "Complaints": ["complaint"],
    "Usage and engagement": [
        "seconds_of_use", "calls", "sms", "distinct_numbers",
        "seconds_per_call", "sms_share", "calls_per_contact", "low_usage",
    ],
    "Plan and billing": ["charge_level", "pay_as_you_go"],
    "Account status": ["inactive", "months_subscribed"],
    "Customer profile": ["age_group"],
}


def _safe_div(a, b):
    return np.where(b > 0, a / np.maximum(b, 1e-9), 0.0)


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["seconds_per_call"] = _safe_div(out["seconds_of_use"], out["calls"])
    out["failure_rate"] = _safe_div(out["call_failures"], out["calls"])
    out["sms_share"] = _safe_div(out["sms"], out["sms"] + out["calls"])
    out["calls_per_contact"] = _safe_div(out["calls"], out["distinct_numbers"])
    out["low_usage"] = (out["seconds_of_use"] < out["seconds_of_use"].quantile(0.10)).astype(int)
    return out


def feature_columns():
    # customer_value is left out on purpose: it is used later to size the loss,
    # so the model estimates risk and the value enters only at targeting time.
    cols = [c for group in LEVERS.values() for c in group]
    return cols


def lever_of(feature: str) -> str:
    for lever, cols in LEVERS.items():
        if feature in cols:
            return lever
    return "Other"
