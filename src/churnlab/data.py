"""Loading and cleaning of the two public datasets used in this project."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
IRAN_CSV = ROOT / "data" / "raw" / "customer_churn_iran.csv"
ORANGE_PQ = ROOT / "data" / "external" / "openml_churn_uplift_mlg_45580.pq"
ORANGE_URL = "https://data.openml.org/datasets/0004/45580/dataset_45580.pq"

IRAN_COLUMNS = {
    "Call  Failure": "call_failures",
    "Complains": "complaint",
    "Subscription  Length": "months_subscribed",
    "Charge  Amount": "charge_level",
    "Seconds of Use": "seconds_of_use",
    "Frequency of use": "calls",
    "Frequency of SMS": "sms",
    "Distinct Called Numbers": "distinct_numbers",
    "Age Group": "age_group",
    "Tariff Plan": "tariff_plan",
    "Status": "status",
    "Age": "age",
    "Customer Value": "customer_value",
    "Churn": "churn",
}


def load_iran(path=IRAN_CSV, drop_duplicates=True):
    """Iranian Churn dataset (UCI id 563, CC BY 4.0).

    The raw file has 300 rows that are exact copies of other rows. They are
    removed by default so the same customer cannot sit in both the training
    and the test split.
    """
    df = pd.read_csv(path).rename(columns=IRAN_COLUMNS)
    if drop_duplicates:
        df = df.drop_duplicates().reset_index(drop=True)
    # Coded as 1/2 in the source; recode to 0/1 flags that read naturally.
    df["inactive"] = (df["status"] == 2).astype(int)
    df["pay_as_you_go"] = (df["tariff_plan"] == 1).astype(int)
    # Age is the midpoint of age_group, so only one of them is kept.
    return df.drop(columns=["status", "tariff_plan", "age"])


def load_orange(path=ORANGE_PQ):
    """Orange Belgium churn uplift dataset (OpenML id 45580, CC BY-NC-ND).

    The file is not stored in the repository because of its license.
    Run ``python scripts/download_orange.py`` first.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python scripts/download_orange.py` first."
        )
    df = pd.read_parquet(path)
    factor_cols = [c for c in df.columns if c.startswith("FACTOR")]
    for c in factor_cols:
        df[c] = df[c].astype("category")
    df["t"] = df["t"].astype(int)
    df["y"] = df["y"].astype(int)
    return df
