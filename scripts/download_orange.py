"""Download the Orange Belgium churn uplift dataset (OpenML 45580).

The file is licensed CC BY-NC-ND, so it is downloaded on demand instead of
being stored in the repository.
"""
from pathlib import Path

import requests

URL = "https://data.openml.org/datasets/0004/45580/dataset_45580.pq"
DEST = Path(__file__).resolve().parents[1] / "data" / "external" / "openml_churn_uplift_mlg_45580.pq"


def main():
    DEST.parent.mkdir(parents=True, exist_ok=True)
    if DEST.exists():
        print(f"already there: {DEST}")
        return
    print(f"downloading {URL}")
    r = requests.get(URL, timeout=120)
    r.raise_for_status()
    DEST.write_bytes(r.content)
    print(f"saved {DEST} ({len(r.content) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
