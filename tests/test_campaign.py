import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from churnlab.campaign import CampaignSettings, campaign_profit  # noqa: E402
from churnlab.data import load_iran  # noqa: E402
from churnlab.features import add_features, feature_columns  # noqa: E402
from churnlab.uplift import uplift_curve  # noqa: E402


def test_profit_by_hand():
    y = np.array([1, 0, 1, 0])
    value = np.array([100.0, 50.0, 200.0, 10.0])
    score = np.array([0.9, 0.8, 0.1, 0.0])
    s = CampaignSettings(capacity=0.5, accept=0.5, offer_share=0.1, contact_cost=1.0)
    r = campaign_profit(y, value, score, s)
    # contacts customers 0 and 1: saved 0.5*100, offers 0.5*0.1*(100+50), calls 2
    assert r["contacted"] == 2
    assert np.isclose(r["profit"], 50 - 7.5 - 2)


def test_perfect_ranking_beats_reverse():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    value = rng.uniform(10, 100, 500)
    s = CampaignSettings(capacity=0.2)
    good = campaign_profit(y, value, y * value, s)["profit"]
    bad = campaign_profit(y, value, -y * value, s)["profit"]
    assert good > bad


def test_iran_cleaning():
    df = load_iran()
    assert len(df) == 2850
    assert not df.duplicated().any()
    X = add_features(df)[feature_columns()]
    assert "customer_value" not in X.columns
    assert X.notna().all().all()


def test_uplift_curve_full_target_equals_ate():
    rng = np.random.default_rng(1)
    t = rng.integers(0, 2, 2000)
    stay = rng.integers(0, 2, 2000)
    c = uplift_curve(stay, t, rng.random(2000), grid=np.array([1.0]))
    ate = stay[t == 1].mean() - stay[t == 0].mean()
    assert np.isclose(c["uplift"].iloc[0], ate)
