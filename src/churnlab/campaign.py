"""Profit of a retention campaign under a fixed contact capacity.

Assumptions follow the expected maximum profit (EMP) framework of
Verbraken, Verbeke and Baesens (2013):

* a contacted churner accepts the offer with probability ``accept``;
* an accepted offer costs ``offer_share`` of the customer's value;
* every contact costs ``contact_cost`` (same unit as the value);
* customers who would not churn may also accept, so they cost the offer.
"""
from dataclasses import dataclass

import numpy as np


@dataclass
class CampaignSettings:
    capacity: float = 0.20      # share of the base the team can contact
    accept: float = 0.30        # acceptance rate among contacted churners
    offer_share: float = 0.05   # offer cost as share of customer value
    contact_cost: float = 2.0   # cost per contact, in value units
    horizon: float = 1.0        # value years saved when a churner stays


def campaign_profit(y, value, score, s: CampaignSettings = CampaignSettings()):
    """Realised profit when the top ``capacity`` share by ``score`` is contacted.

    ``y`` is the true churn label, so the result is what the campaign would
    have earned on this set of customers.
    """
    y = np.asarray(y)
    value = np.asarray(value, dtype=float)
    n = len(y)
    k = int(round(s.capacity * n))
    pick = np.argsort(-np.asarray(score))[:k]
    vy, vv = y[pick], value[pick]
    saved = s.accept * (vy * vv * s.horizon)
    offer = s.accept * vv * s.offer_share       # paid by every accepter
    profit = saved.sum() - offer.sum() - k * s.contact_cost
    return {
        "contacted": k,
        "churners_reached": int(vy.sum()),
        "expected_saved": float(s.accept * vy.sum()),
        "value_saved": float(saved.sum()),
        "cost": float(offer.sum() + k * s.contact_cost),
        "profit": float(profit),
    }


def profit_curve(y, value, score, s: CampaignSettings, grid=None):
    grid = np.linspace(0.01, 1.0, 100) if grid is None else grid
    out = []
    for c in grid:
        s2 = CampaignSettings(**{**s.__dict__, "capacity": float(c)})
        out.append(campaign_profit(y, value, score, s2)["profit"])
    return np.asarray(grid), np.asarray(out)
