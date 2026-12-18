"""Uplift modelling for a retention campaign with a randomised control group.

Outcome convention: ``stay = 1 - churn``. A positive uplift means the call
made the customer more likely to stay.
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import StratifiedKFold

SEED = 42


def _lgbm(seed):
    return LGBMClassifier(
        n_estimators=300, learning_rate=0.03, num_leaves=15,
        min_child_samples=50, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.5, reg_lambda=5.0, random_state=seed, verbose=-1,
    )


def cross_fit_scores(X, stay, t, n_splits=5, seed=SEED):
    """Out-of-fold scores for four targeting rules.

    * ``risk``: churn probability from a model trained on everyone
      (the usual way retention lists are built).
    * ``t_learner``: P(stay | treated) - P(stay | control), two models.
    * ``s_learner``: one model with the treatment flag as an input.
    * ``class_transform``: Jaskowski and Jaroszewicz (2012) transformed label
      z = 1 when (treated and stays) or (control and churns), weighted
      for the unequal group sizes; uplift = 2 P(z = 1) - 1.
    """
    stay, t = np.asarray(stay), np.asarray(t)
    strata = stay * 2 + t
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    out = {k: np.zeros(len(t)) for k in ["risk", "t_learner", "s_learner", "class_transform"]}
    p_t = t.mean()
    for tr, va in skf.split(X, strata):
        Xtr, Xva = X.iloc[tr], X.iloc[va]
        ytr, ttr = stay[tr], t[tr]

        m = _lgbm(seed).fit(Xtr, 1 - ytr)
        out["risk"][va] = m.predict_proba(Xva)[:, 1]

        mt = _lgbm(seed).fit(Xtr[ttr == 1], ytr[ttr == 1])
        mc = _lgbm(seed).fit(Xtr[ttr == 0], ytr[ttr == 0])
        out["t_learner"][va] = mt.predict_proba(Xva)[:, 1] - mc.predict_proba(Xva)[:, 1]

        ms = _lgbm(seed).fit(Xtr.assign(treat=ttr), ytr)
        p1 = ms.predict_proba(Xva.assign(treat=1))[:, 1]
        p0 = ms.predict_proba(Xva.assign(treat=0))[:, 1]
        out["s_learner"][va] = p1 - p0

        z = ((ttr == 1) & (ytr == 1)) | ((ttr == 0) & (ytr == 0))
        w = np.where(ttr == 1, 0.5 / p_t, 0.5 / (1 - p_t))
        mz = _lgbm(seed).fit(Xtr, z.astype(int), sample_weight=w)
        out["class_transform"][va] = 2 * mz.predict_proba(Xva)[:, 1] - 1
    return pd.DataFrame(out, index=X.index)


def uplift_curve(stay, t, score, grid=None):
    """Incremental customers kept when the top share by ``score`` is called.

    For each share q, the uplift inside the targeted group is estimated as
    stay rate (treated) minus stay rate (control) and multiplied by the
    number of targeted customers.
    """
    stay, t, score = map(np.asarray, (stay, t, score))
    order = np.argsort(-score)
    s, tt = stay[order], t[order]
    n = len(s)
    grid = np.linspace(0.05, 1.0, 20) if grid is None else grid
    rows = []
    for q in grid:
        k = max(int(round(q * n)), 1)
        st, tg = s[:k], tt[:k]
        if tg.sum() == 0 or (1 - tg).sum() == 0:
            rows.append((q, np.nan, np.nan))
            continue
        u = st[tg == 1].mean() - st[tg == 0].mean()
        rows.append((q, u, u * k))
    return pd.DataFrame(rows, columns=["share", "uplift", "incremental_kept"])


def qini_auc(stay, t, score, grid=None):
    """Area between the incremental-kept curve and the random line,
    normalised by the number of customers (higher is better)."""
    grid = np.linspace(0.01, 1.0, 100) if grid is None else grid
    c = uplift_curve(stay, t, score, grid).fillna(0)
    total = c["incremental_kept"].iloc[-1]
    random_line = total * c["share"]
    return float(np.trapezoid(c["incremental_kept"] - random_line, c["share"]) / len(stay))


def decile_table(stay, t, score, n_bins=10):
    df = pd.DataFrame({"stay": stay, "t": t, "score": score})
    df["bin"] = pd.qcut(df["score"].rank(method="first", ascending=False), n_bins, labels=False) + 1
    g = df.groupby("bin")
    res = pd.DataFrame({
        "customers": g.size(),
        "churn_treated": 1 - g.apply(lambda d: d.loc[d.t == 1, "stay"].mean()),
        "churn_control": 1 - g.apply(lambda d: d.loc[d.t == 0, "stay"].mean()),
    })
    res["observed_uplift"] = res["churn_control"] - res["churn_treated"]
    return res
