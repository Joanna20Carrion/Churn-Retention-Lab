"""Model training and evaluation for churn prediction."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

SEED = 42


def make_models(seed=SEED, pos_weight=1.0):
    """Four classifiers. Settings are moderate on purpose: the data set has
    about 2,850 customers, so deep trees overfit quickly."""
    return {
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000, C=1.0)
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=400, learning_rate=0.03, num_leaves=15,
            min_child_samples=20, subsample=0.8, subsample_freq=1,
            colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, verbose=-1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=400, learning_rate=0.03, max_depth=4,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            eval_metric="logloss", random_state=seed, n_jobs=2,
        ),
        "CatBoost": CatBoostClassifier(
            iterations=600, learning_rate=0.05, depth=5,
            random_seed=seed, verbose=0, thread_count=2,
        ),
    }


def cross_validate(X, y, models, n_splits=5, seed=SEED):
    """Out-of-fold probabilities for every model."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    oof = {name: np.zeros(len(y)) for name in models}
    for tr, va in skf.split(X, y):
        for name, model in models.items():
            m = _clone(model)
            m.fit(X.iloc[tr], y.iloc[tr])
            oof[name][va] = m.predict_proba(X.iloc[va])[:, 1]
    return pd.DataFrame(oof, index=X.index)


def _clone(model):
    from sklearn.base import clone
    return clone(model)


def best_weights(oof: pd.DataFrame, y, names, step=0.1):
    """Grid search of blend weights on out-of-fold predictions (ROC-AUC)."""
    best = (None, -1)
    grid = np.arange(0, 1 + 1e-9, step)
    for w1 in grid:
        for w2 in grid:
            w3 = 1 - w1 - w2
            if w3 < -1e-9:
                continue
            w = np.array([w1, w2, max(w3, 0)])
            score = roc_auc_score(y, oof[names].values @ w)
            if score > best[1] + 1e-6:
                best = (w, score)
    return dict(zip(names, best[0].round(2))), best[1]


def summarize(y, scores: dict):
    rows = []
    for name, p in scores.items():
        order = np.argsort(-p)
        top = order[: max(1, len(p) // 10)]
        rate = np.asarray(y)[top].mean()
        rows.append({
            "model": name,
            "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p),
            "top_decile_churn": rate,
            "top_decile_lift": rate / np.mean(y),
        })
    return pd.DataFrame(rows).set_index("model")
