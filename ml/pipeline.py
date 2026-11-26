"""The model: TF-IDF token features + gradient-boosted trees (XGBoost).

These are the settings of the best configuration in the original study
(notebooks/paper_experiments.ipynb): a 1,000-term TF-IDF vocabulary and an
XGBoost classifier with default hyper-parameters. Wrapping both steps in one
scikit-learn Pipeline means the vocabulary is re-fitted inside every
cross-validation fold, so no information from validation folds leaks into it.
"""

from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

SEED = 42


def build_pipeline(max_features: int = 1000, seed: int = SEED, **xgb_params) -> Pipeline:
    params = {"eval_metric": "logloss", "random_state": seed, "n_jobs": -1}
    params.update(xgb_params)
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(max_features=max_features)),
            ("clf", XGBClassifier(**params)),
        ]
    )
