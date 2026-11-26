"""Per-prediction explanations.

XGBoost can split every prediction into additive per-feature contributions in
log-odds space (TreeSHAP, ``pred_contribs=True``). Each feature here is one
TF-IDF token, so the explanation reads as "these tokens pushed the score
towards AI / towards Human".
"""

from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import xgboost as xgb
from sklearn.pipeline import Pipeline


@dataclass
class TokenContribution:
    token: str
    contribution: float  # log-odds; > 0 pushes towards AI, < 0 towards Human
    present: bool  # whether the token occurs in the snippet


@dataclass
class Explanation:
    prob_ai: float
    label: str
    tokens: list[TokenContribution]

    def to_dict(self) -> dict:
        return {
            "prob_ai": self.prob_ai,
            "label": self.label,
            "tokens": [asdict(t) for t in self.tokens],
        }


def explain(pipeline: Pipeline, code: str, top_k: int = 8, threshold: float = 0.5) -> Explanation:
    vectorizer = pipeline.named_steps["tfidf"]
    model = pipeline.named_steps["clf"]
    x = vectorizer.transform([code])
    prob_ai = float(model.predict_proba(x)[0, 1])

    contribs = model.get_booster().predict(xgb.DMatrix(x), pred_contribs=True)[0][:-1]  # last = bias
    vocab = vectorizer.get_feature_names_out()
    present = set(x.indices.tolist())
    order = np.argsort(-np.abs(contribs))
    tokens = [
        TokenContribution(token=str(vocab[i]), contribution=round(float(contribs[i]), 4), present=i in present)
        for i in order[:top_k]
        if contribs[i] != 0
    ]
    label = "AI" if prob_ai >= threshold else "Human"
    return Explanation(prob_ai=round(prob_ai, 4), label=label, tokens=tokens)
