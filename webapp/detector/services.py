"""Model loading and analysis, kept apart from the views so it can be tested directly."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import joblib
from django.conf import settings

from ml.explain import explain


@lru_cache(maxsize=1)
def bundle() -> dict:
    """Load the trained pipeline + domain guard once per process."""
    return joblib.load(settings.DETECTOR_MODEL_PATH)


@lru_cache(maxsize=1)
def examples() -> list[dict]:
    return json.loads((Path(__file__).parent / "examples.json").read_text(encoding="utf-8"))


def analyze(code: str) -> dict:
    b = bundle()
    exp = explain(b["pipeline"], code, top_k=8)
    dom = b["guard"].check(code)
    return {
        "prob_ai": exp.prob_ai,
        "label": exp.label,
        "in_domain": dom.in_domain,
        "domain_similarity": dom.similarity,
        "domain_threshold": dom.threshold,
        "tokens": [
            {
                "token": t.token,
                "present": t.present,
                "contribution": t.contribution,
                "towards": "AI" if t.contribution > 0 else "Human",
            }
            for t in exp.tokens
        ],
    }


def model_info() -> dict:
    meta = bundle()["meta"]
    return {
        "trained_on": meta["trained_on"],
        "held_out_accuracy": meta["held_out_test"]["accuracy"],
        "accuracy_pct": round(meta["held_out_test"]["accuracy"] * 100, 1),
        "held_out_roc_auc": meta["held_out_test"]["roc_auc"],
        "versions": meta["versions"],
    }
