"""Train, evaluate and export the detector.

    python -m ml.train                       # uses data/HumanVsAI_CodeDataset.csv

Writes:
    reports/metrics.json      held-out test metrics, CV scores, baselines, error examples
    models/detector.joblib    final pipeline, re-fitted on all 10,000 samples
"""

from __future__ import annotations

import argparse
import json
import platform
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import sklearn
import xgboost
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from .data import DEFAULT_DATA, ROOT, load_dataset
from .domain import DomainGuard
from .pipeline import SEED, build_pipeline

# Numbers reported in the original study (notebooks/paper_experiments.ipynb), for reference.
PAPER = {"tfidf_xgboost": {"cv_accuracy": 0.9914, "test_accuracy": 0.9945},
         "tfidf_logreg": {"cv_accuracy": 0.9830, "test_accuracy": 0.9850}}


def split(df):
    """The study's split: stratified 80/20, random_state=42."""
    return train_test_split(df.index, test_size=0.20, random_state=SEED, stratify=df["target"])


def cv_scores(model, X, y) -> dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    res = cross_validate(model, X, y, cv=cv, scoring=["accuracy", "f1", "roc_auc"], n_jobs=1)
    return {m: {"mean": round(float(res[f"test_{m}"].mean()), 4), "std": round(float(res[f"test_{m}"].std()), 4)}
            for m in ["accuracy", "f1", "roc_auc"]}


def test_metrics(y, pred, proba) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": round(accuracy_score(y, pred), 4),
        "precision_ai": round(precision_score(y, pred), 4),
        "recall_ai": round(recall_score(y, pred), 4),
        "f1_ai": round(f1_score(y, pred), 4),
        "roc_auc": round(roc_auc_score(y, proba), 4),
        "false_positive_rate": round(fp / (fp + tn), 4),  # human code flagged as AI
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "n": int(len(y)),
    }


def main(data_path: Path, model_out: Path, reports_dir: Path) -> dict:
    reports_dir.mkdir(parents=True, exist_ok=True)
    model_out.parent.mkdir(parents=True, exist_ok=True)

    df = load_dataset(data_path)
    tr_idx, te_idx = split(df)
    X_tr, y_tr = df.loc[tr_idx, "Sample_Code"], df.loc[tr_idx, "target"]
    X_te, y_te = df.loc[te_idx, "Sample_Code"], df.loc[te_idx, "target"]

    out: dict = {"dataset": {"n": len(df), "n_train": len(tr_idx), "n_test": len(te_idx),
                             "by_label": df["Generated"].value_counts().to_dict(),
                             "by_source": df["Source"].value_counts().to_dict(),
                             "by_language": df["Language"].value_counts().to_dict()},
                 "paper_reference": PAPER, "models": {}}

    candidates = {
        "majority_class": DummyClassifier(strategy="most_frequent"),
        "tfidf_logreg": Pipeline([("tfidf", TfidfVectorizer(max_features=1000)),
                                  ("clf", LogisticRegression(max_iter=1000))]),
        "tfidf_xgboost": build_pipeline(),
    }
    fitted = {}
    for name, model in candidates.items():
        print(f"[{name}] 5-fold CV on the training split ...")
        cv = cv_scores(model, X_tr, y_tr) if name != "majority_class" else None
        model.fit(X_tr, y_tr)
        proba = model.predict_proba(X_te)[:, 1]
        pred = (proba >= 0.5).astype(int)
        out["models"][name] = {"cv": cv, "test": test_metrics(y_te, pred, proba)}
        fitted[name] = (model, pred, proba)
        print(f"   test accuracy = {out['models'][name]['test']['accuracy']}")

    # Breakdown and errors for the chosen model
    _, pred, proba = fitted["tfidf_xgboost"]
    test = df.loc[te_idx].assign(pred=pred, prob_ai=proba)
    out["by_language"] = {
        lang: {"accuracy": round(accuracy_score(g["target"], g["pred"]), 4), "n": len(g)}
        for lang, g in test.groupby("Language")
    }
    # For AI sources this is recall (share caught); for CodeNet it is the share correctly called human.
    out["by_source"] = {
        src: {"share_correct": round(float((g["pred"] == g["target"]).mean()), 4), "n": len(g)}
        for src, g in test.groupby("Source")
    }
    errors = test[test["pred"] != test["target"]]
    out["errors"] = [
        {"language": r.Language, "source": r.Source, "true": r.Generated, "prob_ai": round(float(r.prob_ai), 3),
         "code_head": r.Sample_Code.strip()[:240]}
        for r in errors.itertuples()
    ]

    # Domain guard: reference = training split, threshold calibrated on the held-out test split
    guard = DomainGuard().fit(X_tr, X_te)
    out["domain_guard"] = {"threshold": round(guard.threshold, 4), "percentile": guard.percentile,
                           "in_domain_flagged_out": round(float((guard.similarity(X_te) < guard.threshold).mean()), 4)}

    # Final model on all data
    final = build_pipeline().fit(df["Sample_Code"], df["target"])
    joblib.dump(
        {
            "pipeline": final,
            "guard": guard,
            "meta": {
                "trained_on": len(df),
                "trained": date.today().isoformat(),
                "held_out_test": out["models"]["tfidf_xgboost"]["test"],
                "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                             "xgboost": xgboost.__version__, "numpy": np.__version__},
            },
        },
        model_out,
        compress=3,
    )
    out["final_model"] = {"path": str(model_out.relative_to(ROOT)), "trained_on": len(df)}
    (reports_dir / "metrics.json").write_text(json.dumps(out, indent=2))
    print(f"Saved {model_out} and {reports_dir / 'metrics.json'}")
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--model-out", type=Path, default=ROOT / "models" / "detector.joblib")
    p.add_argument("--reports", type=Path, default=ROOT / "reports")
    a = p.parse_args()
    main(a.data, a.model_out, a.reports)
