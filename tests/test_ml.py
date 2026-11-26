"""Fast checks of the ML package (no full retraining)."""

import json
from pathlib import Path

import joblib
import pytest

from ml.data import load_dataset
from ml.domain import DomainGuard
from ml.explain import explain
from ml.pipeline import build_pipeline

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def bundle():
    return joblib.load(ROOT / "models" / "detector.joblib")


def test_dataset_shape_and_labels():
    df = load_dataset()
    assert len(df) == 10_000
    assert set(df["target"].unique()) == {0, 1}
    assert df["target"].mean() == pytest.approx(0.5)


def test_saved_model_reports_held_out_accuracy(bundle):
    assert bundle["meta"]["held_out_test"]["accuracy"] >= 0.98
    metrics = json.loads((ROOT / "reports" / "metrics.json").read_text())
    assert metrics["models"]["tfidf_xgboost"]["test"]["accuracy"] == bundle["meta"]["held_out_test"]["accuracy"]


def test_explanation_is_consistent(bundle):
    code = "#include <bits/stdc++.h>\nusing namespace std;\nint main(){int n;cin>>n;cout<<n*2<<endl;}"
    exp = explain(bundle["pipeline"], code)
    assert exp.label in {"AI", "Human"}
    assert 0 <= exp.prob_ai <= 1
    assert exp.tokens and all(t.contribution != 0 for t in exp.tokens)


def test_pipeline_learns_a_toy_problem():
    X = ["scanf cin input"] * 20 + ["printf enter please"] * 20
    y = [0] * 20 + [1] * 20
    model = build_pipeline(n_estimators=10).fit(X, y)
    assert list(model.predict(["scanf cin", "please enter"])) == [0, 1]


def test_domain_guard_threshold_is_calibrated():
    df = load_dataset().sample(2000, random_state=0)
    ref, cal = df["Sample_Code"].iloc[:1500], df["Sample_Code"].iloc[1500:]
    guard = DomainGuard(dims=32).fit(ref, cal)
    flagged = (guard.similarity(cal) < guard.threshold).mean()
    assert flagged == pytest.approx(0.05, abs=0.01)
