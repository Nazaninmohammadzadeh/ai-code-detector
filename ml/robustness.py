"""Stress tests: is the 99% real, and what is the model actually reading?

    python -m ml.robustness

1. Problem-grouped CV        - do solutions to the same problem leak across folds?
2. Unseen generator          - train on ChatGPT-4 code, test on ChatGPT-3.5 code (and the reverse).
3. Leave-one-language-out    - train on three languages, test on the fourth.
4. Token ablation            - delete the k most influential tokens from the vocabulary and retrain.
5. Out-of-distribution human - how often is human code from a different domain
                               (Python standard-library functions) flagged as AI?
6. Dataset artefacts         - surface patterns that differ between the two classes.

Writes reports/robustness.json and figures to reports/figures/.
"""

from __future__ import annotations

import ast
import json
import random
import sysconfig
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score

from . import plots
from .data import DEFAULT_DATA, ROOT, load_dataset
from .domain import DomainGuard
from .pipeline import SEED, build_pipeline
from .train import split

FIG = ROOT / "reports" / "figures"


def grouped_cv(df) -> dict:
    X, y, g = df["Sample_Code"], df["target"], df["problem_id"]
    plain = cross_val_score(build_pipeline(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    grouped = cross_val_score(build_pipeline(), X, y, groups=g,
                              cv=StratifiedGroupKFold(5, shuffle=True, random_state=SEED))
    both = (df.groupby("problem_id")["Generated"].nunique() > 1).sum()
    return {"stratified_kfold": round(float(plain.mean()), 4),
            "problem_grouped_kfold": round(float(grouped.mean()), 4),
            "n_problems": int(df["problem_id"].nunique()),
            "problems_with_both_labels": int(both)}


def unseen_generator(df, tr_idx, te_idx) -> dict:
    train, test = df.loc[tr_idx], df.loc[te_idx]
    human_test = test[test["target"] == 0]
    out = {}
    for seen, unseen in [("ChatGPT-4", "ChatGPT-3.5"), ("ChatGPT-3.5", "ChatGPT-4")]:
        tr = train[(train["target"] == 0) | (train["Source"] == seen)]
        m = build_pipeline().fit(tr["Sample_Code"], tr["target"])
        ai_unseen = df[df["Source"] == unseen]  # never in training
        recall = float((m.predict(ai_unseen["Sample_Code"]) == 1).mean())
        fpr = float((m.predict(human_test["Sample_Code"]) == 1).mean())
        out[f"train_{seen}_test_{unseen}"] = {"recall_on_unseen_generator": round(recall, 4),
                                              "false_positive_rate_on_human": round(fpr, 4),
                                              "n_unseen": len(ai_unseen)}
    return out


def leave_one_language_out(df) -> dict:
    out = {}
    for lang in sorted(df["Language"].unique()):
        tr, te = df[df["Language"] != lang], df[df["Language"] == lang]
        m = build_pipeline().fit(tr["Sample_Code"], tr["target"])
        out[lang] = {"accuracy": round(accuracy_score(te["target"], m.predict(te["Sample_Code"])), 4), "n": len(te)}
    return out


def token_ranking(model, X_tr) -> pd.DataFrame:
    vec, clf = model.named_steps["tfidf"], model.named_steps["clf"]
    Xm = vec.transform(X_tr)
    contribs = clf.get_booster().predict(xgb.DMatrix(Xm), pred_contribs=True)[:, :-1]
    present = (Xm > 0).toarray()
    vocab = vec.get_feature_names_out()
    mean_abs = np.abs(contribs).mean(axis=0)
    # direction: average contribution on the snippets that contain the token
    with np.errstate(invalid="ignore"):
        when_present = np.where(present.sum(0) > 0, (contribs * present).sum(0) / present.sum(0), 0.0)
    return (pd.DataFrame({"token": vocab, "mean_abs_shap": mean_abs, "shap_when_present": when_present,
                          "doc_freq": present.mean(0)})
            .sort_values("mean_abs_shap", ascending=False).reset_index(drop=True))


def token_ablation(df, tr_idx, te_idx, ranking, ks=(0, 10, 25, 50, 100, 200)) -> dict:
    X_tr, y_tr = df.loc[tr_idx, "Sample_Code"], df.loc[tr_idx, "target"]
    X_te, y_te = df.loc[te_idx, "Sample_Code"], df.loc[te_idx, "target"]
    out = {}
    for k in ks:
        m = build_pipeline()
        removed = ranking["token"].head(k).tolist()
        m.set_params(tfidf=TfidfVectorizer(max_features=1000, stop_words=removed or None))
        m.fit(X_tr, y_tr)
        out[k] = round(accuracy_score(y_te, m.predict(X_te)), 4)
        print(f"   removed top {k:>3} tokens -> test accuracy {out[k]}")
    return out


def stdlib_functions(n=300, min_lines=5, max_lines=60, seed=SEED) -> list[str]:
    """Function bodies from CPython's standard library: human-written code from another domain."""
    root = Path(sysconfig.get_paths()["stdlib"])
    return python_functions(sorted(root.glob("*.py")), n, min_lines, max_lines, seed)


def vendored_functions(n=300, min_lines=5, max_lines=60, seed=SEED) -> list[str]:
    """Functions from libraries vendored inside pip (urllib3, rich, pygments, ...): a second
    human-written source that played no part in designing the domain guard."""
    import pip

    root = Path(pip.__file__).parent / "_vendor"
    return python_functions(sorted(root.rglob("*.py")), n, min_lines, max_lines, seed)


def python_functions(files, n, min_lines, max_lines, seed) -> list[str]:
    funcs = []
    for f in files:
        try:
            src = f.read_text(encoding="utf-8")
            tree = ast.parse(src)
        except Exception:
            continue
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.col_offset == 0:
                seg = ast.get_source_segment(src, node)
                if seg and min_lines <= seg.count("\n") + 1 <= max_lines:
                    funcs.append(seg)
    random.Random(seed).shuffle(funcs)
    return funcs[:n]


def ood_human(final_model, guard) -> dict:
    out = {}
    for name, funcs in [("cpython_stdlib", stdlib_functions()), ("pip_vendored_libraries", vendored_functions())]:
        proba = final_model.predict_proba(funcs)[:, 1]
        out[name] = {"n": len(funcs),
                     "flagged_as_ai": round(float((proba >= 0.5).mean()), 4),
                     "median_prob_ai": round(float(np.median(proba)), 4),
                     "caught_by_domain_guard": round(float((guard.similarity(funcs) < guard.threshold).mean()), 4)}
    return out


ARTEFACTS = {
    "tab indentation": r"\n\t",
    "`class Main` (Java)": r"class Main\b",
    "`#include <bits/stdc++.h>`": r"bits/stdc\+\+",
    "`using namespace std`": r"using namespace std",
    "user prompt text (`Enter ...`)": r"Enter ",
    "non-ASCII characters": r"[^\x00-\x7f]",
}


def artefacts(df) -> dict:
    out = {}
    for name, pat in ARTEFACTS.items():
        hit = df["Sample_Code"].str.contains(pat, regex=True)
        out[name] = {g: round(float(hit[df["Generated"] == g].mean()), 3) for g in ["Human", "AI"]}
    return out


def plot_tokens(ranking: pd.DataFrame, top=15):
    plots.style()
    import matplotlib.pyplot as plt

    r = ranking.head(top).iloc[::-1]
    colors = [plots.AI if v > 0 else plots.HUMAN for v in r["shap_when_present"]]
    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.barh(r["token"], r["mean_abs_shap"], color=colors, height=0.6)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("mean |SHAP| (log-odds)")
    ax.set_title(f"The {top} tokens the model relies on most")
    ax.tick_params(axis="y", labelsize=11, colors=plots.TEXT)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=plots.AI, label="presence pushes towards AI"),
                       Patch(color=plots.HUMAN, label="presence pushes towards Human")],
              loc="lower right")
    fig.savefig(FIG / "top_tokens.png")
    plt.close(fig)


def plot_ablation(abl: dict):
    plots.style()
    import matplotlib.pyplot as plt

    ks, acc = list(abl.keys()), [v * 100 for v in abl.values()]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.plot(ks, acc, color=plots.HUMAN, linewidth=2, marker="o", markersize=8,
            markeredgecolor="white", markeredgewidth=2)
    for i, (k, a) in enumerate(zip(ks, acc)):
        below = i % 2 == 1  # alternate above/below so neighbouring labels never collide
        ax.annotate(f"{a:.1f}%", (k, a), textcoords="offset points", xytext=(0, -18 if below else 10),
                    ha="center", color=plots.TEXT, fontsize=10)
    ax.set_ylim(min(acc) - 4, 101)
    ax.set_xticks(ks)
    ax.set_xlabel("most influential tokens removed from the vocabulary (then retrained)")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Accuracy after removing the strongest tokens")
    fig.savefig(FIG / "token_ablation.png")
    plt.close(fig)


def main(data_path: Path = DEFAULT_DATA):
    FIG.mkdir(parents=True, exist_ok=True)
    df = load_dataset(data_path)
    tr_idx, te_idx = split(df)
    out = {}

    print("1. problem-grouped CV ...")
    out["grouped_cv"] = grouped_cv(df)
    print("2. unseen generator ...")
    out["unseen_generator"] = unseen_generator(df, tr_idx, te_idx)
    print("3. leave-one-language-out ...")
    out["leave_one_language_out"] = leave_one_language_out(df)

    print("4. token ranking + ablation ...")
    model = build_pipeline().fit(df.loc[tr_idx, "Sample_Code"], df.loc[tr_idx, "target"])
    ranking = token_ranking(model, df.loc[tr_idx, "Sample_Code"])
    out["top_tokens"] = ranking.head(20).round(4).to_dict(orient="records")
    out["token_ablation"] = token_ablation(df, tr_idx, te_idx, ranking)

    print("5. out-of-distribution human code ...")
    final = build_pipeline().fit(df["Sample_Code"], df["target"])
    guard = DomainGuard().fit(df.loc[tr_idx, "Sample_Code"], df.loc[te_idx, "Sample_Code"])
    out["ood_human"] = ood_human(final, guard)
    print("6. artefacts ...")
    out["artefacts"] = artefacts(df)

    plot_tokens(ranking)
    plot_ablation(out["token_ablation"])
    (ROOT / "reports" / "robustness.json").write_text(json.dumps(out, indent=2))
    print(json.dumps({k: v for k, v in out.items() if k != "top_tokens"}, indent=2))
    return out


if __name__ == "__main__":
    main()
