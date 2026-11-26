"""Load the HumanVsAI code dataset."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA = ROOT / "data" / "HumanVsAI_CodeDataset.csv"

LABELS = {"Human": 0, "AI": 1}
LABEL_NAMES = ["Human", "AI"]


def load_dataset(path: str | Path = DEFAULT_DATA) -> pd.DataFrame:
    """Return the dataset with a numeric ``target`` column (Human=0, AI=1).

    Columns: problem_id, Sample_Code, Generated, Language, Source, target.
    """
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    else:
        df = pd.read_csv(path)
    df = df.dropna(subset=["Sample_Code", "Generated"]).reset_index(drop=True)
    df["target"] = df["Generated"].map(LABELS).astype(int)
    return df
