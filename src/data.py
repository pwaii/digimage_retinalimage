"""Data loading and the shared train/val/test split for APTOS 2019.

Every method in the project (SVM, ResNet-50, ResNet-50 + preprocessing, CLIP)
must be evaluated on the same split, so the split is created once with
`make_splits` and stored in `splits.csv` at the repo root.
"""
from __future__ import annotations

import os

import pandas as pd
from sklearn.model_selection import train_test_split

COMPETITION = "aptos2019-blindness-detection"
KAGGLE_INPUT_DIR = f"/kaggle/input/{COMPETITION}"
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SPLITS_PATH = os.path.join(REPO_ROOT, "splits.csv")

GRADE_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative DR"]
SEED = 42


def on_kaggle() -> bool:
    return os.path.exists("/kaggle/input")


def get_data_dir() -> str:
    """Return the folder holding train.csv and train_images/.

    On Kaggle the competition is mounted read-only under /kaggle/input
    (add it with "Add Input" first). Elsewhere it is downloaded once with
    kagglehub, which needs Kaggle credentials and the competition rules accepted.
    """
    if os.path.exists(KAGGLE_INPUT_DIR):
        return KAGGLE_INPUT_DIR
    import kagglehub

    return kagglehub.competition_download(COMPETITION)


def load_train_df(data_dir: str | None = None) -> pd.DataFrame:
    """train.csv (3,662 labelled images) with an absolute `path` column.

    The competition's test.csv has no public labels, so it is not used.
    """
    data_dir = data_dir or get_data_dir()
    df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    df["path"] = df["id_code"].map(
        lambda i: os.path.join(data_dir, "train_images", f"{i}.png")
    )
    return df


def make_splits(
    df: pd.DataFrame,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = SEED,
) -> pd.DataFrame:
    """Stratified train/val/test split. Returns id_code, diagnosis, split."""
    train_val, test = train_test_split(
        df, test_size=test_size, stratify=df["diagnosis"], random_state=seed
    )
    train, val = train_test_split(
        train_val,
        test_size=val_size / (1 - test_size),
        stratify=train_val["diagnosis"],
        random_state=seed,
    )
    split = pd.Series("train", index=df.index)
    split[val.index] = "val"
    split[test.index] = "test"
    out = df[["id_code", "diagnosis"]].copy()
    out["split"] = split
    return out


def load_splits(path: str = SPLITS_PATH, data_dir: str | None = None) -> pd.DataFrame:
    """Read splits.csv; with data_dir, also add the image `path` column."""
    splits = pd.read_csv(path)
    if data_dir is not None:
        splits["path"] = splits["id_code"].map(
            lambda i: os.path.join(data_dir, "train_images", f"{i}.png")
        )
    return splits
