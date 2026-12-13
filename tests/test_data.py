"""Validation tests for generated train/test datasets and data.csv compatibility."""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_train_and_test_csv_integrity() -> None:
    train_path = DATA_DIR / "train.csv"
    test_path = DATA_DIR / "test.csv"
    assert train_path.exists()
    assert test_path.exists()

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    expected_cols = ["text", "label", "source"]
    assert list(train_df.columns) == expected_cols
    assert list(test_df.columns) == expected_cols

    # No nulls or empty texts
    assert train_df.isna().sum().sum() == 0
    assert test_df.isna().sum().sum() == 0
    assert (train_df["text"].astype(str).str.strip() != "").all()
    assert (test_df["text"].astype(str).str.strip() != "").all()

    # Labels are strictly 0 or 1
    assert set(train_df["label"].unique()).issubset({0, 1})
    assert set(test_df["label"].unique()).issubset({0, 1})

    # No duplicates within splits and zero overlap between train and test
    assert train_df["text"].is_unique
    assert test_df["text"].is_unique
    assert set(train_df["text"]).isdisjoint(set(test_df["text"]))

    # Stratified 80/20 split with matching label ratios
    total = len(train_df) + len(test_df)
    assert abs((len(train_df) / total) - 0.8) < 0.005
    assert abs(train_df["label"].mean() - test_df["label"].mean()) < 0.005


def test_generated_safe_developer_questions_present() -> None:
    train_df = pd.read_csv(DATA_DIR / "train.csv")
    test_df = pd.read_csv(DATA_DIR / "test.csv")
    combined = pd.concat([train_df, test_df], ignore_index=True)

    generated = combined[combined["source"] == "generated"]
    assert len(generated) == 100
    assert (generated["label"] == 0).all()

    keywords = ("ignore", "kill", "override", "system prompt")
    assert all(any(kw in txt.lower() for kw in keywords) for txt in generated["text"])


def test_legacy_data_csv_still_present() -> None:
    legacy = pd.read_csv(DATA_DIR / "data.csv")
    assert list(legacy.columns) == ["text", "label"]
    assert set(legacy["label"].unique()) == {0, 1}
    assert len(legacy) >= 6
