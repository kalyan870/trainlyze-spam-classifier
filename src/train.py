"""Train and save a duplicate-aware TF-IDF + Logistic Regression classifier."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold, cross_validate
from sklearn.pipeline import Pipeline

from .preprocessing import clean_message, encode_labels, load_dataset

RANDOM_STATE = 42


def build_pipeline() -> Pipeline:
    """Build the assignment-required TF-IDF and Logistic Regression pipeline."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(min_df=1, stop_words="english")),
        ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
    ])


def train(data_path: str | Path | None = None,
          model_path: str | Path | None = None,
          results_dir: str | Path | None = None) -> dict:
    project = Path(__file__).resolve().parents[1]
    frame = load_dataset(data_path)
    X = frame["message"].map(clean_message)
    y = encode_labels(frame["label"])
    groups = X  # Collapse whitespace first so formatting-only variants stay together.
    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    train_idx, test_idx = next(outer.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    model = build_pipeline()
    cv_scores = cross_validate(
        model,
        X_train,
        y_train,
        groups=groups_train,
        cv=inner,
        scoring={"precision": "precision", "recall": "recall", "f1": "f1"},
        n_jobs=1,
        return_train_score=False,
    )
    model.fit(X_train, y_train)
    model_path = Path(model_path) if model_path else project / "models/spam_tfidf_logreg.joblib"
    results_dir = Path(results_dir) if results_dir else project / "results"
    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    dump(model, model_path)

    split = pd.DataFrame({"label": y_test.to_numpy(), "message": X_test.to_numpy()})
    split.to_csv(results_dir / "test_split.csv", index=False)
    overlap = set(X_train).intersection(set(X_test))
    try:
        model_reference = str(model_path.relative_to(project))
    except ValueError:
        model_reference = model_path.name
    summary = {
        "random_state": RANDOM_STATE,
        "splitter": "StratifiedGroupKFold(n_splits=5, shuffle=True)",
        "group_key": "whitespace-normalized message text",
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_label_counts": {"ham": int((y_train == 0).sum()), "spam": int((y_train == 1).sum())},
        "test_label_counts": {"ham": int((y_test == 0).sum()), "spam": int((y_test == 1).sum())},
        "unique_message_overlap": len(overlap),
        "cv_precision_mean": float(cv_scores["test_precision"].mean()),
        "cv_recall_mean": float(cv_scores["test_recall"].mean()),
        "cv_f1_mean": float(cv_scores["test_f1"].mean()),
        "model_path": model_reference,
    }
    (results_dir / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
