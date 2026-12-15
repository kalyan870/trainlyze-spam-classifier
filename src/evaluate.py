"""Evaluate saved model and write metrics and charts on the fixed holdout."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from joblib import load
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
                             confusion_matrix, f1_score, precision_recall_curve,
                             precision_score, recall_score)

from .preprocessing import INT_TO_LABEL


def evaluate(model_path: str | Path | None = None,
             test_path: str | Path | None = None,
             results_dir: str | Path | None = None) -> dict:
    project = Path(__file__).resolve().parents[1]
    model_file = Path(model_path) if model_path else project / "models/spam_tfidf_logreg.joblib"
    holdout_file = Path(test_path) if test_path else project / "results/test_split.csv"
    out = Path(results_dir) if results_dir else project / "results"
    model = load(model_file)
    test = pd.read_csv(holdout_file, encoding="utf-8")
    y = test["label"].astype(int)
    predicted = model.predict(test["message"].astype(str))
    scores = model.predict_proba(test["message"].astype(str))[:, 1]
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    metrics = {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision_spam": float(precision_score(y, predicted, zero_division=0)),
        "recall_spam": float(recall_score(y, predicted, zero_division=0)),
        "f1_spam": float(f1_score(y, predicted, zero_division=0)),
        "average_precision": float(average_precision_score(y, scores)),
        "confusion_matrix_labels_ham0_spam1": matrix.tolist(),
        "classification_report": classification_report(y, predicted, labels=[0, 1],
                                                       target_names=[INT_TO_LABEL[0], INT_TO_LABEL[1]],
                                                       output_dict=True, zero_division=0),
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["Predicted ham", "Predicted spam"],
                yticklabels=["Actual ham", "Actual spam"], ax=ax)
    ax.set_title("Spam Classifier — Held-out Confusion Matrix")
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Ground truth")
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    report = metrics["classification_report"]
    report_frame = pd.DataFrame({k: report[k] for k in ("ham", "spam")}).T[
        ["precision", "recall", "f1-score"]]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    sns.heatmap(report_frame, annot=True, fmt=".2f", vmin=0, vmax=1, cmap="YlGnBu",
                cbar_kws={"label": "Score"}, ax=ax)
    ax.set_title("Classification Report")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Class")
    fig.tight_layout()
    fig.savefig(out / "classification_report.png", dpi=160)
    plt.close(fig)

    precision, recall, _ = precision_recall_curve(y, scores)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, label=f"TF-IDF + Logistic Regression (AP={metrics['average_precision']:.3f})")
    ax.axhline(float(y.mean()), color="gray", linestyle="--", label="Spam prevalence")
    ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall", ylabel="Precision",
           title="Spam Precision-Recall Curve")
    ax.grid(alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out / "precision_recall_curve.png", dpi=160)
    plt.close(fig)
    return metrics


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2))
