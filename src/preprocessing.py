"""Dataset loading, validation, and label encoding for SMS spam messages."""

from __future__ import annotations

import csv
import io
import re
import zipfile
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
LABEL_TO_INT = {"ham": 0, "spam": 1}
INT_TO_LABEL = {value: key for key, value in LABEL_TO_INT.items()}
REQUIRED_COLUMNS = ("label", "message")


def load_dataset(path: str | Path | None = None, download: bool = True) -> pd.DataFrame:
    """Load the project's labeled CSV, downloading and converting UCI data if needed."""
    dataset_path = Path(path) if path is not None else Path(__file__).resolve().parents[1] / "data/spam.csv"
    if dataset_path.exists():
        frame = pd.read_csv(dataset_path, encoding="utf-8")
    elif download:
        dataset_path.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(DATA_URL, timeout=60) as response:
            archive_bytes = response.read()
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            content = archive.read("SMSSpamCollection").decode("utf-8")
        rows = []
        for line_no, line in enumerate(content.splitlines(), 1):
            label, separator, message = line.partition("\t")
            if not separator:
                raise ValueError(f"Malformed UCI dataset row {line_no}")
            rows.append((label, message))
        with dataset_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(REQUIRED_COLUMNS)
            writer.writerows(rows)
        frame = pd.DataFrame(rows, columns=REQUIRED_COLUMNS)
    else:
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    return validate_dataset(frame)


def validate_dataset(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate schema and labels; preserve original message text and duplicate rows."""
    if not set(REQUIRED_COLUMNS).issubset(frame.columns):
        raise ValueError(f"Dataset must include columns {REQUIRED_COLUMNS}")
    result = frame.loc[:, REQUIRED_COLUMNS].copy()
    result["label"] = result["label"].astype("string").str.strip().str.lower()
    invalid = sorted(set(result["label"].dropna().unique()) - set(LABEL_TO_INT))
    if invalid:
        raise ValueError(f"Unknown labels: {invalid}; expected ham or spam")
    if result["label"].isna().any() or result["message"].isna().any():
        raise ValueError("Labels and messages cannot be missing")
    result["message"] = result["message"].astype(str)
    if result["message"].str.strip().eq("").any():
        raise ValueError("Messages cannot be empty")
    conflicts = result.groupby("message", dropna=False)["label"].nunique()
    if (conflicts > 1).any():
        raise ValueError("Identical message text has conflicting labels; review before grouped evaluation")
    return result.reset_index(drop=True)


def encode_labels(labels: pd.Series) -> pd.Series:
    """Map ham to 0 and spam to 1, matching the assignment's required encoding."""
    unknown = sorted(set(labels.dropna().astype(str)) - set(LABEL_TO_INT))
    if unknown:
        raise ValueError(f"Unknown labels: {unknown}")
    return labels.astype(str).map(LABEL_TO_INT).astype("int64")


def clean_message(message: str) -> str:
    """Trim edges and collapse repeated whitespace without stripping useful tokens."""
    if not isinstance(message, str):
        raise TypeError("Message must be a string")
    return re.sub(r"\s+", " ", message).strip()
