"""Unit checks for labels, dataset validation, and message prediction."""

import unittest
from pathlib import Path

import pandas as pd

from src.predict import predict_message
from src.preprocessing import LABEL_TO_INT, clean_message, encode_labels, validate_dataset
from src.train import build_pipeline


PROJECT = Path(__file__).resolve().parents[1]


class SpamClassifierTests(unittest.TestCase):
    def test_label_encoding_matches_assignment(self):
        self.assertEqual(LABEL_TO_INT, {"ham": 0, "spam": 1})
        encoded = encode_labels(pd.Series(["ham", "spam", "ham"]))
        self.assertEqual(encoded.tolist(), [0, 1, 0])

    def test_dataset_validation_preserves_repeats(self):
        frame = pd.DataFrame({"label": ["ham", "ham"], "message": ["hello", "hello"]})
        result = validate_dataset(frame)
        self.assertEqual(len(result), 2)

    def test_conflicting_duplicate_labels_are_rejected(self):
        frame = pd.DataFrame({"label": ["ham", "spam"], "message": ["same", "same"]})
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            validate_dataset(frame)

    def test_unknown_label_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "Unknown labels"):
            encode_labels(pd.Series(["other"]))

    def test_text_cleaning_only_normalizes_whitespace(self):
        self.assertEqual(clean_message("  URGENT!   Free  prize!!!  "), "URGENT! Free prize!!!")

    def test_pipeline_has_required_tfidf_configuration(self):
        pipeline = build_pipeline()
        vectorizer = pipeline.named_steps["tfidf"]
        self.assertEqual(vectorizer.min_df, 1)
        self.assertEqual(vectorizer.stop_words, "english")
        self.assertEqual(pipeline.named_steps["classifier"].__class__.__name__, "LogisticRegression")

    def test_valid_message_prediction_loads_saved_model(self):
        result = predict_message("Congratulations, you won a free prize. Reply now!")
        self.assertIn(result["prediction"], (0, 1))
        self.assertIn(result["label"], ("ham", "spam"))
        self.assertGreaterEqual(result["spam_probability"], 0)
        self.assertLessEqual(result["spam_probability"], 1)

    def test_holdout_contains_no_duplicate_message_overlap(self):
        import json

        summary = json.loads((PROJECT / "results/training_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["unique_message_overlap"], 0)

    def test_empty_and_non_string_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            predict_message("  ")
        with self.assertRaises(TypeError):
            predict_message(None)


if __name__ == "__main__":
    unittest.main()
