"""Load the fitted classifier and predict ham/spam for a user message."""

from __future__ import annotations

from pathlib import Path

from joblib import load

from .preprocessing import INT_TO_LABEL


def predict_message(message: str, model_path: str | Path | None = None) -> dict:
    """Return binary class, readable label and spam probability for one message."""
    if not isinstance(message, str):
        raise TypeError("Message must be a string")
    if not message.strip():
        raise ValueError("Message cannot be empty")
    model_file = Path(model_path) if model_path else Path(__file__).resolve().parents[1] / "models/spam_tfidf_logreg.joblib"
    model = load(model_file)
    prediction = int(model.predict([message])[0])
    probability = float(model.predict_proba([message])[0, 1])
    return {"prediction": prediction, "label": INT_TO_LABEL[prediction], "spam_probability": probability}


def main() -> None:
    print("Spam / Ham message classifier - educational use only. Type 'quit' to exit.")
    while True:
        try:
            message = input("Message: ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if message.strip().lower() in {"quit", "exit"}:
            break
        if not message.strip():
            print("Enter a non-empty message.")
            continue
        result = predict_message(message)
        print(f"Prediction: {result['label'].upper()} ({result['prediction']}) | spam probability: {result['spam_probability']:.3f}")


if __name__ == "__main__":
    main()
