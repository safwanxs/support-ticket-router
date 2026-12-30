"""Train TF-IDF + LogisticRegression baseline vs LinearSVC for support ticket routing."""

import argparse
import json
from pathlib import Path
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import generate_ticket_dataset, infer_priority


def train_and_evaluate(artifacts_dir: str | Path = "artifacts", seed: int = 42) -> dict:
    """Train LogisticRegression baseline vs Calibrated LinearSVC."""
    df = generate_ticket_dataset(n_samples=1000, seed=seed)
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"], df["category"], test_size=0.2, random_state=seed, stratify=df["category"]
    )

    lr_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("clf", LogisticRegression(max_iter=1000, random_state=seed)),
        ]
    )
    svc_pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
            ("clf", CalibratedClassifierCV(LinearSVC(dual="auto", random_state=seed), cv=3)),
        ]
    )

    lr_pipe.fit(X_train, y_train)
    svc_pipe.fit(X_train, y_train)

    lr_pred = lr_pipe.predict(X_test)
    svc_pred = svc_pipe.predict(X_test)

    out = Path(artifacts_dir)
    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(svc_pipe, out / "ticket_router.joblib")

    report = {
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "models": {
            "logistic_regression_baseline": {
                "accuracy": round(float(accuracy_score(y_test, lr_pred)), 4),
                "macro_f1": round(float(f1_score(y_test, lr_pred, average="macro")), 4),
            },
            "calibrated_linear_svc": {
                "accuracy": round(float(accuracy_score(y_test, svc_pred)), 4),
                "macro_f1": round(float(f1_score(y_test, svc_pred, average="macro")), 4),
            },
        },
    }
    (out / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def route_ticket(text: str, model_path: str | Path = "artifacts/ticket_router.joblib") -> dict:
    """Predict category, confidence, and priority for a support ticket."""
    if not text or not text.strip():
        raise ValueError("Ticket text must be non-empty.")
    p = Path(model_path)
    if not p.exists():
        train_and_evaluate(artifacts_dir=p.parent)
    model = joblib.load(p)
    cat = str(model.predict([text])[0])
    probs = model.predict_proba([text])[0]
    return {
        "category": cat,
        "priority": infer_priority(text, cat),
        "confidence": round(float(max(probs)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Support Ticket Router.")
    parser.add_argument("--artifacts-dir", type=str, default="artifacts")
    args = parser.parse_args()
    print(json.dumps(train_and_evaluate(artifacts_dir=args.artifacts_dir), indent=2))


if __name__ == "__main__":
    main()
