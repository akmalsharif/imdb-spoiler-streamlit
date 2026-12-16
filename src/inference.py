"""Inference only: never fit or change the trained vocabulary."""
from pathlib import Path
import json
import joblib
import numpy as np
import sklearn

LABELS = {0: "Non-Spoiler", 1: "Spoiler"}

def load_model(root):
    root = Path(root)
    meta = json.loads((root / "models/final_model_meta.json").read_text(encoding="utf-8"))
    version = meta.get("sklearn_version")
    if version and version != sklearn.__version__:
        raise RuntimeError(f"Versi scikit-learn model {version}, versi runtime {sklearn.__version__}. Samakan versi sebelum memuat model.")
    pipe = joblib.load(root / "models/final_model.joblib")
    if list(pipe.classes_) != [0, 1]:
        raise ValueError("Model harus memiliki kelas 0 (Non-Spoiler) dan 1 (Spoiler).")
    if meta["score_kind"] not in {"decision", "proba"}:
        raise ValueError("Jenis skor tidak didukung.")
    if meta["preprocessing"] not in {"basic", "stopword", "stem", "lemma"}:
        raise ValueError("Mode preprocessing tidak didukung.")
    return pipe, meta

def get_threshold(meta):
    return float(meta.get("threshold_tuned", meta["threshold_default"]))

def predict_reviews(texts, pipe, meta, preprocess=None):
    if preprocess is None:
        from src.preprocessing import preprocess_text
        preprocess = preprocess_text
    result = []
    usable, indices = [], []
    for i, text in enumerate(texts):
        row = {"review_text": text if isinstance(text, str) else "",
               "clean_text": "", "prediction": None, "score": None,
               "status": ""}
        result.append(row)
        if not isinstance(text, str) or not text.strip():
            row["status"] = "Teks kosong"
            continue
        clean = preprocess(text, mode=meta["preprocessing"])
        row["clean_text"] = clean
        if not clean:
            row["status"] = "Tidak ada token setelah preprocessing"
            continue
        usable.append(clean)
        indices.append(i)
    if not usable:
        return result
    # Refuse to classify documents containing no terms in learned vocabulary.
    matrix = pipe.named_steps["vectorizer"].transform(usable)
    known = np.asarray(matrix.getnnz(axis=1)).ravel() > 0
    for i, ok in zip(indices, known):
        if not ok:
            result[i]["status"] = "Tidak ada term dalam vocabulary model"
    if not known.any():
        return result
    selected = [t for t, ok in zip(usable, known) if ok]
    if meta["score_kind"] == "proba":
        scores = pipe.predict_proba(selected)[:, 1]
    else:
        scores = pipe.decision_function(selected)
    threshold = get_threshold(meta)
    for i, score in zip([i for i, ok in zip(indices, known) if ok], scores):
        result[i].update(prediction=LABELS[int(score >= threshold)], score=float(score), status="OK")
    return result

def build_demo():
    """Synthetic data: demonstration only, unrelated to study metrics."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    texts = [
        "the hero dies in the final scene", "the killer is his brother",
        "at the end she discovers the secret", "the villain is actually her father",
        "the ending reveals the murderer", "the main character dies and the brother survives",
        "the cinematography is beautiful and the acting is excellent",
        "the music and dialogue are wonderful", "an enjoyable movie with excellent acting",
        "the film has great pacing and beautiful visuals", "i love the soundtrack",
        "the actors deliver a great performance and the music is wonderful",
    ]
    pipe = Pipeline([("vectorizer", TfidfVectorizer(ngram_range=(1, 2))),
                     ("classifier", LogisticRegression(random_state=42))])
    pipe.fit(texts, [1]*6+[0]*6)
    return pipe, {"algorithm_name": "Logistic Regression (demo sintetis)",
                  "preprocessing": "basic", "feature_method": "tfidf",
                  "score_kind": "proba", "threshold_default": 0.5, "demo": True}
