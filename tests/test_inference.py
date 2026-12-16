import unittest
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import LinearSVC
from src.inference import build_demo, predict_reviews, get_threshold

def clean(text, mode):
    return text.lower()

class InferenceTest(unittest.TestCase):
    def test_probability_and_invalid(self):
        pipe, meta = build_demo()
        rows = predict_reviews(["hero dies", "", "xyzzy"], pipe, meta, clean)
        self.assertEqual(rows[0]["status"], "OK")
        self.assertTrue(0 <= rows[0]["score"] <= 1)
        self.assertEqual(rows[0]["prediction"], "Spoiler" if rows[0]["score"] >= 0.5 else "Non-Spoiler")
        self.assertIsNone(rows[1]["prediction"])
        self.assertIsNone(rows[2]["prediction"])

    def test_tuned_threshold(self):
        pipe, meta = build_demo()
        meta["threshold_tuned"] = 1.0
        self.assertEqual(get_threshold(meta), 1)
        row = predict_reviews(["hero dies"], pipe, meta, clean)[0]
        self.assertEqual(row["prediction"], "Non-Spoiler")

    def test_svm(self):
        pipe = Pipeline([("vectorizer", CountVectorizer()), ("classifier", LinearSVC(random_state=42))])
        pipe.fit(["hero dies", "killer revealed", "great acting", "excellent acting"], [1, 1, 0, 0])
        meta = dict(preprocessing="basic", score_kind="decision", threshold_default=0.0)
        row = predict_reviews(["hero dies"], pipe, meta, clean)[0]
        self.assertAlmostEqual(row["score"], float(pipe.decision_function(["hero dies"])[0]))
        self.assertEqual(row["prediction"], "Spoiler" if row["score"] >= 0 else "Non-Spoiler")

if __name__ == "__main__":
    unittest.main()
