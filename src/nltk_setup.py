"""Install only resources needed by the notebook preprocessing."""
import nltk

RESOURCES = {
    "stopwords": "corpora/stopwords",
    "punkt": "tokenizers/punkt",
    "punkt_tab": "tokenizers/punkt_tab",
    "averaged_perceptron_tagger_eng": "taggers/averaged_perceptron_tagger_eng",
    "wordnet": "corpora/wordnet",
    "omw-1.4": "corpora/omw-1.4",
}

def ensure_resources(mode):
    required = [] if mode == "basic" else ["stopwords"]
    if mode == "lemma":
        required = list(RESOURCES)
    for name in required:
        hint = RESOURCES[name]
        try:
            nltk.data.find(hint)
        except LookupError:
            try:
                nltk.data.find(hint + ".zip")
            except LookupError:
                if not nltk.download(name, quiet=True):
                    raise RuntimeError(f"Gagal mengunduh data NLTK {name}. Jalankan python -m src.nltk_setup saat terhubung internet.")

if __name__ == "__main__":
    ensure_resources("lemma")
