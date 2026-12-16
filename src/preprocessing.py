"""Preprocessing yang disalin dari Notebook 01, sel 22–24."""
import re
import unicodedata
import nltk
from functools import lru_cache
from nltk.corpus import stopwords
from nltk.stem import SnowballStemmer, WordNetLemmatizer
from nltk.tokenize import word_tokenize

@lru_cache(maxsize=1)
def custom_stopwords():
    return set(stopwords.words("english")) - KEEP_WORDS

CONTRACTIONS = {
    "ain't": "is not", "aren't": "are not", "can't": "cannot", "couldn't": "could not",
    "didn't": "did not", "doesn't": "does not", "don't": "do not", "hadn't": "had not",
    "hasn't": "has not", "haven't": "have not", "he'd": "he would", "he'll": "he will",
    "he's": "he is", "here's": "here is", "how's": "how is", "i'd": "i would",
    "i'll": "i will", "i'm": "i am", "i've": "i have", "isn't": "is not",
    "it'd": "it would", "it'll": "it will", "it's": "it is", "let's": "let us",
    "mustn't": "must not", "needn't": "need not", "shan't": "shall not", "she'd": "she would",
    "she'll": "she will", "she's": "she is", "shouldn't": "should not", "that's": "that is",
    "there's": "there is", "they'd": "they would", "they'll": "they will", "they're": "they are",
    "they've": "they have", "wasn't": "was not", "we'd": "we would", "we'll": "we will",
    "we're": "we are", "we've": "we have", "weren't": "were not", "what's": "what is",
    "where's": "where is", "who's": "who is", "why's": "why is", "won't": "will not",
    "wouldn't": "would not", "you'd": "you would", "you'll": "you will", "you're": "you are", "you've": "you have",
}
RE_HTML = re.compile(r"</?[A-Za-z][A-Za-z0-9]*(?:\s[^>]*)?/?>")
RE_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
RE_CONTRACTIONS = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(CONTRACTIONS, key=len, reverse=True)) + r")\b")
RE_NON_ALPHA = re.compile(r"[^a-z\s]")
RE_MULTI_SPACE = re.compile(r"\s+")

def clean_text_basic(text: str) -> str:
    if not isinstance(text, str):
        return ""
    s = unicodedata.normalize("NFKC", text)
    s = s.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = RE_URL.sub(" ", RE_HTML.sub(" ", s)).lower()
    s = RE_CONTRACTIONS.sub(lambda m: CONTRACTIONS[m.group(0)], s)
    return RE_MULTI_SPACE.sub(" ", RE_NON_ALPHA.sub(" ", s)).strip()

KEEP_WORDS = {
    "not", "no", "nor", "never", "neither", "none",
    "but", "however", "although", "though", "before", "after", "until", "while", "then",
}
STEMMER = SnowballStemmer("english")

def preprocess_basic(text: str) -> str:
    return clean_text_basic(text)

def preprocess_stopword(text: str) -> str:
    tokens = [t for t in clean_text_basic(text).split() if len(t) >= 2 and t not in custom_stopwords()]
    return " ".join(tokens)

def preprocess_stem(text: str) -> str:
    tokens = [STEMMER.stem(t) for t in clean_text_basic(text).split() if len(t) >= 2 and t not in custom_stopwords()]
    return " ".join(tokens)

LEMMATIZER = WordNetLemmatizer()

def get_wordnet_pos(tag: str) -> str:
    if tag.startswith("J"): return "a"
    if tag.startswith("V"): return "v"
    if tag.startswith("N"): return "n"
    if tag.startswith("R"): return "r"
    return "n"

def preprocess_lemma(text: str) -> str:
    cleaned = clean_text_basic(text)
    if not cleaned: return ""
    tagged = nltk.pos_tag(word_tokenize(cleaned))
    out = [LEMMATIZER.lemmatize(w, pos=get_wordnet_pos(t)) for w, t in tagged]
    return " ".join(w for w in out if len(w) >= 2 and w not in custom_stopwords())

def preprocess_text(text: str, mode: str = "lemma") -> str:
    if mode == "basic": return preprocess_basic(text)
    if mode == "stopword": return preprocess_stopword(text)
    if mode == "stem": return preprocess_stem(text)
    if mode == "lemma": return preprocess_lemma(text)
    raise ValueError(f"Mode tidak dikenal: {mode!r}")

