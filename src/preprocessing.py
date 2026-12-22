"""
preprocessing.py — text cleaning shared by the baseline, embedding, and
transformer models. Keep this identical across models so any accuracy
difference in your comparison table is attributable to the model, not to
inconsistent preprocessing.
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

_NLTK_READY = False


def ensure_nltk_data():
    """Downloads the small NLTK resources needed, once per environment."""
    global _NLTK_READY
    if _NLTK_READY:
        return
    for pkg in ["stopwords", "wordnet", "omw-1.4"]:
        try:
            nltk.data.find(f"corpora/{pkg}")
        except LookupError:
            nltk.download(pkg, quiet=True)
    _NLTK_READY = True


def clean_text(text: str) -> str:
    """Lowercase, strip placeholders/URLs/digits/punctuation, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"x{2,}", " ", text)          # CFPB redacts PII as XXXX/XX
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def tokenize_lemmatize(text: str, stop_words: set, lemmatizer: WordNetLemmatizer) -> str:
    """Remove stopwords, lemmatize, return a cleaned string ready for TF-IDF
    or as sentence-transformer input."""
    tokens = [t for t in text.split() if t not in stop_words and len(t) > 2]
    tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return " ".join(tokens)


def preprocess_series(texts) -> list:
    """Full pipeline: clean -> stopword removal -> lemmatize, for a list/Series
    of raw narrative strings."""
    ensure_nltk_data()
    stop_words = set(stopwords.words("english"))
    lemmatizer = WordNetLemmatizer()
    cleaned = [clean_text(t) for t in texts]
    return [tokenize_lemmatize(t, stop_words, lemmatizer) for t in cleaned]


if __name__ == "__main__":
    sample = [
        "I was charged XXXX in fees and I'm not sure why!! Please help ASAP.",
        "The company threatened legal action over an unauthorized transaction.",
    ]
    print(preprocess_series(sample))
