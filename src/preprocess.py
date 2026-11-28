import re
import spacy
from nltk.corpus import stopwords
from sklearn.base import BaseEstimator, TransformerMixin

_NLP = None
_STOP_WORDS = None
_CACHE = {}


def _get_nlp():
    global _NLP, _STOP_WORDS
    if _NLP is None:
        _NLP = spacy.load("en_core_web_sm", disable=["parser", "ner"])
    if _STOP_WORDS is None:
        _STOP_WORDS = set(stopwords.words("english"))
    return _NLP, _STOP_WORDS


def _basic_strip(text: str) -> str:
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    if text in _CACHE:
        return _CACHE[text]
    nlp, stop_words = _get_nlp()
    stripped = _basic_strip(text)
    if not stripped:
        _CACHE[text] = ""
        return ""
    doc = nlp(stripped[:15000])
    tokens = [
        tok.lemma_
        for tok in doc
        if tok.is_alpha and tok.lemma_ not in stop_words and len(tok.lemma_) > 2
    ]
    out = " ".join(tokens)
    _CACHE[text] = out
    return out


class TextPreprocessor(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        nlp, stop_words = _get_nlp()
        results = [None] * len(X)
        to_process_idx = []
        to_process_texts = []

        for i, raw in enumerate(X):
            if not isinstance(raw, str):
                results[i] = ""
                continue
            cached = _CACHE.get(raw)
            if cached is not None:
                results[i] = cached
            else:
                stripped = _basic_strip(raw)
                if not stripped:
                    _CACHE[raw] = ""
                    results[i] = ""
                else:
                    to_process_idx.append((i, raw))
                    to_process_texts.append(stripped[:15000])

        if to_process_texts:
            total = len(to_process_texts)
            print(f"[SpaCy] Lemmatizing {total} uncached articles (one-time)...", flush=True)
            for idx, ((i, raw), doc) in enumerate(
                zip(to_process_idx, nlp.pipe(to_process_texts, batch_size=64)), 1
            ):
                tokens = [
                    tok.lemma_
                    for tok in doc
                    if tok.is_alpha and tok.lemma_ not in stop_words and len(tok.lemma_) > 2
                ]
                out = " ".join(tokens)
                _CACHE[raw] = out
                results[i] = out
                if idx % 2000 == 0 or idx == total:
                    print(f"[SpaCy] Processed {idx}/{total}", flush=True)

        return results
