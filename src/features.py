import string
import numpy as np
import textstat
from textblob import TextBlob
from gensim.models import Word2Vec
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from src.preprocess import TextPreprocessor

_AUX_CACHE = {}


class Word2VecVectorizer(BaseEstimator, TransformerMixin):
    def __init__(self, vector_size: int = 100, window: int = 5, min_count: int = 2, seed: int = 42):
        self.vector_size = vector_size
        self.window = window
        self.min_count = min_count
        self.seed = seed
        self.model_ = None

    def fit(self, X, y=None):
        sentences = [doc.split() for doc in X if isinstance(doc, str) and doc.strip()]
        if not sentences:
            sentences = [["placeholder"]]
        self.model_ = Word2Vec(
            sentences=sentences,
            vector_size=self.vector_size,
            window=self.window,
            min_count=self.min_count,
            workers=4,
            seed=self.seed,
        )
        return self

    def transform(self, X):
        vectors = np.zeros((len(X), self.vector_size), dtype=np.float32)
        wv = self.model_.wv
        for i, doc in enumerate(X):
            words = [w for w in doc.split() if w in wv]
            if words:
                vectors[i] = np.mean(wv[words], axis=0)
        return vectors

    def get_feature_names_out(self, input_features=None):
        return np.array([f"w2v_{i}" for i in range(self.vector_size)])


class AuxiliaryFeaturesExtractor(BaseEstimator, TransformerMixin):
    FEATURE_NAMES = np.array([
        "flesch_kincaid_grade",
        "sentiment_polarity",
        "article_char_len",
        "article_word_len",
        "punctuation_ratio",
    ])

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = []
        punct_set = set(string.punctuation)
        for text in X:
            s = text if isinstance(text, str) else ""
            cached = _AUX_CACHE.get(s)
            if cached is not None:
                rows.append(cached)
                continue
            char_len = max(len(s), 1)
            word_len = len(s.split())
            punct_count = sum(1 for ch in s if ch in punct_set)
            punct_ratio = punct_count / char_len
            snippet = s[:8000]
            try:
                fk_grade = float(textstat.flesch_kincaid_grade(snippet)) if word_len > 3 else 0.0
            except Exception:
                fk_grade = 0.0
            polarity = float(TextBlob(snippet).sentiment.polarity) if snippet.strip() else 0.0
            feat = [fk_grade, polarity, float(len(s)), float(word_len), float(punct_ratio)]
            _AUX_CACHE[s] = feat
            rows.append(feat)
        return np.asarray(rows, dtype=np.float32)

    def get_feature_names_out(self, input_features=None):
        return self.FEATURE_NAMES


class DenseTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X.toarray() if hasattr(X, "toarray") else np.asarray(X)


def build_feature_union(max_tfidf_features: int = 3000, w2v_size: int = 100) -> FeatureUnion:
    tfidf_branch = Pipeline([
        ("clean", TextPreprocessor()),
        ("tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=max_tfidf_features,
            sublinear_tf=True,
        )),
    ])

    w2v_branch = Pipeline([
        ("clean", TextPreprocessor()),
        ("w2v", Word2VecVectorizer(vector_size=w2v_size)),
        ("scaler", StandardScaler()),
    ])

    aux_branch = Pipeline([
        ("aux", AuxiliaryFeaturesExtractor()),
        ("scaler", StandardScaler()),
    ])

    return FeatureUnion([
        ("tfidf", tfidf_branch),
        ("w2v", w2v_branch),
        ("aux", aux_branch),
    ])
