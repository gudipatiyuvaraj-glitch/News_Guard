import os
import pytest
from src.preprocess import clean_text
from src.features import AuxiliaryFeaturesExtractor, Word2VecVectorizer
from app.api import app


def test_clean_text_removes_urls_and_stopwords():
    raw = "Breaking news! Check https://example.com/fake for the unbelievable story!!!"
    cleaned = clean_text(raw)
    assert "http" not in cleaned
    assert "example" not in cleaned
    assert "!" not in cleaned


def test_auxiliary_features_shape():
    ext = AuxiliaryFeaturesExtractor()
    out = ext.transform(["Short sentence.", "Another test sentence with more words!"])
    assert out.shape == (2, 5)


def test_word2vec_no_crash_on_unseen():
    vec = Word2VecVectorizer(vector_size=20, min_count=1)
    vec.fit(["real news government report", "fake rumor social media"])
    out = vec.transform(["completelyunseentokenxyz"])
    assert out.shape == (1, 20)


@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c


def test_api_malformed_inputs_return_400(client):
    assert client.post("/predict", data="not json").status_code == 400
    assert client.post("/predict", json={}).status_code == 400
    assert client.post("/predict", json={"text": "hi"}).status_code == 400
    assert client.post("/predict", json={"text": 12345}).status_code == 400


@pytest.mark.skipif(not os.path.exists("models/best_model.joblib"), reason="Trained model not present yet")
def test_api_valid_prediction(client):
    sample = (
        "The Federal Reserve announced on Wednesday that interest rates will remain "
        "unchanged following the quarterly economic review."
    )
    resp = client.post("/predict", json={"text": sample})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["label"] in ("Real", "Fake")
    assert 0.0 <= data["credibility_score"] <= 100.0
    assert isinstance(data["top_features"], list)
    assert len(data["top_features"]) > 0
