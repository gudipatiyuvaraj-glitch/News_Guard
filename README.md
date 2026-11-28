# NewsGuard - Fake News Detection & Credibility Scoring System

An end-to-end NLP machine learning pipeline that classifies news articles as **Real** or **Fake**, outputs a probability-derived **0-100 credibility score**, explains predictions with **SHAP TreeExplainer**, and serves results via a **Flask REST API** and **Gradio UI**.

## Key Results
- **Best Model:** Tuned XGBoost achieving **0.9977 F1** and **0.9997 ROC-AUC** on the held-out test set (1,200 articles).
- **6 Algorithms Compared (5-Fold Stratified CV):** XGBoost, SVM, Gradient Boosting, Logistic Regression, Random Forest, Gaussian Naive Bayes.

## Setup
~~~bash
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -c "import nltk; nltk.download('stopwords'); nltk.download('punkt')"
~~~

## Run Pipeline
~~~bash
python -m src.data_prep --source isot --fake-csv data/raw/Fake.csv --true-csv data/raw/True.csv
python -m src.train
python -m src.explain
python -m pytest -v
~~~

## Run Flask API & Gradio UI
Terminal 1 (API):
~~~bash
python -m app.api
~~~
Terminal 2 (Gradio UI):
~~~bash
python -m app.ui
~~~

## API Documentation (`POST /predict`)
- **Endpoint:** `POST http://127.0.0.1:5000/predict`
- **Request JSON:** `{"text": "Full news article text..."}`
- **Response JSON (`200 OK`):**
~~~json
{
  "label": "Real",
  "credibility_score": 98.42,
  "probability_real": 0.9842,
  "top_features": [
    {"feature": "reuters", "shap_value": 1.421, "impact": "supports_real"}
  ]
}
~~~
- **Error Handling (`400 Bad Request`):** Non-JSON requests, missing `text` field, or text shorter than 5 characters return structured JSON `{"error": "..."}`.

## Explainability & Experiment Tracking
![SHAP Summary Plot](reports/shap/summary_plot.png)
![MLflow Dashboard](reports/mlflow_dashboard.png)
