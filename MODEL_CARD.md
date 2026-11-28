# Model Card - NewsGuard Fake News Detection System

## Model Details
- **Model Name:** NewsGuard Classifier (XGBoost + FeatureUnion NLP Pipeline)
- **Task:** Binary classification (`Real` vs. `Fake`) and bounded Credibility Scoring (`0-100`)
- **Features:** Scikit-Learn `FeatureUnion` combining:
  - Sparse Unigram + Bigram TF-IDF (`max_features=3000`, `sublinear_tf=True`)
  - Dense Gensim Word2Vec mean sentence embeddings (`vector_size=100`)
  - Dense auxiliary linguistic & statistical features (`flesch_kincaid_grade`, `sentiment_polarity`, `article_char_len`, `article_word_len`, `punctuation_ratio`)
- **Explainability:** SHAP `TreeExplainer` with summary and individual force plots

## Training & Evaluation Data
- **Dataset:** Kaggle Fake & Real News (ISOT: `Fake.csv` + `True.csv`), deduplicated and stratified-sampled to **12,000** articles (54.2% Real, 45.8% Fake)
- **Data Split:** Stratified 80% Train (`9,600`) / 10% Validation (`1,200`) / 10% Held-out Test (`1,200`)
- **Leakage Prevention:** All transformers (`TfidfVectorizer`, `Word2VecVectorizer`, `StandardScaler`) are fitted strictly inside Scikit-Learn `Pipeline` folds on training data only.

## Quantitative Evaluation
### 5-Fold Stratified Cross-Validation (Training Split)
| Model | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|
| XGBoost | 0.9943 | 0.9971 | 0.9957 | 0.9998 |
| SVM (Calibrated LinearSVC) | 0.9858 | 0.9894 | 0.9876 | 0.9988 |
| GradientBoosting | 0.9761 | 0.9873 | 0.9817 | 0.9983 |
| LogisticRegression | 0.9762 | 0.9839 | 0.9800 | 0.9972 |
| RandomForest | 0.9676 | 0.9889 | 0.9781 | 0.9978 |
| GaussianNB | 0.9676 | 0.9696 | 0.9686 | 0.9752 |

### Held-Out Test Set (Best Tuned Models)
- **XGBoost (`learning_rate=0.1, max_depth=4`):** Precision **0.9969**, Recall **0.9985**, F1 **0.9977**, ROC-AUC **0.9997** (Confusion Matrix: `[[548, 2], [1, 649]]`)
- **SVM (`C=2.0`):** Precision **0.9847**, Recall **0.9908**, F1 **0.9877**, ROC-AUC **0.9989**

## Intended Use & Limitations
- **Intended Use:** Decision-support and educational misinformation screening based on linguistic patterns and readability cues.
- **Limitations:** Trained on English news articles from 2016-2017 ISOT corpus; publisher style markers (e.g., wire-service formatting) may strongly influence predictions; does not perform live fact verification against external knowledge bases.
- **Responsible Use:** Credibility scores reflect model probability (`P(Real) * 100`) and should supplement, not replace, human editorial judgment.
