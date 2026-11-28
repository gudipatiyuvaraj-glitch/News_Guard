import argparse
import os
import json
import time
import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier

from src.features import DenseTransformer, build_feature_union


def get_models():
    return {
        "LogisticRegression": Pipeline([
            ("features", build_feature_union()),
            ("clf", LogisticRegression(max_iter=1000, random_state=42)),
        ]),
        "GaussianNB": Pipeline([
            ("features", build_feature_union()),
            ("dense", DenseTransformer()),
            ("clf", GaussianNB()),
        ]),
        "SVM": Pipeline([
            ("features", build_feature_union()),
            ("clf", CalibratedClassifierCV(LinearSVC(random_state=42, dual="auto"), cv=3)),
        ]),
        "RandomForest": Pipeline([
            ("features", build_feature_union()),
            ("clf", RandomForestClassifier(n_estimators=100, max_depth=20, random_state=42, n_jobs=1)),
        ]),
        "GradientBoosting": Pipeline([
            ("features", build_feature_union()),
            ("clf", GradientBoostingClassifier(n_estimators=100, max_features="sqrt", random_state=42)),
        ]),
        "XGBoost": Pipeline([
            ("features", build_feature_union()),
            ("clf", XGBClassifier(
                n_estimators=120,
                max_depth=5,
                learning_rate=0.1,
                base_score=0.5,
                tree_method="hist",
                eval_metric="logloss",
                random_state=42,
                n_jobs=1,
            )),
        ]),
    }


PARAM_GRIDS = {
    "LogisticRegression": {"clf__C": [0.5, 1.0, 5.0]},
    "SVM": {"clf__estimator__C": [0.5, 1.0, 2.0]},
    "RandomForest": {"clf__n_estimators": [100, 150], "clf__max_depth": [15, 25]},
    "GradientBoosting": {"clf__n_estimators": [100, 150], "clf__learning_rate": [0.05, 0.1]},
    "XGBoost": {"clf__max_depth": [4, 6], "clf__learning_rate": [0.05, 0.1]},
    "GaussianNB": {"clf__var_smoothing": [1e-9, 1e-7]},
}

TREE_MODELS = {"RandomForest", "GradientBoosting", "XGBoost"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tune-only", action="store_true")
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    train_df = pd.read_csv("data/processed/train.csv")
    val_df = pd.read_csv("data/processed/val.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    X_train = np.array(train_df["text"].astype(str).tolist(), dtype=object)
    y_train = train_df["label"].to_numpy(dtype=int)
    X_val = np.array(val_df["text"].astype(str).tolist(), dtype=object)
    y_val = val_df["label"].to_numpy(dtype=int)
    X_test = np.array(test_df["text"].astype(str).tolist(), dtype=object)
    y_test = test_df["label"].to_numpy(dtype=int)

    mlflow.set_experiment("NewsGuard_FakeNews_Detection")

    if args.tune_only and os.path.exists("reports/model_comparison.csv"):
        comp_df = pd.read_csv("reports/model_comparison.csv").sort_values("cv_f1", ascending=False)
        print("Loaded existing 5-Fold CV Comparison:\n", comp_df.to_string(index=False), flush=True)
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scoring = ["precision", "recall", "f1", "roc_auc"]
        models = get_models()
        results = []

        for name, pipe in models.items():
            t0 = time.time()
            print(f"\n--- Evaluating {name} (5-fold Stratified CV) ---", flush=True)
            with mlflow.start_run(run_name=f"CV_{name}"):
                cv_res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
                row = {
                    "model": name,
                    "cv_precision": float(np.mean(cv_res["test_precision"])),
                    "cv_recall": float(np.mean(cv_res["test_recall"])),
                    "cv_f1": float(np.mean(cv_res["test_f1"])),
                    "cv_auc": float(np.mean(cv_res["test_roc_auc"])),
                }
                mlflow.log_metrics({k: v for k, v in row.items() if k != "model"})
                results.append(row)
                print(f"{row} ({time.time() - t0:.1f}s)", flush=True)

        comp_df = pd.DataFrame(results).sort_values("cv_f1", ascending=False)
        comp_df.to_csv("reports/model_comparison.csv", index=False)
        print("\n=== 5-Fold CV Comparison ===\n", comp_df.to_string(index=False), flush=True)

    top2 = comp_df["model"].head(2).tolist()
    best_tree_name = comp_df[comp_df["model"].isin(TREE_MODELS)]["model"].iloc[0]
    to_tune = list(dict.fromkeys(top2 + [best_tree_name]))

    tuned_models = {}
    tuned_scores = {}

    X_train_full = np.concatenate([X_train, X_val])
    y_train_full = np.concatenate([y_train, y_val])

    for name in to_tune:
        t0 = time.time()
        print(f"\n--- GridSearchCV Tuning: {name} ---", flush=True)
        with mlflow.start_run(run_name=f"Tuned_{name}"):
            gs = GridSearchCV(
                get_models()[name],
                PARAM_GRIDS[name],
                cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
                scoring="f1",
                n_jobs=1,
                verbose=2,
            )
            gs.fit(X_train_full, y_train_full)
            best_est = gs.best_estimator_

            preds = best_est.predict(X_test)
            probs = best_est.predict_proba(X_test)[:, 1]
            metrics = {
                "test_precision": float(precision_score(y_test, preds)),
                "test_recall": float(recall_score(y_test, preds)),
                "test_f1": float(f1_score(y_test, preds)),
                "test_auc": float(roc_auc_score(y_test, probs)),
            }
            mlflow.log_params(gs.best_params_)
            mlflow.log_metrics(metrics)
            try:
                mlflow.sklearn.log_model(
                    best_est,
                    name=f"model_{name}",
                    serialization_format="cloudpickle",
                )
            except Exception:
                tmp_path = f"models/{name}_mlflow.joblib"
                joblib.dump(best_est, tmp_path)
                mlflow.log_artifact(tmp_path, artifact_path=f"model_{name}")

            tuned_models[name] = best_est
            tuned_scores[name] = metrics["test_f1"]
            print(f"{name} Best Params: {gs.best_params_} ({time.time() - t0:.1f}s)", flush=True)
            print(f"{name} Test Metrics: {metrics}", flush=True)
            print("Confusion Matrix:\n", confusion_matrix(y_test, preds), flush=True)
            print(classification_report(y_test, preds, target_names=["Fake", "Real"]), flush=True)

    best_overall_name = max(top2, key=lambda m: tuned_scores[m])
    best_model = tuned_models[best_overall_name]
    best_tree_model = tuned_models[best_tree_name]

    joblib.dump(best_model, "models/best_model.joblib")
    joblib.dump(best_tree_model, "models/best_tree_model.joblib")

    summary = {
        "best_overall_model": best_overall_name,
        "best_overall_test_f1": tuned_scores[best_overall_name],
        "best_tree_model": best_tree_name,
        "best_tree_test_f1": tuned_scores[best_tree_name],
    }
    with open("reports/best_model_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nSaved models successfully:", summary, flush=True)


if __name__ == "__main__":
    main()
