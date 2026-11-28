import os
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap


def _get_feature_names(features_union) -> list:
    names = []
    for branch_name, transformer in features_union.transformer_list:
        if branch_name == "tfidf":
            raw_names = transformer.named_steps["tfidf"].get_feature_names_out()
            names.extend([f"{n}" for n in raw_names])
        elif branch_name == "w2v":
            raw_names = transformer.named_steps["w2v"].get_feature_names_out()
            names.extend(list(raw_names))
        elif branch_name == "aux":
            raw_names = transformer.named_steps["aux"].get_feature_names_out()
            names.extend(list(raw_names))
    return names


def _extract_class1_shap(shap_vals, expected_val):
    if isinstance(shap_vals, list):
        sv = np.asarray(shap_vals[1])
        ev = float(expected_val[1]) if np.ndim(expected_val) > 0 else float(expected_val)
    elif np.asarray(shap_vals).ndim == 3:
        sv = np.asarray(shap_vals)[:, :, 1]
        ev = float(expected_val[1]) if np.ndim(expected_val) > 0 else float(expected_val)
    else:
        sv = np.asarray(shap_vals)
        ev = float(expected_val[0]) if np.ndim(expected_val) > 0 else float(expected_val)
    return sv, ev


def explain_single_prediction(tree_pipeline, text: str, top_n: int = 10) -> list:
    features = tree_pipeline.named_steps["features"]
    clf = tree_pipeline.named_steps["clf"]
    feature_names = _get_feature_names(features)

    X_vec = features.transform([text])
    X_dense = X_vec.toarray() if hasattr(X_vec, "toarray") else np.asarray(X_vec)

    explainer = shap.TreeExplainer(clf)
    shap_vals = explainer.shap_values(X_dense)
    sv, _ = _extract_class1_shap(shap_vals, explainer.expected_value)

    sample_sv = sv[0]
    top_idx = np.argsort(np.abs(sample_sv))[::-1][:top_n]
    return [
        {
            "feature": feature_names[idx],
            "shap_value": round(float(sample_sv[idx]), 5),
            "impact": "supports_real" if sample_sv[idx] >= 0 else "supports_fake",
        }
        for idx in top_idx
    ]


def generate_shap_reports():
    os.makedirs("reports/shap", exist_ok=True)
    tree_pipe = joblib.load("models/best_tree_model.joblib")
    test_df = pd.read_csv("data/processed/test.csv").head(200)

    features = tree_pipe.named_steps["features"]
    clf = tree_pipe.named_steps["clf"]
    feature_names = _get_feature_names(features)

    X_vec = features.transform(test_df["text"].tolist())
    X_dense = X_vec.toarray() if hasattr(X_vec, "toarray") else np.asarray(X_vec)

    explainer = shap.TreeExplainer(clf)
    raw_sv = explainer.shap_values(X_dense)
    sv, ev = _extract_class1_shap(raw_sv, explainer.expected_value)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(sv, X_dense, feature_names=feature_names, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig("reports/shap/summary_plot.png", dpi=150)
    plt.close()

    for i in range(min(3, len(X_dense))):
        fp = shap.force_plot(
            ev,
            sv[i],
            np.round(X_dense[i], 3),
            feature_names=feature_names,
            matplotlib=False,
        )
        shap.save_html(f"reports/shap/force_plot_sample_{i+1}.html", fp)

        plt.figure(figsize=(12, 3))
        shap.force_plot(
            ev,
            sv[i],
            np.round(X_dense[i], 3),
            feature_names=feature_names,
            matplotlib=True,
            show=False,
        )
        plt.tight_layout()
        plt.savefig(f"reports/shap/force_plot_sample_{i+1}.png", dpi=150)
        plt.close()

    print("Saved SHAP summary plot and 3 force plots to reports/shap/")


if __name__ == "__main__":
    generate_shap_reports()
