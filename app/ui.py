import gradio as gr
import matplotlib.pyplot as plt
import requests

API_URL = "http://127.0.0.1:5000/predict"


def make_gauge_plot(score: float, label: str):
    fig, ax = plt.subplots(figsize=(6, 1.4))
    color = "#2ecc71" if score >= 50 else "#e74c3c"
    ax.barh([0], [100], color="#ecf0f1", height=0.5)
    ax.barh([0], [score], color=color, height=0.5)
    ax.set_xlim(0, 100)
    ax.set_yticks([])
    ax.set_xlabel("Credibility Score (0 = Fake, 100 = Real)")
    ax.set_title(f"Prediction: {label} ({score:.1f}/100)", fontweight="bold")
    plt.tight_layout()
    return fig


def make_shap_plot(top_features: list):
    names = [f["feature"] for f in reversed(top_features)]
    vals = [f["shap_value"] for f in reversed(top_features)]
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in vals]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.barh(names, vals, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("SHAP Impact (+ Supports Real | - Supports Fake)")
    ax.set_title("Top Linguistic & Statistical Indicators")
    plt.tight_layout()
    return fig


def analyze_article(text: str):
    if not text or len(text.strip()) < 5:
        return "Invalid Input", 0.0, None, None
    resp = requests.post(API_URL, json={"text": text}, timeout=30)
    if resp.status_code != 200:
        err = resp.json().get("error", "API error")
        return f"Error: {err}", 0.0, None, None

    data = resp.json()
    label = data["label"]
    score = data["credibility_score"]
    gauge_fig = make_gauge_plot(score, label)
    shap_fig = make_shap_plot(data["top_features"])
    return label, score, gauge_fig, shap_fig


demo = gr.Interface(
    fn=analyze_article,
    inputs=gr.Textbox(lines=10, placeholder="Paste a news article here...", label="News Article Text"),
    outputs=[
        gr.Textbox(label="Classification"),
        gr.Number(label="Credibility Score (0-100)"),
        gr.Plot(label="Credibility Gauge"),
        gr.Plot(label="SHAP Feature Importance"),
    ],
    title="NewsGuard - Fake News Detection & Credibility Scoring",
    description="Classifies news articles as Real or Fake, assigns a 0-100 credibility score, and explains key indicators using SHAP.",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
