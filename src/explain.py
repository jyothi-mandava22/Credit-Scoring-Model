import shap
import matplotlib.pyplot as plt
import joblib
import os
from preprocess import load_and_clean, feature_engineer, get_splits

def generate_shap_plots(model, X_test, output_dir="models/"):
    os.makedirs(output_dir, exist_ok=True)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    # Beeswarm summary plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, show=False)
    plt.savefig(f"{output_dir}shap_summary.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved shap_summary.png")

    # Bar plot
    plt.figure()
    shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
    plt.savefig(f"{output_dir}shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()
    print("Saved shap_bar.png")

    return shap_values, explainer

if __name__ == "__main__":
    print("Loading data and model...")
    df = load_and_clean("data/raw/cs-training.csv")
    df = feature_engineer(df)
    _, X_test, _, _ = get_splits(df)

    model = joblib.load("models/xgb_model.pkl")

    print("Generating SHAP plots...")
    generate_shap_plots(model, X_test)
    print("Done.")