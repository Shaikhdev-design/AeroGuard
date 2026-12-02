
from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")

# ============================================================
# AEROGUARD - MODEL EXPLAINABILITY
# SHAP ANALYSIS
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "processed" / "train_fd001_features.csv"
MODEL_PATH = ROOT / "models" / "aeroguard_best_model.joblib"
FEATURE_PATH = ROOT / "models" / "model_features.json"

REPORT_DIR = ROOT / "reports"
FIGURE_DIR = REPORT_DIR / "figures"

FIGURE_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
BACKGROUND_SIZE = 100
EXPLANATION_SIZE = 500


def main():

    print("\n" + "=" * 65)
    print("AEROGUARD - SHAP EXPLAINABILITY")
    print("=" * 65)

    # --------------------------------------------------------
    # 1. LOAD MODEL AND DATA
    # --------------------------------------------------------

    print("\n[1/5] Loading trained model and feature data...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError("Trained model not found.")

    if not DATA_PATH.exists():
        raise FileNotFoundError("Feature dataset not found.")

    model = joblib.load(MODEL_PATH)
    df = pd.read_csv(DATA_PATH)

    with open(FEATURE_PATH, "r") as file:
        feature_columns = json.load(file)

    X = (
        df[feature_columns]
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0)
    )

    print(f"Dataset shape: {X.shape}")
    print(f"Number of features: {len(feature_columns)}")

    # --------------------------------------------------------
    # 2. SELECT BACKGROUND AND EXPLANATION SAMPLES
    # --------------------------------------------------------

    print("\n[2/5] Preparing SHAP samples...")

    background = X.sample(
        n=min(BACKGROUND_SIZE, len(X)),
        random_state=RANDOM_STATE
    )

    explanation_data = X.sample(
        n=min(EXPLANATION_SIZE, len(X)),
        random_state=RANDOM_STATE + 1
    )

    print(f"Background samples: {len(background)}")
    print(f"Explanation samples: {len(explanation_data)}")

    # --------------------------------------------------------
    # 3. CALCULATE SHAP VALUES
    # --------------------------------------------------------

    print("\n[3/5] Calculating SHAP values...")

    explainer = shap.LinearExplainer(
        model,
        background
    )

    shap_result = explainer(explanation_data)

    shap_values = np.asarray(shap_result.values)

    print(f"SHAP values shape: {shap_values.shape}")

    # --------------------------------------------------------
    # 4. GLOBAL FEATURE IMPORTANCE
    # --------------------------------------------------------

    print("\n[4/5] Calculating global feature importance...")

    importance = np.abs(shap_values).mean(axis=0)

    importance_df = pd.DataFrame({
        "feature": feature_columns,
        "mean_absolute_shap": importance
    })

    importance_df = importance_df.sort_values(
        "mean_absolute_shap",
        ascending=False
    ).reset_index(drop=True)

    importance_df.insert(
        0,
        "rank",
        range(1, len(importance_df) + 1)
    )

    importance_path = REPORT_DIR / "shap_feature_importance.csv"

    importance_df.to_csv(
        importance_path,
        index=False
    )

    print("\nTOP 20 IMPORTANT FEATURES")
    print("-" * 65)

    print(
        importance_df.head(20).to_string(
            index=False,
            formatters={
                "mean_absolute_shap": lambda x: f"{x:.5f}"
            }
        )
    )

    # --------------------------------------------------------
    # 5. GENERATE SHAP VISUALIZATIONS
    # --------------------------------------------------------

    print("\n[5/5] Generating SHAP visualizations...")

    # Global feature importance bar chart.
    top_features = importance_df.head(20).sort_values(
        "mean_absolute_shap",
        ascending=True
    )

    plt.figure(figsize=(11, 8))

    plt.barh(
        top_features["feature"],
        top_features["mean_absolute_shap"]
    )

    plt.xlabel("Mean Absolute SHAP Value")
    plt.ylabel("Feature")
    plt.title("AeroGuard - Top 20 Feature Importance")
    plt.tight_layout()

    bar_path = FIGURE_DIR / "shap_feature_importance.png"

    plt.savefig(
        bar_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # SHAP beeswarm plot.
    shap.summary_plot(
        shap_values,
        explanation_data,
        show=False,
        max_display=20
    )

    beeswarm_path = FIGURE_DIR / "shap_summary.png"

    plt.savefig(
        beeswarm_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nEXPLAINABILITY FILES SAVED")
    print(f"Feature importance: {importance_path}")
    print(f"Feature importance chart: {bar_path}")
    print(f"SHAP summary plot: {beeswarm_path}")

    print("\nEXPLAINABILITY STATUS: PASS")
    print("=" * 65)


if __name__ == "__main__":
    main()
