"""
PharmaGuard - Model Training, Comparison & Evaluation
======================================================
Trains Logistic Regression, Random Forest and Gradient Boosting classifiers
on the ADR dataset, evaluates each with Accuracy / Precision / Recall / F1 /
ROC-AUC, saves the best model + all artifacts (confusion matrices, ROC
curves, feature importance) needed for the app and the research paper.
"""

import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.preprocessing import get_train_test

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")
STEEL_BLUE = "#2c5f8a"
ACCENT = "#e0725a"


def evaluate(name, model, X_test, y_test, proba):
    preds = model.predict(X_test)
    metrics = {
        "accuracy": round(accuracy_score(y_test, preds), 4),
        "precision": round(precision_score(y_test, preds), 4),
        "recall": round(recall_score(y_test, preds), 4),
        "f1_score": round(f1_score(y_test, preds), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
    }
    print(f"\n{name}: {metrics}")
    return metrics, preds


def plot_confusion(name, y_test, preds, fname):
    cm = confusion_matrix(y_test, preds)
    plt.figure(figsize=(4.2, 3.8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["No ADR", "ADR"], yticklabels=["No ADR", "ADR"])
    plt.title(f"Confusion Matrix - {name}")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, fname), dpi=130)
    plt.close()


def plot_roc_curves(results, y_test):
    plt.figure(figsize=(5.5, 4.5))
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(y_test, r["proba"])
        plt.plot(fpr, tpr, label=f"{name} (AUC={r['metrics']['roc_auc']:.2f})", linewidth=2)
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves - Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "roc_curves.png"), dpi=130)
    plt.close()


def plot_feature_importance(model, feature_cols, name, fname):
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
    else:
        return
    idx = np.argsort(importances)[-15:]
    plt.figure(figsize=(6.5, 5.5))
    plt.barh(np.array(feature_cols)[idx], importances[idx], color=STEEL_BLUE)
    plt.xlabel("Importance")
    plt.title(f"Top Feature Importance - {name}")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, fname), dpi=130)
    plt.close()
    return dict(zip(np.array(feature_cols)[idx][::-1].tolist(), importances[idx][::-1].tolist()))


def main():
    X_train, X_test, y_train, y_test, encoders, feature_cols = get_train_test()

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=12, min_samples_leaf=3,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=250, max_depth=3, learning_rate=0.08, random_state=42
        ),
    }

    results = {}
    for name, model in models.items():
        if name == "Logistic Regression":
            model.fit(X_train_scaled, y_train)
            proba = model.predict_proba(X_test_scaled)[:, 1]
            metrics, preds = evaluate(name, model, X_test_scaled, y_test, proba)
        else:
            model.fit(X_train, y_train)
            proba = model.predict_proba(X_test)[:, 1]
            metrics, preds = evaluate(name, model, X_test, y_test, proba)

        fname_safe = name.lower().replace(" ", "_")
        plot_confusion(name, y_test, preds, f"confusion_{fname_safe}.png")
        fi = plot_feature_importance(model, feature_cols, name, f"feature_importance_{fname_safe}.png")

        results[name] = {"model": model, "metrics": metrics, "proba": proba, "feature_importance": fi}

    plot_roc_curves(results, y_test)

    # pick best model by F1 score (balances precision/recall for imbalanced ADR data)
    best_name = max(results, key=lambda n: results[n]["metrics"]["f1_score"])
    best_model = results[best_name]["model"]
    print(f"\n>>> BEST MODEL: {best_name}")

    # save artifacts
    joblib.dump(best_model, os.path.join(MODELS_DIR, "best_model.pkl"))
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(encoders, os.path.join(MODELS_DIR, "encoders.pkl"))
    joblib.dump(feature_cols, os.path.join(MODELS_DIR, "feature_cols.pkl"))
    with open(os.path.join(MODELS_DIR, "best_model_name.txt"), "w") as f:
        f.write(best_name)

    # also save individual models for the "model comparison" feature
    for name, r in results.items():
        fname_safe = name.lower().replace(" ", "_")
        joblib.dump(r["model"], os.path.join(MODELS_DIR, f"model_{fname_safe}.pkl"))

    comparison_table = {
        name: r["metrics"] for name, r in results.items()
    }
    with open(os.path.join(REPORTS_DIR, "model_comparison.json"), "w") as f:
        json.dump({
            "best_model": best_name,
            "results": comparison_table,
            "feature_importance": {n: r["feature_importance"] for n, r in results.items()},
            "n_train": len(X_train),
            "n_test": len(X_test),
        }, f, indent=2)

    # comparison bar chart
    df_cmp = pd.DataFrame(comparison_table).T[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    df_cmp.plot(kind="bar", figsize=(8, 5), colormap="viridis")
    plt.title("Model Comparison - PharmaGuard")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.xticks(rotation=15)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORTS_DIR, "model_comparison.png"), dpi=130)
    plt.close()

    print("\nSaved all models, scaler, encoders and evaluation reports.")
    print(json.dumps(comparison_table, indent=2))


if __name__ == "__main__":
    main()
