"""
PharmaGuard - Prediction & Drug Interaction Backend
====================================================
Loads the trained model + encoders and exposes clean prediction functions
used by the Streamlit frontend. Also implements the Drug Interaction
Safety Check lookup.
"""

import json
import os

import joblib
import numpy as np
import pandas as pd

from src.preprocessing import ALL_SYMPTOMS, DRUG_NAMES, DRUG_CLASSES, KB, build_features

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

DRUGS_KB = KB["drugs"]
INTERACTIONS = KB["interactions"]  # list of [drugA, drugB, severity, explanation]


def _load_artifacts():
    model = joblib.load(os.path.join(MODELS_DIR, "best_model.pkl"))
    scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
    encoders = joblib.load(os.path.join(MODELS_DIR, "encoders.pkl"))
    feature_cols = joblib.load(os.path.join(MODELS_DIR, "feature_cols.pkl"))
    with open(os.path.join(MODELS_DIR, "best_model_name.txt")) as f:
        model_name = f.read().strip()
    return model, scaler, encoders, feature_cols, model_name


_ARTIFACTS = None


def get_artifacts():
    global _ARTIFACTS
    if _ARTIFACTS is None:
        _ARTIFACTS = _load_artifacts()
    return _ARTIFACTS


def risk_level_from_prob(prob: float) -> str:
    if prob >= 0.66:
        return "HIGH"
    if prob >= 0.35:
        return "MODERATE"
    return "LOW"


def predict_adr_risk(patient: dict):
    """
    patient dict keys expected:
      drug_name, age, gender, weight_kg, dose_mg, other_medications (list),
      reported_symptoms (list), smoker, alcohol_use, pregnant,
      known_drug_allergy, organ_impairment_risk
    """
    model, scaler, encoders, feature_cols, model_name = get_artifacts()
    info = DRUGS_KB[patient["drug_name"]]

    other_meds = patient.get("other_medications", [])
    row = {
        "drug_name": patient["drug_name"],
        "drug_class": info["class"],
        "age": patient["age"],
        "gender": patient["gender"],
        "weight_kg": patient["weight_kg"],
        "dose_mg": patient["dose_mg"],
        "num_other_medications": len(other_meds),
        "other_medications": "; ".join(other_meds) if other_meds else "None",
        "reported_symptoms": "; ".join(patient.get("reported_symptoms", [])) or "None",
        "num_symptoms": len(patient.get("reported_symptoms", [])),
        "smoker": patient.get("smoker", False),
        "alcohol_use": patient.get("alcohol_use", False),
        "pregnant": patient.get("pregnant", False),
        "known_drug_allergy": patient.get("known_drug_allergy", False),
        "organ_impairment_risk": patient.get("organ_impairment_risk", False),
        "has_drug_interaction": bool(check_interactions(patient["drug_name"], other_meds)),
    }
    df_row = pd.DataFrame([row])
    X, _, _ = build_features(df_row, fit_encoders=encoders)
    X = X[feature_cols]  # ensure column order matches training

    if model_name == "Logistic Regression":
        X_input = scaler.transform(X)
    else:
        X_input = X

    proba = float(model.predict_proba(X_input)[0, 1])
    level = risk_level_from_prob(proba)

    # local explainability: intersect model's global top features with
    # this patient's *active* (non-zero / risk-elevating) feature values
    contributing = []
    if hasattr(model, "feature_importances_"):
        importances = dict(zip(feature_cols, model.feature_importances_))
    elif hasattr(model, "coef_"):
        importances = dict(zip(feature_cols, np.abs(model.coef_[0])))
    else:
        importances = {}

    human_labels = {
        "age": "Patient age",
        "dose_mg": "Dosage amount",
        "dose_per_kg": "Dose relative to body weight",
        "num_other_medications": "Number of concurrent medications (polypharmacy)",
        "num_symptoms": "Number of reported symptoms",
        "smoker": "Smoking status",
        "alcohol_use": "Alcohol use",
        "pregnant": "Pregnancy",
        "known_drug_allergy": "Known drug allergy history",
        "organ_impairment_risk": "Possible kidney/liver sensitivity",
        "has_drug_interaction": "Detected drug-drug interaction",
        "drug_name_enc": "Specific drug selected",
        "drug_class_enc": "Drug class",
        "gender_enc": "Gender",
        "age_group": "Age group",
    }

    active_flags = {
        "smoker": row["smoker"], "alcohol_use": row["alcohol_use"],
        "pregnant": row["pregnant"], "known_drug_allergy": row["known_drug_allergy"],
        "organ_impairment_risk": row["organ_impairment_risk"],
        "has_drug_interaction": row["has_drug_interaction"],
    }
    ranked = sorted(importances.items(), key=lambda kv: kv[1], reverse=True)
    for feat, imp in ranked:
        if feat.startswith("sym_"):
            sym_name = feat[4:].replace("_", " ")
            if X.iloc[0][feat] == 1:
                contributing.append((f"Reported symptom: {sym_name}", imp))
        elif feat in active_flags and active_flags[feat] == 1:
            contributing.append((human_labels.get(feat, feat), imp))
        elif feat in ("dose_mg", "dose_per_kg", "num_other_medications", "num_symptoms", "age"):
            contributing.append((human_labels.get(feat, feat), imp))
        if len(contributing) >= 6:
            break

    return {
        "probability": proba,
        "risk_level": level,
        "model_used": model_name,
        "contributing_factors": contributing[:6],
        "interaction_detected": row["has_drug_interaction"],
        "drug_class": info["class"],
        "known_adrs_for_drug": info["adrs"],
    }


def check_interactions(drug_a: str, other_drugs: list):
    """Return list of interaction dicts between drug_a and any drug in other_drugs."""
    found = []
    for a, b, severity, explanation in INTERACTIONS:
        for other in other_drugs:
            if (drug_a == a and other == b) or (drug_a == b and other == a):
                found.append({"drug_a": a, "drug_b": b, "severity": severity, "explanation": explanation})
    return found


def check_pair_interaction(drug_a: str, drug_b: str):
    for a, b, severity, explanation in INTERACTIONS:
        if {a, b} == {drug_a, drug_b}:
            return {"drug_a": a, "drug_b": b, "severity": severity, "explanation": explanation}
    return None


def load_comparison_report():
    with open(os.path.join(REPORTS_DIR, "model_comparison.json")) as f:
        return json.load(f)
