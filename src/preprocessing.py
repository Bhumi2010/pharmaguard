"""
PharmaGuard - Preprocessing & Feature Engineering
==================================================
Turns the raw patient/drug/symptom records into a numeric feature matrix
suitable for scikit-learn models.
"""

import json
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "pharmaguard_dataset.csv")
KB_PATH = os.path.join(BASE_DIR, "data", "drug_knowledge_base.json")

with open(KB_PATH) as f:
    KB = json.load(f)

ALL_SYMPTOMS = KB["all_symptoms"]
DRUG_NAMES = sorted(KB["drugs"].keys())
DRUG_CLASSES = sorted({v["class"] for v in KB["drugs"].values()})


def load_raw():
    return pd.read_csv(DATA_PATH)


def _split_list(cell):
    if pd.isna(cell) or cell == "None":
        return []
    return [x.strip() for x in str(cell).split(";") if x.strip()]


def build_features(df: pd.DataFrame, fit_encoders=None):
    """
    Convert raw dataframe into a numeric feature matrix.
    If fit_encoders is None, fit new encoders (training time).
    Otherwise reuse encoders passed in (inference time) for consistent columns.
    """
    df = df.copy()
    encoders = fit_encoders or {}

    # --- categorical encodings ---
    for col in ["drug_name", "drug_class", "gender"]:
        if fit_encoders is None:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            df[col + "_enc"] = df[col].astype(str).apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else -1
            )

    # --- boolean -> int ---
    for col in ["smoker", "alcohol_use", "pregnant", "known_drug_allergy",
                "organ_impairment_risk", "has_drug_interaction"]:
        df[col] = df[col].astype(bool).astype(int)

    # --- symptom multi-hot encoding (top signal features) ---
    symptom_lists = df["reported_symptoms"].apply(_split_list)
    for symptom in ALL_SYMPTOMS:
        col_name = "sym_" + symptom.replace(" ", "_").replace("/", "_")
        df[col_name] = symptom_lists.apply(lambda lst: int(symptom in lst))

    # --- engineered numeric features ---
    df["dose_per_kg"] = df["dose_mg"] / df["weight_kg"]
    df["age_group"] = pd.cut(
        df["age"], bins=[-1, 12, 18, 40, 65, 120],
        labels=[0, 1, 2, 3, 4]
    ).astype(int)

    feature_cols = [
        "age", "age_group", "weight_kg", "dose_mg", "dose_per_kg",
        "num_other_medications", "num_symptoms",
        "smoker", "alcohol_use", "pregnant", "known_drug_allergy",
        "organ_impairment_risk", "has_drug_interaction",
        "drug_name_enc", "drug_class_enc", "gender_enc",
    ] + [c for c in df.columns if c.startswith("sym_")]

    X = df[feature_cols]
    return X, encoders, feature_cols


def get_train_test(test_size=0.2, random_state=42):
    from sklearn.model_selection import train_test_split

    df = load_raw()
    X, encoders, feature_cols = build_features(df, fit_encoders=None)
    y = df["adr_occurred"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, encoders, feature_cols
