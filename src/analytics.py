"""
PharmaGuard - Analytics helpers for the Drug Safety Analytics Dashboard.
"""
import pandas as pd
from src.preprocessing import load_raw


def get_dashboard_data():
    df = load_raw()

    adr_by_drug = (
        df.groupby("drug_name")["adr_occurred"]
        .agg(["mean", "count"])
        .rename(columns={"mean": "adr_rate", "count": "total_cases"})
        .sort_values("adr_rate", ascending=False)
    )

    top_symptoms = (
        df["reported_symptoms"].str.split("; ").explode()
        .value_counts().drop("None", errors="ignore").head(10)
    )

    severity_dist = df[df["adr_occurred"] == 1]["adr_severity"].value_counts()

    age_risk = df.groupby(pd.cut(df["age"], bins=[0, 18, 35, 50, 65, 100]))["adr_occurred"].mean()

    class_risk = df.groupby("drug_class")["adr_occurred"].mean().sort_values(ascending=False)

    return {
        "df": df,
        "adr_by_drug": adr_by_drug,
        "top_symptoms": top_symptoms,
        "severity_dist": severity_dist,
        "age_risk": age_risk,
        "class_risk": class_risk,
        "overall_adr_rate": df["adr_occurred"].mean(),
        "total_records": len(df),
        "interaction_flagged": df["has_drug_interaction"].sum(),
    }
