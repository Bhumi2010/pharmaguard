"""
PharmaGuard - Dataset Generator from Drugs.com CSV
==================================================
Generates a patient-level pharmacovigilance dataset for ADR (Adverse Drug
Reaction) risk prediction using real drug side effects data.
"""

import numpy as np
import pandas as pd
import json
import os
import hashlib

RNG = np.random.default_rng(42)

# Load the real dataset from CSV
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(BASE_DIR, "drugs_side_effects_drugs_com.csv")

if not os.path.exists(CSV_PATH):
    raise FileNotFoundError(f"Expected source CSV at: {CSV_PATH}")

print(f"Loading drugs side effects from: {CSV_PATH}")
raw_df = pd.read_csv(CSV_PATH)

# Clean and extract drugs
DRUGS = {}
SYMPTOMS_VOCAB = [
    'Nausea', 'Vomiting', 'Diarrhea', 'Headache', 'Dizziness', 'Fatigue', 'Rash', 
    'Constipation', 'Drowsiness', 'Dry mouth', 'Insomnia', 'Itching', 'Abdominal pain', 
    'Muscle pain', 'Joint pain', 'Cough', 'Fever', 'Anxiety', 'Blurred vision', 
    'Shortness of breath', 'Sweating', 'Tremor', 'Heartburn', 'Bleeding', 'Bruising', 
    'Hair loss', 'Confusion', 'Weight gain', 'Weight loss', 'Palpitations', 
    'Photosensitivity', 'Tinnitus', 'Muscle weakness', 'Allergic reaction', 'Dehydration', 
    'Bradycardia', 'Tendon pain', 'Ataxia', 'Ankle swelling', 'Hypoglycemia', 
    'Hyperkalemia', 'Hypokalemia', 'Swelling', 'Sore throat', 'Stomach pain', 
    'Chest pain', 'Loss of appetite', 'Numbness', 'Tingling', 'Back pain', 
    'Seizures', 'Chills', 'Hives', 'Dry skin', 'Sneezing', 'Stuffy nose'
]

# Keep track of all symptoms found across the dataset
ALL_SYMPTOMS_FOUND = set()

for idx, row in raw_df.iterrows():
    name = str(row["drug_name"]).strip().title()
    if not name or pd.isna(row["drug_name"]):
        continue
    
    # Parse drug class
    classes_str = str(row.get("drug_classes", "Other Class"))
    if pd.isna(row.get("drug_classes")) or not classes_str.strip():
        classes_str = "Other Class"
    primary_class = [c.strip().title() for c in classes_str.replace(";", ",").split(",") if c.strip()][0]
    
    # Extract symptoms from side_effects column
    se_text = str(row.get("side_effects", "")).lower()
    adrs = [sym for sym in SYMPTOMS_VOCAB if sym.lower() in se_text]
    if not adrs:
        # Fallback if no matching standard symptom found
        adrs = ["Nausea", "Fatigue"]
    
    for a in adrs:
        ALL_SYMPTOMS_FOUND.add(a)
        
    # Estimate a base severity based on pregnancy, csa and alcohol warnings
    base_sev = 0.40
    preg = str(row.get("pregnancy_category", "N")).strip().upper()
    if preg == "A":
        base_sev = 0.15
    elif preg == "B":
        base_sev = 0.25
    elif preg == "C":
        base_sev = 0.45
    elif preg == "D":
        base_sev = 0.65
    elif preg == "X":
        base_sev = 0.85
        
    csa = str(row.get("csa", "N")).strip()
    if csa != "N" and csa != "":
        base_sev += 0.10
        
    alc = str(row.get("alcohol", "")).strip()
    if alc == "X":
        base_sev += 0.10
        
    base_sev = float(np.clip(base_sev, 0.15, 0.90))
    
    # Generate typical dose range deterministically based on name hash
    hash_val = int(hashlib.md5(name.encode('utf-8')).hexdigest(), 16) % 100
    if hash_val < 20:
        dose_range = (5.0, 40.0)
    elif hash_val < 40:
        dose_range = (10.0, 100.0)
    elif hash_val < 60:
        dose_range = (50.0, 250.0)
    elif hash_val < 80:
        dose_range = (100.0, 500.0)
    else:
        dose_range = (250.0, 1000.0)
        
    # Store
    DRUGS[name] = {
        "class": primary_class,
        "adrs": adrs,
        "dose_range": dose_range,
        "severity": base_sev
    }

ALL_SYMPTOMS = sorted(list(ALL_SYMPTOMS_FOUND))

# Known high-risk interactions (standard list)
INTERACTIONS = [
    ("Warfarin", "Aspirin", "SEVERE", "Significantly increased bleeding risk (additive anticoagulant/antiplatelet effect)."),
    ("Warfarin", "Ibuprofen", "SEVERE", "NSAIDs increase bleeding risk and can displace warfarin from plasma proteins."),
    ("Warfarin", "Amoxicillin", "MODERATE", "Some antibiotics can potentiate warfarin's anticoagulant effect."),
    ("Clopidogrel", "Omeprazole", "MODERATE", "Omeprazole may reduce clopidogrel activation via CYP2C19 inhibition, reducing antiplatelet effect."),
    ("Sertraline", "Tramadol", "SEVERE", "Combined serotonergic activity raises risk of serotonin syndrome."),
    ("Sertraline", "Diazepam", "MODERATE", "Additive CNS depression / sedation risk."),
    ("Metformin", "Furosemide", "MODERATE", "Diuretic-induced renal changes can affect metformin clearance."),
    ("Losartan", "Furosemide", "MODERATE", "Combined effect can cause hypotension and electrolyte imbalance."),
    ("Atorvastatin", "Clopidogrel", "LOW", "Generally safe but monitor for muscle-related side effects."),
    ("Metoprolol", "Diazepam", "MODERATE", "Additive sedative/hypotensive effect, caution advised."),
    ("Ciprofloxacin", "Warfarin", "SEVERE", "Ciprofloxacin can markedly increase INR and bleeding risk."),
    ("Azithromycin", "Metoprolol", "MODERATE", "Both may prolong QT interval; additive cardiac risk."),
    ("Prednisone", "Ibuprofen", "MODERATE", "Combined use increases risk of GI ulceration/bleeding."),
    ("Insulin", "Metoprolol", "MODERATE", "Beta blockers can mask hypoglycemia symptoms."),
    ("Gabapentin", "Tramadol", "MODERATE", "Additive CNS depression / dizziness / sedation."),
    ("Amlodipine", "Furosemide", "LOW", "Common combination, usually well tolerated with monitoring."),
    ("Doxycycline", "Warfarin", "MODERATE", "Can potentiate anticoagulant effect."),
    ("Levothyroxine", "Omeprazole", "LOW", "PPIs may slightly reduce levothyroxine absorption; take apart."),
]

N_PATIENTS = 8000  # Slightly larger dataset to cover the wider range of real drugs

def simulate_dataset(n=N_PATIENTS, seed=42):
    rng = np.random.default_rng(seed)
    drug_names = sorted(list(DRUGS.keys()))
    rows = []

    for i in range(n):
        drug = rng.choice(drug_names)
        info = DRUGS[drug]

        age = int(np.clip(rng.normal(48, 18), 1, 95))
        gender = rng.choice(["Male", "Female"])
        weight = float(np.clip(rng.normal(70, 15), 35, 140))

        dose_lo, dose_hi = info["dose_range"]
        # some patients get an above-range ("overdose-ish") dose -> higher risk
        overdose = rng.random() < 0.12
        dose = rng.uniform(dose_hi, dose_hi * 1.6) if overdose else rng.uniform(dose_lo, dose_hi)

        n_other_meds = rng.choice([0, 1, 2, 3, 4], p=[0.35, 0.30, 0.20, 0.10, 0.05])
        other_meds = list(rng.choice([d for d in drug_names if d != drug],
                                      size=n_other_meds, replace=False)) if n_other_meds else []

        # kidney/liver sensitivity proxy (renal/hepatic impairment likelihood rises with age)
        organ_risk = rng.random() < (0.05 + age / 400)

        smoker = rng.random() < 0.18
        alcohol = rng.random() < 0.15
        pregnant = (gender == "Female" and 15 <= age <= 45 and rng.random() < 0.05)
        known_allergy = rng.random() < 0.10

        # --- base ADR probability driven by REAL severity of the drug ---
        risk_score = info["severity"] * 0.45

        # age effect: very young & elderly patients are more vulnerable
        if age < 12 or age > 65:
            risk_score += 0.12
        elif age > 55:
            risk_score += 0.06

        # dose effect
        dose_ratio = dose / dose_hi
        risk_score += 0.20 * max(0, dose_ratio - 1.0)  # overdose penalty
        risk_score += 0.05 * (dose_ratio > 0.9)

        # polypharmacy effect (more concurrent meds -> more risk)
        risk_score += 0.06 * n_other_meds

        # explicit dangerous interaction check
        interacting = False
        interaction_severity_bonus = 0.0
        for a, b, sev, _ in INTERACTIONS:
            if (drug == a and b in other_meds) or (drug == b and a in other_meds):
                interacting = True
                interaction_severity_bonus = max(
                    interaction_severity_bonus,
                    {"LOW": 0.05, "MODERATE": 0.15, "SEVERE": 0.30}[sev],
                )
        risk_score += interaction_severity_bonus

        # organ/lifestyle modifiers
        risk_score += 0.10 * organ_risk
        risk_score += 0.05 * smoker
        risk_score += 0.06 * alcohol
        risk_score += 0.15 * pregnant
        risk_score += 0.12 * known_allergy

        # gender has a very small documented variance in ADR reporting rates
        risk_score += 0.02 * (gender == "Female")

        # small random physiological noise
        risk_score += rng.normal(0, 0.07)
        risk_score = float(np.clip(risk_score, 0.02, 0.97))

        adr_occurred = rng.random() < risk_score

        # symptoms: if ADR occurred, sample from the drug's real ADR profile
        # (plus small chance of an unrelated symptom = realistic noise);
        # if not, sample generic/unrelated mild symptoms less related to the drug
        if adr_occurred:
            k = rng.integers(1, min(3, len(info["adrs"])) + 1)
            symptoms = list(rng.choice(info["adrs"], size=k, replace=False))
            if rng.random() < 0.25:
                symptoms.append(str(rng.choice(ALL_SYMPTOMS)))
        else:
            k = rng.integers(0, 2)
            symptoms = list(rng.choice(ALL_SYMPTOMS, size=k, replace=False)) if k else []

        symptoms = sorted(set(symptoms))

        if adr_occurred:
            severity_level = rng.choice(
                ["Mild", "Moderate", "Severe"],
                p=[0.5, 0.35, 0.15] if risk_score < 0.6 else [0.25, 0.40, 0.35],
            )
        else:
            severity_level = "None"

        rows.append({
            "patient_id": f"P{i+1:05d}",
            "drug_name": drug,
            "drug_class": info["class"],
            "age": age,
            "gender": gender,
            "weight_kg": round(weight, 1),
            "dose_mg": round(dose, 1),
            "num_other_medications": n_other_meds,
            "other_medications": "; ".join(other_meds) if other_meds else "None",
            "reported_symptoms": "; ".join(symptoms) if symptoms else "None",
            "num_symptoms": len(symptoms),
            "smoker": smoker,
            "alcohol_use": alcohol,
            "pregnant": pregnant,
            "known_drug_allergy": known_allergy,
            "organ_impairment_risk": organ_risk,
            "has_drug_interaction": interacting,
            "adr_occurred": int(adr_occurred),
            "adr_severity": severity_level,
        })

    return pd.DataFrame(rows)

if __name__ == "__main__":
    out_dir = os.path.dirname(os.path.abspath(__file__))
    df = simulate_dataset()
    csv_path = os.path.join(out_dir, "pharmaguard_dataset.csv")
    df.to_csv(csv_path, index=False)

    kb_path = os.path.join(out_dir, "drug_knowledge_base.json")
    with open(kb_path, "w") as f:
        json.dump({
            "drugs": DRUGS,
            "interactions": INTERACTIONS,
            "all_symptoms": ALL_SYMPTOMS,
        }, f, indent=2)

    print(f"Saved dataset: {csv_path}  shape={df.shape}")
    print(f"ADR positive rate: {df['adr_occurred'].mean():.3f}")
    print(f"Saved knowledge base: {kb_path}")
