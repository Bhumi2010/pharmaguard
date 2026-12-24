# 🛡️ PharmaGuard
### Explainable AI-Based Adverse Drug Reaction (ADR) Risk Prediction and Drug Safety Analytics

A final-year B.Tech CSE project: a working, end-to-end AI system that predicts the risk of an adverse drug reaction, explains *why*, checks drug-drug interaction safety, and visualizes drug-safety patterns on an analytics dashboard.

---

## ✨ The four pillars

1. **🧠 ADR Risk Prediction** — patient + drug details in → calibrated risk score out.
2. **💊 Drug Interaction Safety Check** — two-drug lookup against a documented interaction knowledge base.
3. **🔍 Explainable AI** — every prediction is backed by the factors that drove it.
4. **📊 Drug Safety Analytics Dashboard** — ADR patterns discovered across the dataset.

## 📄 PDF Prediction Report Generation

PharmaGuard also supports downloadable PDF reports after ADR risk prediction.

Users can generate a structured PDF report containing their prediction results and relevant patient information.

**Features included in the PDF report:**

- **Patient Information:** Age, gender, drug name, dosage, weight, and other available patient inputs.
- **ADR Risk Assessment:** Predicted ADR risk level and probability.
- **Model Information:** Machine learning model used for the prediction.
- **Drug Safety Information:** Drug class and drug-drug interaction status.
- **Contributing Factors:** Factors associated with the predicted ADR risk.
- **Known Adverse Drug Reactions:** Available documented ADR information for the selected medication.
- **Medical Disclaimer:** Important information regarding the limitations of AI-generated predictions.

### How to Generate a PDF Report

1. Navigate to the ADR Risk Prediction page.
2. Enter the required patient and medication details.
3. Generate the ADR risk prediction.
4. Review the prediction results and explainability information.
5. Scroll down to the **Download Prediction Report** section.
6. Click **Download PDF Report** to download the generated report.

### Technology Used

- Python
- Streamlit
- ReportLab
- Python BytesIO for in-memory PDF generation

---

## 🧱 Tech stack

| Layer | Technology |
|---|---|
| Frontend + Backend | **Streamlit** (Python) — single deployable app |
| Machine Learning | **scikit-learn** — Logistic Regression, Random Forest, Gradient Boosting |
| Data processing | Pandas, NumPy |
| Visualization | Plotly, Matplotlib, Seaborn |
| Model persistence | joblib |
| PDF Report Generation | **ReportLab** |

---

## 📁 Project structure

```text
pharmaguard/
├── app.py                     # Streamlit app (frontend + calls backend logic)
├── requirements.txt            # Project dependencies
├── data/
│   ├── generate_dataset.py    # Builds the literature-informed patient dataset
│   ├── pharmaguard_dataset.csv
│   └── drug_knowledge_base.json
├── src/
│   ├── preprocessing.py       # Feature engineering
│   ├── train_models.py        # Trains + compares 3 ML models, saves best
│   ├── predict.py             # Prediction + interaction-check backend
│   ├── analytics.py           # Dashboard data preparation
│   └── report_generator.py    # Generates downloadable ADR prediction PDF reports
├── models/                    # Saved trained models (.pkl)
└── reports/                   # Confusion matrices, ROC curves, metrics (for the paper)
```

---

## ▶️ How to run it

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. (Already done, but if you want to regenerate) build the dataset
python data/generate_dataset.py

# 3. (Already done, but if you want to retrain) train the models
python src/train_models.py

# 4. Launch the app
streamlit run app.py
```

Then open the local URL Streamlit prints (usually `http://localhost:8501`).

---

## 🔐 Authentication & Database setup (Supabase Auth + RLS)

PharmaGuard uses **Supabase Auth (Google OAuth with PKCE)** for sign-in and **Supabase PostgreSQL** with Row-Level Security (`auth.uid()`) so every Google user gets a unique Supabase UUID and isolated prediction history.

1. **Create the database schema**:
   - Open your **Supabase Dashboard → SQL Editor** and run `supabase_schema.sql` (creates `profiles`, `predictions`, the `auth.users` trigger, and RLS policies).

2. **Enable Google OAuth in Supabase**:
   - In **Supabase Dashboard → Authentication → Providers → Google**, enable Google and paste your Google OAuth **Client ID** and **Client Secret**.
   - In **Supabase Dashboard → Authentication → URL Configuration**, set **Site URL** to `http://localhost:8501` and add `http://localhost:8501/**` (plus `https://<your-app>.streamlit.app/**` for deployment) under **Redirect URLs**.
   - In **Google Cloud Console → Credentials → OAuth 2.0 Client**, add `https://<your-project-ref>.supabase.co/auth/v1/callback` under **Authorized redirect URIs**.

3. **Configure local secrets**:
   - Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and fill in your `[supabase]` `url`, `key` (publishable/anon key), and `redirect_uri` (never commit `.streamlit/secrets.toml`).
   - On **Streamlit Community Cloud**, paste the same `[supabase]` TOML block into your app's **Secrets** settings.

---

## 📊 Current model results (already trained and saved)

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.8988 | 0.8799 | 0.8690 | 0.8744 | 0.9692 |
| **Random Forest (best)** | **0.9044** | **0.9321** | 0.8243 | **0.8749** | **0.9667** |
| Gradient Boosting | 0.9000 | 0.9374 | 0.8074 | 0.8675 | 0.9685 |

These are **real numbers from a real train/test split** on the generated dataset (8,000 records, 80/20 split, stratified). Use them directly in your research paper's Experimental Results section — do not fabricate different numbers.

All plots (confusion matrices, ROC curves, feature importance, model comparison chart) are already saved in `/reports` — ready to paste into your paper or PPT.

---

## 🗂️ About the dataset (important — read before your viva)

Real patient-level FAERS data requires institutional access, heavy de-identification, and complex multi-table joins that are not realistic to complete in a short capstone timeline. So `generate_dataset.py` builds a **literature-informed, simulated dataset** by parsing real-world data:

- All **~2,900 real-world drugs** and their respective drug classes from `drugs_side_effects_drugs_com.csv`.
- Each drug's **well-documented, publicly known common ADR profile** is parsed directly from the Drugs.com CSV side effects descriptions.
- 18 **real, clinically documented drug-drug interaction pairs** (e.g. Warfarin + Aspirin bleeding risk, Sertraline + Tramadol serotonin syndrome risk).
- 8,000 simulated patient records generated by sampling from these real association patterns, combined with realistic risk modifiers: age, dose vs. typical range, polypharmacy, smoking/alcohol, pregnancy, allergy history, and organ-impairment risk.

This means the labels follow **genuine pharmacological logic**, not random noise — which is why the trained models achieve meaningful, non-trivial performance. Be transparent about this in your paper's "Dataset" and "Limitations" sections; it is a legitimate and common approach for an academic prototype, but it is **not equivalent to real-world clinical validation**.

If you want to swap in a real dataset later (e.g. from Kaggle or openFDA/FAERS), keep the same column names in `pharmaguard_dataset.csv` (`drug_name`, `age`, `gender`, `weight_kg`, `dose_mg`, `reported_symptoms`, `adr_occurred`, etc.) and re-run `train_models.py` — everything else keeps working unchanged.

---

## ⚠️ Scope & limitations (put this in your paper too)

- Predicts **risk / signal**, not a diagnosis — does not establish that a drug *causes* a reaction (mirrors FDA's own caution about adverse-event reports).
- Covers all ~2,900 drugs from the Drugs.com CSV and 18 interaction pairs.
- Trained on simulated data — not clinically validated.
- Intended as a **decision-support tool**, never a replacement for a clinician.
- PDF reports are generated from the application's prediction results and should not be interpreted as clinical diagnoses or treatment recommendations.

---

## 🎤 Viva / defense talking points

- **"Why not TensorFlow/deep learning?"** — With ~6,000 training records, tree-based models (Random Forest, Gradient Boosting) are the right tool: they outperform deep nets on small tabular data and are far more explainable, which matters for a healthcare decision-support tool.
- **"Why is Random Forest your best model?"** — It achieves the highest accuracy (0.9044) and F1-score (0.8749) among the three models, with a strong ROC-AUC (0.9667). Its precision (0.9321) is also high, which is important in ADR detection where false alarms can erode clinician trust.
- **"How is it explainable?"** — Global feature importance (Explainable AI page) plus per-prediction contributing factors, shown as chips on the prediction result.
- **"How does PDF report generation work?"** — The application uses ReportLab to generate a structured PDF containing prediction results, patient information, contributing factors, and a medical disclaimer. The PDF is generated in memory and provided to users through Streamlit's download button.
- **"What would you add with more time?"** — Real FAERS integration, hospital/EHR connection, wearable data, federated learning, multilingual symptom intake — all listed explicitly as Future Scope so you're not overclaiming.
