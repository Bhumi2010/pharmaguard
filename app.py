"""
PharmaGuard - AI-Based Early Detection of Adverse Drug Reactions
==================================================================
Streamlit application (frontend + backend in one deployable app).

Run with:  streamlit run app.py
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from src.preprocessing import ALL_SYMPTOMS, DRUG_NAMES, KB
from src.predict import (
    predict_adr_risk, check_pair_interaction, load_comparison_report, DRUGS_KB,
)
from src.analytics import get_dashboard_data
from src.report_generator import generate_prediction_report
from src.auth import (
    get_google_login_url,
    exchange_oauth_code,
    get_current_user,
    logout_user,
)
from src.db import (
    save_prediction,
    get_history,
    delete_history,
)

# ---------------------------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="PharmaGuard | AI Adverse Drug Reaction Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# GLOBAL STYLE — design tokens
# ---------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500&display=swap');

:root{
  --bg:#F3F7F7;
  --surface:#FFFFFF;
  --ink:#0D2B2E;
  --muted:#5C7C7E;
  --primary:#0F5C5C;
  --primary-dark:#0A3538;
  --accent:#3F8EFC;
  --safe:#1FA679;
  --moderate:#E8A33D;
  --danger:#D6455A;
  --line:#DCE7E7;
}

html, body, [class*="css"]  { font-family:'Inter', sans-serif; color:var(--ink); }
h1,h2,h3,h4, .hero-title { font-family:'Space Grotesk', sans-serif; }

.stApp { background:var(--bg); }
section[data-testid="stSidebar"]{
  background:linear-gradient(180deg,var(--primary-dark) 0%, var(--primary) 100%);
}
section[data-testid="stSidebar"] * { color:#EAF4F4 !important; }
section[data-testid="stSidebar"] .stRadio label{
  font-family:'Space Grotesk', sans-serif; font-weight:600; font-size:0.95rem;
}
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.15); }

/* ---- Hero band ---- */
.pg-hero{
  background:radial-gradient(circle at 15% 20%, #123C40 0%, #0A2A2E 60%, #081F22 100%);
  border-radius:18px; padding:2.6rem 2.8rem; color:#F4FBFB; margin-bottom:1.6rem;
  box-shadow:0 12px 30px rgba(10,42,46,0.25);
}
.pg-hero .eyebrow{
  font-family:'JetBrains Mono', monospace; letter-spacing:.14em; font-size:.72rem;
  color:#7FD9C4; text-transform:uppercase; margin-bottom:.5rem;
}
.pg-hero h1{ font-size:2.6rem; margin:0 0 .5rem 0; font-weight:700; color:#FFFFFF;}
.pg-hero p.sub{ font-size:1.05rem; color:#C7E4E1; max-width:640px; line-height:1.55;}
.pg-hero-stats{ display:flex; gap:2.4rem; margin-top:1.6rem; flex-wrap:wrap;}
.pg-hero-stat .num{ font-family:'Space Grotesk'; font-size:1.6rem; font-weight:700; color:#7FD9C4;}
.pg-hero-stat .lbl{ font-size:.78rem; color:#9CC5C1; text-transform:uppercase; letter-spacing:.06em;}

/* ---- Cards ---- */
.pg-card{
  background:var(--surface); border:1px solid var(--line); border-radius:14px;
  padding:1.3rem 1.5rem; box-shadow:0 2px 10px rgba(15,92,92,0.05); height:100%;
  min-height: 195px;
  display: flex;
  flex-direction: column;
  justify-content: flex-start;
  transition: transform 0.3s cubic-bezier(0.25, 0.8, 0.25, 1), box-shadow 0.3s cubic-bezier(0.25, 0.8, 0.25, 1);
}
.pg-card h4{ margin-top:0; color:var(--primary-dark); }
.pillar-num{
  font-family:'JetBrains Mono'; font-size:.72rem; color:var(--accent); font-weight:600;
  letter-spacing:.08em;
}

.pg-card-link {
  text-decoration: none !important;
  color: inherit !important;
  display: block;
  height: 100%;
}
.pg-card-link:hover {
  text-decoration: none !important;
  color: inherit !important;
}

.pg-card-link:hover .pg-card {
  transform: translateY(-6px);
  box-shadow: 0 12px 24px rgba(15, 92, 92, 0.15);
  border-color: var(--accent);
  cursor: pointer;
}

/* ---- Badges ---- */
.badge{ display:inline-block; padding:.28rem .85rem; border-radius:999px; font-weight:700;
  font-family:'Space Grotesk'; font-size:.95rem; letter-spacing:.02em;}
.badge-high{ background:rgba(214,69,90,0.12); color:var(--danger); border:1.5px solid var(--danger);}
.badge-moderate{ background:rgba(232,163,61,0.14); color:#9C6B12; border:1.5px solid var(--moderate);}
.badge-low{ background:rgba(31,166,121,0.12); color:var(--safe); border:1.5px solid var(--safe);}
.badge-severe{ background:rgba(214,69,90,0.14); color:var(--danger); border:1.5px solid var(--danger);}
.sev-LOW{color:var(--safe); font-weight:700;}
.sev-MODERATE{color:#9C6B12; font-weight:700;}
.sev-SEVERE{color:var(--danger); font-weight:700;}

/* ---- Factor chips ---- */
.factor-chip{
  display:inline-flex; align-items:center; gap:.4rem; background:#EFF6F5; border:1px solid var(--line);
  border-radius:10px; padding:.5rem .8rem; margin:.25rem .35rem .25rem 0; font-size:.86rem; color:var(--ink);
}
.factor-chip .dot{ width:7px; height:7px; border-radius:50%; background:var(--accent); }

/* ---- Section headers ---- */
.section-eyebrow{
  font-family:'JetBrains Mono'; font-size:.72rem; letter-spacing:.14em; text-transform:uppercase;
  color:var(--accent); font-weight:600; margin-bottom:.15rem;
}

/* buttons */
.stButton>button{
  background:var(--primary); color:#fff; border-radius:10px; font-weight:600; border:none;
  padding:.6rem 1.4rem; font-family:'Space Grotesk';
}
.stButton>button:hover{ background:var(--primary-dark); color:#fff; }

hr{ border-color:var(--line); }
[data-testid="stMetricValue"]{ font-family:'Space Grotesk'; color:var(--primary-dark); }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# AUTHENTICATION GATE (Supabase Auth - Google OAuth PKCE)
# ---------------------------------------------------------------------------
if "code" in st.query_params:
    try:
        exchange_oauth_code(
            st.query_params["code"],
            pkce_id=st.query_params.get("pkce_id"),
        )
    except Exception as exc:
        st.error(f"Google sign-in could not be completed: {exc}")
    else:
        for param in ("code", "state", "pkce_id"):
            if param in st.query_params:
                del st.query_params[param]
        st.rerun()

auth_user = get_current_user()
if auth_user is None:
    _, login_col, _ = st.columns([1, 1.4, 1])
    with login_col:
        st.title("🛡️ PharmaGuard")
        st.write("Explainable AI-based Adverse Drug Reaction risk prediction and drug safety analytics.")
        st.link_button("Sign in with Google", get_google_login_url(), type="primary")
        st.caption("Academic prototype for pharmacovigilance decision support only.")
    st.stop()

user_id = str(auth_user.id)
user_email = (auth_user.email or "").strip().lower()
user_meta = auth_user.user_metadata or {}
user_name = user_meta.get("full_name") or user_meta.get("name") or user_email


# ---------------------------------------------------------------------------
# SIDEBAR NAVIGATION
# ---------------------------------------------------------------------------
st.sidebar.markdown(
    "<div style='padding:.4rem 0 1rem 0;'>"
    "<span style='font-family:Space Grotesk; font-size:1.35rem; font-weight:700;'>🛡️ PharmaGuard</span><br>"
    "<span style='font-size:.78rem; opacity:.8;'>Explainable ADR Risk Intelligence</span>"
    "</div>", unsafe_allow_html=True
)
PAGES = [
    "🏠 Home",
    "🧠 ADR Risk Prediction",
    "💊 Drug Interaction Check",
    "🔍 Explainable AI",
    "📊 Safety Analytics Dashboard",
    "🗂️ My History",
    "ℹ️ About & Limitations",
]

if "page" in st.query_params:
    qp = st.query_params["page"]
    mapping = {
        "home": "🏠 Home",
        "predict": "🧠 ADR Risk Prediction",
        "interaction": "💊 Drug Interaction Check",
        "explain": "🔍 Explainable AI",
        "analytics": "📊 Safety Analytics Dashboard",
        "history": "🗂️ My History",
        "about": "ℹ️ About & Limitations"
    }
    if qp in mapping:
        st.session_state["nav_page"] = mapping[qp]

if "nav_page" not in st.session_state:
    st.session_state["nav_page"] = "🏠 Home"

try:
    default_idx = PAGES.index(st.session_state["nav_page"])
except ValueError:
    default_idx = 0

st.sidebar.caption(f"Signed in as {user_name}")
if st.sidebar.button("Log out"):
    logout_user()
    st.rerun()
page = st.sidebar.radio("Navigate", PAGES, index=default_idx, label_visibility="collapsed")

if page != st.session_state["nav_page"]:
    st.session_state["nav_page"] = page
    reverse_mapping = {
        "🏠 Home": "home",
        "🧠 ADR Risk Prediction": "predict",
        "💊 Drug Interaction Check": "interaction",
        "🔍 Explainable AI": "explain",
        "📊 Safety Analytics Dashboard": "analytics",
        "🗂️ My History": "history",
        "ℹ️ About & Limitations": "about"
    }
    st.query_params["page"] = reverse_mapping.get(page, "home")
    st.rerun()

st.sidebar.markdown("<hr>", unsafe_allow_html=True)
report = load_comparison_report()
st.sidebar.markdown(
    f"<div style='font-size:.8rem; line-height:1.7;'>"
    f"<b>Best Model:</b> {report['best_model']}<br>"
    f"<b>F1-Score:</b> {report['results'][report['best_model']]['f1_score']}<br>"
    f"<b>ROC-AUC:</b> {report['results'][report['best_model']]['roc_auc']}<br>"
    f"<b>Training records:</b> {report['n_train']:,}"
    f"</div>", unsafe_allow_html=True
)
st.sidebar.markdown(
    "<div style='font-size:.72rem; opacity:.75; margin-top:1.4rem;'>"
    "Academic prototype for decision support only. Not a substitute for "
    "professional medical judgment.</div>", unsafe_allow_html=True
)


# ---------------------------------------------------------------------------
# PAGE: HOME
# ---------------------------------------------------------------------------
def page_home():
    data = get_dashboard_data()
    st.markdown(f"""
    <div class="pg-hero">
      <div class="eyebrow">Final Year Project · AI in Pharmacovigilance</div>
      <h1>PharmaGuard</h1>
      <p class="sub">Explainable AI-based Adverse Drug Reaction risk prediction and
      drug safety analytics — built to flag potential ADR risk early, explain
      <em>why</em>, and support faster, safer clinical decisions.</p>
      <div class="pg-hero-stats">
        <div class="pg-hero-stat"><div class="num">{data['total_records']:,}</div><div class="lbl">Patient Records</div></div>
        <div class="pg-hero-stat"><div class="num">{report['results'][report['best_model']]['accuracy']*100:.1f}%</div><div class="lbl">Model Accuracy</div></div>
        <div class="pg-hero-stat"><div class="num">{report['results'][report['best_model']]['roc_auc']:.2f}</div><div class="lbl">ROC-AUC</div></div>
        <div class="pg-hero-stat"><div class="num">{len(DRUG_NAMES)}</div><div class="lbl">Drugs Modeled</div></div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<div class='section-eyebrow'>The four pillars</div>", unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    pillars = [
        ("01", "🧠 ADR Risk Prediction", "Enter patient + drug details and get an instant, calibrated ADR risk score.", "predict"),
        ("02", "💊 Interaction Safety Check", "Look up documented risk between two co-prescribed drugs before it becomes a problem.", "interaction"),
        ("03", "🔍 Explainable AI", "Every prediction ships with the factors that drove it — never a black box.", "explain"),
        ("04", "📊 Safety Analytics", "Explore drug-level ADR patterns discovered across the underlying dataset.", "analytics"),
    ]
    pillar_routes = {
        "predict": "🧠 ADR Risk Prediction",
        "interaction": "💊 Drug Interaction Check",
        "explain": "🔍 Explainable AI",
        "analytics": "📊 Safety Analytics Dashboard",
    }
    for col, (num, title, desc, target_qp) in zip([c1, c2, c3, c4], pillars):
        with col:
            st.markdown(f"""
              <div class="pg-card">
                <div class="pillar-num">{num}</div>
                <h4>{title}</h4>
                <p style="color:var(--muted); font-size:.9rem;">{desc}</p>
              </div>""", unsafe_allow_html=True)
            if st.button("Open →", key=f"pillar_{target_qp}", use_container_width=True):
                st.session_state["nav_page"] = pillar_routes[target_qp]
                st.query_params["page"] = target_qp
                st.rerun()

    st.write("")
    st.markdown("<div class='section-eyebrow'>How it works</div>", unsafe_allow_html=True)
    st.markdown("""
    <div class="pg-card">
    <b>Patient / Drug information</b> → <b>Preprocessing & feature engineering</b> →
    <b>Trained ML model (Random Forest / Gradient Boosting / Logistic Regression)</b> →
    <b>ADR risk score & level</b> → <b>Explanation + recommended action</b>
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.info("👉 Start with **ADR Risk Prediction** in the sidebar to try a live prediction.")


# ---------------------------------------------------------------------------
# PAGE: PREDICTION
# ---------------------------------------------------------------------------
def risk_gauge(prob, level):
    color = {"LOW": "#1FA679", "MODERATE": "#E8A33D", "HIGH": "#D6455A"}[level]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=prob * 100,
        number={"suffix": "%", "font": {"size": 42, "family": "Space Grotesk"}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#5C7C7E"},
            "bar": {"color": color, "thickness": 0.32},
            "bgcolor": "white",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 35], "color": "rgba(31,166,121,0.18)"},
                {"range": [35, 66], "color": "rgba(232,163,61,0.20)"},
                {"range": [66, 100], "color": "rgba(214,69,90,0.18)"},
            ],
            "threshold": {"line": {"color": color, "width": 4}, "thickness": 0.9, "value": prob * 100},
        },
    ))
    fig.update_layout(height=280, margin=dict(l=20, r=20, t=30, b=10),
                       paper_bgcolor="rgba(0,0,0,0)", font={"color": "#0D2B2E"})
    return fig


def page_predict():
    st.markdown("<div class='section-eyebrow'>Pillar 01</div>", unsafe_allow_html=True)
    st.markdown("## 🧠 ADR Risk Prediction")
    st.caption("Enter patient and drug details. PharmaGuard predicts the likelihood of an "
               "adverse drug reaction based on patterns learned from historical data.")

    with st.form("predict_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            drug = st.selectbox("Primary drug", DRUG_NAMES)
            age = st.number_input("Patient age", min_value=1, max_value=100, value=45)
            gender = st.selectbox("Gender", ["Male", "Female"])
        with c2:
            weight = st.number_input("Weight (kg)", min_value=20.0, max_value=180.0, value=70.0, step=0.5)
            lo, hi = KB["drugs"][drug]["dose_range"]
            dose = st.number_input(f"Dose (mg) — typical range {lo}-{hi} mg", min_value=1.0,
                                    max_value=float(hi) * 2, value=float(hi))
            other_meds = st.multiselect("Other current medications", [d for d in DRUG_NAMES if d != drug])
        with c3:
            symptoms = st.multiselect("Reported symptoms", ALL_SYMPTOMS)
            flags = st.multiselect(
                "Additional risk factors",
                ["Smoker", "Alcohol use", "Pregnant", "Known drug allergy", "Kidney/Liver sensitivity"],
            )
        submitted = st.form_submit_button("🛡️ Check ADR Risk")

    if submitted:
        patient = {
            "drug_name": drug, "age": age, "gender": gender, "weight_kg": weight,
            "dose_mg": dose, "other_medications": other_meds, "reported_symptoms": symptoms,
            "smoker": "Smoker" in flags, "alcohol_use": "Alcohol use" in flags,
            "pregnant": "Pregnant" in flags, "known_drug_allergy": "Known drug allergy" in flags,
            "organ_impairment_risk": "Kidney/Liver sensitivity" in flags,
        }
        result = predict_adr_risk(patient)
        try:
            save_prediction(user_id, patient, result)
            st.caption("Saved to your history.")
        except Exception as exc:
            st.warning(f"Could not save this result to your history: {exc}")
        level = result["risk_level"]
        badge_class = {"LOW": "badge-low", "MODERATE": "badge-moderate", "HIGH": "badge-high"}[level]

        st.write("")
        rc1, rc2 = st.columns([1, 1.3])
        with rc1:
            st.plotly_chart(risk_gauge(result["probability"], level), use_container_width=True)
            st.markdown(
                f"<div style='text-align:center;'><span class='badge {badge_class}'>ADR RISK: {level}</span></div>",
                unsafe_allow_html=True,
            )
        with rc2:
            st.markdown(f"""
            <div class="pg-card">
              <b>Predicted probability:</b> {result['probability']*100:.1f}%<br>
              <b>Model used:</b> {result['model_used']}<br>
              <b>Drug class:</b> {result['drug_class']}<br>
              <b>Drug-drug interaction detected:</b> {'⚠️ Yes' if result['interaction_detected'] else 'No'}<br>
            </div>""", unsafe_allow_html=True)

            action = {
                "LOW": "Continue routine monitoring. No immediate action indicated based on current inputs.",
                "MODERATE": "Recommend clinician review, symptom monitoring, and dose reassessment.",
                "HIGH": "Recommend prompt clinical review before continuing this medication regimen.",
            }[level]
            if level != "LOW":
                st.warning(f"**Suggested next step:** {action}")
            else:
                st.success(f"**Suggested next step:** {action}")

        st.markdown("#### Why this prediction? (Explainability)")
        if result["contributing_factors"]:
            chips = "".join(
                f"<span class='factor-chip'><span class='dot'></span>{f}</span>"
                for f, _ in result["contributing_factors"]
            )
            st.markdown(chips, unsafe_allow_html=True)
        else:
            st.caption("No strongly weighted risk factors were active for this input.")

        st.markdown(
            f"<div style='color:var(--muted); font-size:.85rem; margin-top:.8rem;'>"
            f"Documented common ADRs for {drug}: {', '.join(result['known_adrs_for_drug'])}."
            f"</div>", unsafe_allow_html=True
        )
        st.caption("⚕️ This is a decision-support estimate based on historical patterns, "
                   "not a clinical diagnosis. Always confirm with a qualified healthcare professional.")
        # PDF Report Generation

        st.markdown("### 📄 Download Prediction Report")

        try:
            pdf_bytes = generate_prediction_report(patient, result)

            st.download_button(
                   label="📥 Download PDF Report",
                   data=pdf_bytes,
                   file_name="PharmaGuard_ADR_Report.pdf",
                   mime="application/pdf",
                   key="download_adr_report",
                )

        except Exception as e:
               st.error(f"Unable to generate PDF report: {e}")


# ---------------------------------------------------------------------------
# PAGE: DRUG INTERACTION CHECK
# ---------------------------------------------------------------------------
def page_interactions():
    st.markdown("<div class='section-eyebrow'>Pillar 02</div>", unsafe_allow_html=True)
    st.markdown("## 💊 Drug Interaction Safety Check")
    st.caption("Select two drugs to check for a documented interaction risk in PharmaGuard's "
               "drug-safety knowledge base.")

    c1, c2 = st.columns(2)
    with c1:
        drug_a = st.selectbox("Drug A", DRUG_NAMES, key="ia")
    with c2:
        options_b = [d for d in DRUG_NAMES if d != drug_a]
        drug_b = st.selectbox("Drug B", options_b, key="ib")

    if st.button("🔎 Check Interaction"):
        result = check_pair_interaction(drug_a, drug_b)
        if result:
            sev = result["severity"]
            badge_class = {"LOW": "badge-low", "MODERATE": "badge-moderate", "SEVERE": "badge-severe"}[sev]
            st.markdown(f"""
            <div class="pg-card">
              <span class="badge {badge_class}">{sev} RISK</span>
              <h4 style="margin-top:.8rem;">{drug_a} + {drug_b}</h4>
              <p>{result['explanation']}</p>
            </div>""", unsafe_allow_html=True)
            if sev == "SEVERE":
                st.error("⚠️ This combination is associated with a serious documented risk. Clinical review strongly advised.")
            elif sev == "MODERATE":
                st.warning("⚠️ Monitor closely if this combination is prescribed together.")
            else:
                st.info("This combination is generally low risk, but monitoring is still good practice.")
        else:
            st.success(f"✅ No documented high-risk interaction found between **{drug_a}** and **{drug_b}** "
                       "in PharmaGuard's current knowledge base.")
            st.caption("Absence of a flagged interaction does not guarantee safety — this reflects only "
                       "the interactions currently documented in the system.")

    st.write("")
    st.markdown("#### Full interaction knowledge base")
    inter_df = pd.DataFrame(KB["interactions"], columns=["Drug A", "Drug B", "Severity", "Explanation"])
    st.dataframe(inter_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE: EXPLAINABLE AI
# ---------------------------------------------------------------------------
def page_explainability():
    st.markdown("<div class='section-eyebrow'>Pillar 03</div>", unsafe_allow_html=True)
    st.markdown("## 🔍 Explainable AI")
    st.caption("PharmaGuard never returns a bare risk score — here's what drives the model's "
               "predictions overall.")

    best = report["best_model"]
    fi = report["feature_importance"].get(best, {})
    if fi:
        fi_df = pd.DataFrame(list(fi.items()), columns=["Feature", "Importance"]).sort_values("Importance")
        fig = px.bar(fi_df, x="Importance", y="Feature", orientation="h",
                     color="Importance", color_continuous_scale=["#BFE3DA", "#0F5C5C"])
        fig.update_layout(height=520, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           coloraxis_showscale=False, margin=dict(l=10, r=10, t=30, b=10))
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("""
    <div class="pg-card">
    <b>How to read this:</b> Longer bars = the model relies on that signal more heavily
    across all predictions. Symptom flags, dosage relative to body weight, polypharmacy
    (number of concurrent medications), and detected drug interactions are typically
    the strongest drivers — consistent with established pharmacovigilance knowledge that
    <i>dose, comorbidity load and drug combinations</i> are key ADR risk contributors.
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Model comparison")
    cmp_df = pd.DataFrame(report["results"]).T[["accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    cmp_df.index.name = "Model"
    st.dataframe(cmp_df.style.highlight_max(color="#D9F0EA", axis=0), use_container_width=True)

    figc, figr = st.columns(2)
    with figc:
        img_path = os.path.join("reports", f"confusion_{best.lower().replace(' ', '_')}.png")
        if os.path.exists(img_path):
            st.image(img_path, caption=f"Confusion Matrix — {best}", use_container_width=True)
    with figr:
        roc_path = os.path.join("reports", "roc_curves.png")
        if os.path.exists(roc_path):
            st.image(roc_path, caption="ROC Curves — all models", use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE: DASHBOARD
# ---------------------------------------------------------------------------
def page_dashboard():
    st.markdown("<div class='section-eyebrow'>Pillar 04</div>", unsafe_allow_html=True)
    st.markdown("## 📊 Drug Safety Analytics Dashboard")
    data = get_dashboard_data()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total records", f"{data['total_records']:,}")
    k2.metric("Overall ADR rate", f"{data['overall_adr_rate']*100:.1f}%")
    k3.metric("Cases with drug interaction flag", f"{int(data['interaction_flagged']):,}")
    k4.metric("Drugs tracked", len(DRUG_NAMES))

    st.write("")
    c1, c2 = st.columns(2)
    with c1:
        top_drugs = data["adr_by_drug"].head(10).reset_index()
        fig = px.bar(top_drugs, x="adr_rate", y="drug_name", orientation="h",
                     title="Top drug–ADR association rate", color="adr_rate",
                     color_continuous_scale=["#BFE3DA", "#0F5C5C"])
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                           coloraxis_showscale=False, yaxis_title="", xaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        sev = data["severity_dist"].reset_index()
        sev.columns = ["Severity", "Count"]
        fig2 = px.pie(sev, names="Severity", values="Count", hole=0.55,
                       title="ADR severity distribution (positive cases)",
                       color="Severity",
                       color_discrete_map={"Mild": "#1FA679", "Moderate": "#E8A33D", "Severe": "#D6455A"})
        fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        top_sym = data["top_symptoms"].reset_index()
        top_sym.columns = ["Symptom", "Count"]
        fig3 = px.bar(top_sym, x="Count", y="Symptom", orientation="h",
                      title="Most frequently reported symptoms", color="Count",
                      color_continuous_scale=["#CFE3F5", "#3F8EFC"])
        fig3.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            coloraxis_showscale=False, yaxis_title="")
        st.plotly_chart(fig3, use_container_width=True)
    with c4:
        age_risk = data["age_risk"].reset_index()
        age_risk.columns = ["Age band", "ADR rate"]
        age_risk["Age band"] = age_risk["Age band"].astype(str)
        fig4 = px.line(age_risk, x="Age band", y="ADR rate", markers=True,
                        title="ADR rate by age group")
        fig4.update_traces(line_color="#0F5C5C", marker=dict(size=10, color="#3F8EFC"))
        fig4.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                            yaxis_tickformat=".0%")
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("#### ADR rate by drug class")
    class_df = data["class_risk"].reset_index()
    class_df.columns = ["Drug class", "ADR rate"]
    fig5 = px.bar(class_df, x="Drug class", y="ADR rate", color="ADR rate",
                  color_continuous_scale=["#BFE3DA", "#0F5C5C"])
    fig5.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                        coloraxis_showscale=False, yaxis_tickformat=".0%")
    st.plotly_chart(fig5, use_container_width=True)

    with st.expander("🔬 View raw dataset sample"):
        st.dataframe(data["df"].head(50), use_container_width=True)


# ---------------------------------------------------------------------------
# PAGE: ABOUT
# ---------------------------------------------------------------------------
def page_about():
    st.markdown("## ℹ️ About PharmaGuard")
    st.markdown("""
    <div class="pg-card">
    <b>PharmaGuard</b> is an explainable, AI-based Adverse Drug Reaction (ADR) risk
    prediction and drug-safety analytics platform, built as a final-year B.Tech
    academic prototype.
    </div>
    """, unsafe_allow_html=True)

    st.write("")
    st.markdown("#### Tech stack")
    st.markdown("""
    - **Frontend + backend:** Streamlit (Python) — single deployable application
    - **ML layer:** scikit-learn (Logistic Regression, Random Forest, Gradient Boosting)
    - **Data processing:** Pandas, NumPy
    - **Visualization:** Plotly, Matplotlib, Seaborn
    - **Model persistence:** joblib
    """)

    st.markdown("#### Dataset & methodology")
    st.markdown("""
    The training data is a **literature-informed, simulated patient-level dataset**
    covering 25 widely used drugs across 15 drug classes. Each drug's associated ADR
    profile, typical dosage range and interaction risks are grounded in commonly
    documented pharmacology / drug-safety information. Patient records (age, gender,
    weight, dose, symptoms, polypharmacy, lifestyle and interaction flags) were then
    simulated using realistic risk relationships, so the resulting labels follow
    genuine pharmacological logic rather than random noise.

    **This is disclosed transparently:** PharmaGuard does not use real patient FAERS
    records (which require institutional access and heavy de-identification), so the
    reported metrics reflect performance on this simulated benchmark, not real-world
    clinical validation.
    """)

    st.markdown("#### Limitations")
    st.markdown("""
    - Trained on simulated, literature-informed data — not validated on real clinical records.
    - Covers **25 drugs** and **18 documented interaction pairs**; unseen drugs cannot be assessed.
    - Predicts **risk / signal**, not a diagnosis — it does not establish that a drug *causes* a reaction.
    - Should be used strictly as a **decision-support tool**, always alongside clinical judgment.
    """)

    st.markdown("#### Future scope")
    st.markdown("""
    Real-time patient monitoring · hospital/EHR integration · wearable device data ·
    federated learning across institutions · multilingual symptom intake ·
    transformer-based clinical NLP for unstructured notes.
    """)

    st.caption("FDA guidance notes that adverse-event reports alone do not establish that a "
               "drug caused a reported event — PharmaGuard is framed accordingly, as risk/signal "
               "prediction and decision support, not medical diagnosis.")
    st.caption("Your saved predictions are stored privately under your Google account email "
               "and can be deleted from My History.")


# ---------------------------------------------------------------------------
# PAGE: MY HISTORY
# ---------------------------------------------------------------------------
def page_history():
    st.markdown("## 🗂️ My History")
    rows = get_history(user_id)
    if not rows:
        st.info("No saved predictions yet. Run one on the ADR Risk Prediction page.")
        return

    hist_df = pd.DataFrame([
        {
            "Date (UTC)": row["created_at"],
            "Drug": row["drug_name"],
            "Risk level": row["risk_level"],
            "Probability %": round(float(row["probability"]) * 100, 1),
            "Interaction": "Yes" if row["interaction_detected"] else "No",
        }
        for row in rows
    ])
    st.dataframe(hist_df, use_container_width=True, hide_index=True)

    for row in rows:
        label = (
            f"{row['created_at']} — {row['drug_name']} "
            f"({row['risk_level']}, {float(row['probability']) * 100:.1f}%)"
        )
        with st.expander(label):
            inputs = json.loads(row["inputs_json"]) if row.get("inputs_json") else {}
            factors = json.loads(row["factors_json"]) if row.get("factors_json") else []
            st.markdown("**Inputs**")
            st.json(inputs)
            st.markdown("**Contributing factors**")
            if factors:
                for factor in factors:
                    st.markdown(f"- {factor}")
            else:
                st.caption("No strongly weighted contributing factors recorded.")

    st.markdown("---")
    confirm_delete = st.checkbox("Confirm permanent deletion of all my saved predictions")
    if st.button("Delete my history", disabled=not confirm_delete):
        delete_history(user_id)
        st.rerun()


# ---------------------------------------------------------------------------
# ROUTER
# ---------------------------------------------------------------------------
ROUTES = {
    "🏠 Home": page_home,
    "🧠 ADR Risk Prediction": page_predict,
    "💊 Drug Interaction Check": page_interactions,
    "🔍 Explainable AI": page_explainability,
    "📊 Safety Analytics Dashboard": page_dashboard,
    "🗂️ My History": page_history,
    "ℹ️ About & Limitations": page_about,
}
ROUTES[page]()
