"""CHD risk estimator — Streamlit front end for the model trained in chd_prediction_corrected.ipynb."""
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
st.set_page_config(page_title="CHD Risk Estimator", page_icon="🫀", layout="wide")

st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; max-width: 1150px;}
      .risk-number {font-size: 4.2rem; font-weight: 700; line-height: 1; letter-spacing: -0.02em;}
      .risk-label {font-size: .95rem; color: #5b6573; margin-bottom: .35rem;}
      .scale {position: relative; height: 14px; border-radius: 7px; margin: 2.2rem 0 2.6rem 0;
              background: linear-gradient(90deg, #cfe3d6 0%, #f3e3b3 35%, #efb7a8 70%, #c9453b 100%);}
      .tick {position: absolute; top: -8px; width: 2px; height: 30px; background: #1B2430;}
      .tick span {position: absolute; top: 34px; left: 50%; transform: translateX(-50%);
                  font-size: .75rem; white-space: nowrap; color: #1B2430;}
      .tick.up span {top: -22px;}
      .dot {position: absolute; top: -5px; width: 24px; height: 24px; border-radius: 50%;
            background: #fff; border: 5px solid #1B2430; transform: translateX(-50%);}
      .flag {padding: .9rem 1.1rem; border-radius: 8px; margin-top: .5rem; font-size: 1rem;}
      .flag.hi {background: #fbe9e7; border-left: 5px solid #B3261E;}
      .flag.lo {background: #e8f3ec; border-left: 5px solid #2e7d4f;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    return joblib.load(HERE / "chd_model.joblib")


@st.cache_data
def load_comparison():
    return pd.read_csv(HERE / "model_comparison.csv")


try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("`chd_model.joblib` not found. Run the notebook first and place the file next to `app.py`.")
    st.stop()

model = bundle["model"]
stats = bundle["train_stats"]
order = bundle["feature_order"]
has_proba = bundle["score_type"] == "predict_proba"
baseline = bundle["prevalence"]


def score(frame: pd.DataFrame) -> float:
    if has_proba:
        return float(model.predict_proba(frame)[0, 1])
    return float(model.decision_function(frame)[0])


# ----------------------------------------------------------------------------- sidebar: inputs
with st.sidebar:
    st.header("Patient data")
    sex = st.radio("Sex", ["Female", "Male"], horizontal=True)
    age = st.slider("Age (years)", 30, 75, 50)

    st.subheader("Lifestyle")
    smoker = st.checkbox("Current smoker", value=False)
    cigs = st.number_input("Cigarettes per day", 0, 80, 10 if smoker else 0, disabled=not smoker)
    if not smoker:
        cigs = 0

    st.subheader("History")
    bpmeds = st.checkbox("Takes blood-pressure medication")
    stroke = st.checkbox("Previous stroke")
    hyp = st.checkbox("Hypertensive")
    diabetes = st.checkbox("Diabetes")

    st.subheader("Measurements")
    sysbp = st.number_input("Systolic BP (mmHg)", 80.0, 300.0, 125.0, step=1.0)
    diabp = st.number_input("Diastolic BP (mmHg)", 40.0, 160.0, 80.0, step=1.0)
    chol = st.number_input("Total cholesterol (mg/dL)", 100.0, 700.0, 210.0, step=1.0)
    bmi = st.number_input("BMI (kg/m²)", 14.0, 60.0, 25.5, step=0.1)
    hr = st.number_input("Resting heart rate (bpm)", 40.0, 150.0, 75.0, step=1.0)
    glucose = st.number_input("Glucose (mg/dL)", 40.0, 400.0, 85.0, step=1.0)

    st.subheader("Decision rule")
    mode = st.radio("Flag as higher risk using", list(bundle["thresholds"].keys()), index=1,
                    help="The high-sensitivity rule flags more people and misses fewer true cases, at the cost of many more false alarms.")
    threshold = bundle["thresholds"][mode]

patient = pd.DataFrame([{
    "male": int(sex == "Male"), "age": age, "currentSmoker": int(smoker), "cigsPerDay": cigs,
    "BPMeds": int(bpmeds), "prevalentStroke": int(stroke), "prevalentHyp": int(hyp), "diabetes": int(diabetes),
    "totChol": chol, "sysBP": sysbp, "diaBP": diabp, "BMI": bmi, "heartRate": hr, "glucose": glucose,
}])[order]

# ----------------------------------------------------------------------------- header
st.title("10-year coronary heart disease risk estimator")
st.caption("Educational demo built on the Framingham Heart Study dataset. **Not a medical device and not a diagnosis.**")

tab_est, tab_perf, tab_about = st.tabs(["Risk estimate", "Model performance", "About & limits"])

# ----------------------------------------------------------------------------- tab 1
with tab_est:
    warnings = []
    if diabp >= sysbp:
        warnings.append("Diastolic pressure is not lower than systolic. Please re-check the blood pressure values.")
    for col, label in [("age", "age"), ("totChol", "cholesterol"), ("sysBP", "systolic BP"), ("diaBP", "diastolic BP"),
                       ("BMI", "BMI"), ("heartRate", "heart rate"), ("glucose", "glucose"), ("cigsPerDay", "cigarettes/day")]:
        lo, hi = stats[col]["min"], stats[col]["max"]
        if not lo <= float(patient.loc[0, col]) <= hi:
            warnings.append(f"The {label} value is outside the range seen in the training data ({lo:g}–{hi:g}); the estimate is less reliable.")
    for w in warnings:
        st.warning(w)

    s = score(patient)
    if has_proba:
        risk = s
        flagged = risk >= threshold
        c1, c2 = st.columns([1, 1.7], gap="large")
        with c1:
            st.markdown('<div class="risk-label">Estimated 10-year CHD risk</div>'
                        f'<div class="risk-number">{risk * 100:.0f}%</div>', unsafe_allow_html=True)
            st.caption(f"Average in the dataset: {baseline * 100:.0f}%")
        with c2:
            top = max(0.5, min(1.0, np.ceil(max(risk, threshold, baseline) * 10) / 10 + 0.2))

            def pos(v):
                return f"{min(v / top, 1) * 100:.2f}%"

            st.markdown(
                f"""
                <div class="scale">
                  <div class="tick up" style="left:{pos(baseline)}"><span>dataset average {baseline*100:.0f}%</span></div>
                  <div class="tick" style="left:{pos(threshold)}"><span>flag threshold {threshold*100:.0f}%</span></div>
                  <div class="dot" style="left:{pos(risk)}"></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        if flagged:
            st.markdown(f'<div class="flag hi"><b>Above the flag threshold.</b> Under the “{mode}” rule this profile would be '
                        'flagged for a conversation with a clinician about cardiovascular risk factors.</div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="flag lo"><b>Below the flag threshold.</b> Under the “{mode}” rule this profile would not be flagged. '
                        'That is not a guarantee of low risk.</div>', unsafe_allow_html=True)
    else:
        st.metric("Model risk score (higher = higher risk)", f"{s:.2f}")
        st.info("This model does not output probabilities, so no percentage is shown.")

    # ---- what pushes the estimate up or down (linear models only)
    clf = model.named_steps["clf"]
    if hasattr(clf, "coef_"):
        pre = model.named_steps["pre"]
        ref = pd.DataFrame([{c: stats[c]["median"] for c in order}])[order]
        z = pre.transform(patient)[0]
        z_ref = pre.transform(ref)[0]
        names = bundle["num_cols"] + bundle["bin_cols"]
        pretty = {"male": "Sex (male)", "age": "Age", "currentSmoker": "Current smoker", "cigsPerDay": "Cigarettes/day",
                  "BPMeds": "BP medication", "prevalentStroke": "Previous stroke", "prevalentHyp": "Hypertensive",
                  "diabetes": "Diabetes", "totChol": "Cholesterol", "sysBP": "Systolic BP", "diaBP": "Diastolic BP",
                  "BMI": "BMI", "heartRate": "Heart rate", "glucose": "Glucose"}
        contrib = pd.DataFrame({"factor": [pretty[n] for n in names], "effect": clf.coef_[0] * (z - z_ref)})
        contrib["direction"] = np.where(contrib["effect"] >= 0, "raises risk", "lowers risk")
        contrib = contrib[contrib["effect"].abs() > 1e-9]
        st.subheader("What moves this estimate")
        st.caption("Change in the model's log-odds compared with a typical patient of the training data (median values). "
                   "It describes the model, not causes.")
        if contrib.empty:
            st.write("This profile matches the typical patient, so nothing stands out.")
        else:
            chart = (alt.Chart(contrib).mark_bar().encode(
                x=alt.X("effect:Q", title="effect on log-odds"),
                y=alt.Y("factor:N", sort=alt.EncodingSortField("effect", order="descending"), title=None),
                color=alt.Color("direction:N", legend=alt.Legend(title=None, orient="top"),
                                scale=alt.Scale(domain=["raises risk", "lowers risk"], range=["#B3261E", "#2f6f9f"])),
                tooltip=["factor", alt.Tooltip("effect:Q", format="+.2f")],
            ).properties(height=max(120, 28 * len(contrib))))
            st.altair_chart(chart, width="stretch")

# ----------------------------------------------------------------------------- tab 2
with tab_perf:
    m = bundle["metrics"]
    st.subheader(f"Final model: {bundle['model_name']}")
    a, b, c, d = st.columns(4)
    a.metric("Cross-validated ROC-AUC", f"{m['cv_roc_auc']:.3f}")
    b.metric("Test ROC-AUC", f"{m['test']['ROC-AUC']:.3f}",
             help=f"95% bootstrap interval {m['test_roc_auc_ci'][0]:.2f}–{m['test_roc_auc_ci'][1]:.2f}")
    c.metric("Test recall (high-sensitivity rule)", f"{m['test']['recall']:.0%}",
             help=f"95% bootstrap interval {m['test_recall_ci'][0]:.0%}–{m['test_recall_ci'][1]:.0%}")
    d.metric("Test precision (same rule)", f"{m['test']['precision']:.0%}")
    st.write(
        f"AUC 0.5 is a coin flip and 1.0 is perfect. At roughly 0.7 the model ranks a random future-CHD patient above a random "
        f"healthy one about 7 times in 10. With the high-sensitivity rule, about {m['test']['recall']:.0%} of true cases are caught, "
        f"but only about {m['test']['precision']:.0%} of flagged people actually develop CHD, because the disease is relatively rare "
        f"({baseline:.0%} in this data)."
    )
    st.subheader("All models compared")
    comp = load_comparison()
    st.dataframe(comp.rename(columns={"model": "Model"}), hide_index=True, width="stretch")
    st.caption("All models share the same preprocessing pipeline, the same cross-validation folds and the same tuning metric (ROC-AUC). "
               "Differences below ≈0.03 AUC are within noise for a dataset of this size.")

# ----------------------------------------------------------------------------- tab 3
with tab_about:
    st.markdown(
        """
**What this is.** A logistic-regression model trained on ~4,200 participants of the Framingham Heart Study with 14 routine clinical variables,
predicting whether coronary heart disease occurred within 10 years.

**What it is not.** It is not validated for clinical use, was trained on one historical, mostly white US cohort, and ignores factors such as
family history, diet, activity, HDL/LDL split or medication details. Do not use it to make medical decisions.

**How it was built (and what was fixed from the first draft).**
imputation and scaling happen inside a pipeline fitted on training data only (no leakage), splits are stratified, all models are tuned
on ROC-AUC with identical folds, and the decision threshold is chosen separately on out-of-fold training predictions.

**Reading the two decision rules.** The *high-sensitivity* rule maximises F2 (recall counts twice as much as precision); the *balanced* rule maximises F1.
The estimated percentage is the same under both, only the cut-off for flagging changes.

**Units.** Cholesterol and glucose in mg/dL, blood pressure in mmHg, BMI in kg/m².
        """
    )
