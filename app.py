"""Screening questionnaire and model report.

Start with:  streamlit run app.py
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from screening.predict import Screener
from screening.schema import INPUTS

st.set_page_config(page_title="Diabetes risk screening", layout="wide")
ARTIFACTS = Path(os.environ.get("SCREENING_ARTIFACTS", "artifacts"))
DISCLAIMER = (
    "Study project, not a medical device. It cannot tell you whether you have diabetes. "
    "If you are worried about your health, speak to a qualified clinician."
)


@st.cache_resource
def load(path: str, modified: float) -> Screener:
    # The model file was created locally by `screening train`.
    return Screener(path)


st.title("Diabetes risk screening")
st.warning(DISCLAIMER)

model_file = ARTIFACTS / "model.joblib"
if not model_file.exists():
    st.info("No model yet. Run `screening train --synthetic 5000 --quick` for a demonstration, "
            "or `screening download` followed by `screening train`.")
    st.stop()
screener = load(str(model_file), model_file.stat().st_mtime)
if "Generated" in screener.info["source"]:
    st.error("This model was trained on generated data. Its numbers mean nothing about people.")

questions, performance = st.tabs(["Questionnaire", "Model performance"])

with questions:
    defaults = {"Age": 7, "BMI": 26, "GenHlth": 3, "CholCheck": 1, "PhysActivity": 1,
                "Fruits": 1, "Veggies": 1}
    with st.form("screening"):
        columns = st.columns(2)
        answers = {}
        for position, (name, variable) in enumerate(INPUTS.items()):
            column = columns[position % 2]
            default = defaults.get(name, variable.low)
            if variable.labels:
                options = list(range(variable.low, variable.high + 1))
                answers[name] = column.selectbox(
                    variable.question, options, index=options.index(default),
                    format_func=lambda v, variable=variable: variable.labels[v - variable.low],
                    key=name)
            else:
                answers[name] = column.number_input(
                    variable.question, variable.low, variable.high, default, step=1, key=name)
        submitted = st.form_submit_button("Estimate")

    if submitted:
        result = screener.score(pd.DataFrame([answers])).iloc[0]
        left, right = st.columns(2)
        left.metric("Estimated probability", f"{result['probability']:.0%}")
        right.metric("Screening threshold", f"{screener.threshold:.0%}")
        if result["refer_for_test"]:
            st.info("Above the screening threshold: in this study design, a blood test would "
                    "be suggested. Most people above the threshold do not have diabetes.")
        else:
            st.info("Below the screening threshold. This does not rule diabetes out.")
        factors = screener.explain(answers)
        if not factors.empty:
            st.subheader("What raises this estimate")
            st.caption("Difference in the model's estimate if only that answer were "
                       "healthier. It describes the model, not cause and effect.")
            factors["estimate_difference"] = (factors["estimate_difference"] * 100).round(1)
            st.dataframe(factors.rename(columns={
                "factor": "Answer", "estimate_difference": "Percentage points"}),
                hide_index=True)
        st.caption("Answers are not saved.")

with performance:
    test = screener.info["test"]
    columns = st.columns(4)
    columns[0].metric("ROC-AUC", f"{test['roc_auc']:.3f}")
    columns[1].metric("Sensitivity", f"{test['sensitivity']:.0%}")
    columns[2].metric("Specificity", f"{test['specificity']:.0%}")
    columns[3].metric("Precision (PPV)", f"{test['ppv']:.0%}")
    st.caption(f"{screener.info['source']}. Test set of {test['rows']:,} responses.")
    for name in ("curves", "calibration", "importance", "fairness"):
        picture = ARTIFACTS / "figures" / f"{name}.png"
        if picture.exists():
            st.image(str(picture))
    table = ARTIFACTS / "fairness.csv"
    if table.exists():
        st.subheader("Fairness audit")
        st.dataframe(pd.read_csv(table), hide_index=True)
