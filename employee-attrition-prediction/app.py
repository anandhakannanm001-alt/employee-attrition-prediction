"""Streamlit app for employee attrition prediction (employee_data.csv)."""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from predict import load_model, predict_attrition
from preprocessing import DATA_PATH, CATEGORICAL_FEATURES, NUMERIC_FEATURES

st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="👥",
    layout="wide",
)

st.title("Employee Attrition Predictor")
st.caption(f"HR data: `{DATA_PATH.name}` · Logistic regression · Target: **Attrition** (Yes/No)")

try:
    model = load_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.code("python src/train_model.py", language="powershell")
    st.stop()

df = pd.read_csv(DATA_PATH)
attrition_rate = (df["Attrition"] == "Yes").mean()


def to_python(val):
    """Convert numpy/pandas scalars to native Python types for Streamlit widgets."""
    if hasattr(val, "item"):
        return val.item()
    return val


def row_to_inputs(row: pd.Series) -> dict:
    drop = {"Attrition", "EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"}
    return {k: to_python(row[k]) for k in row.index if k not in drop}


def safe_index(options: list, value) -> int:
    value = to_python(value)
    try:
        return options.index(value)
    except ValueError:
        return 0


@st.cache_data
def sample_employees(n: int = 8) -> pd.DataFrame:
    return df.sample(n, random_state=42).reset_index(drop=True)


samples = sample_employees()
labels = [
    f"{r['JobRole']} | {r['Department']} | Age {int(r['Age'])} | Attrition: {r['Attrition']}"
    for _, r in samples.iterrows()
]

with st.sidebar:
    st.header("Employee profile")
    st.caption("All fields come from `employee_data.csv`")

    use_sample = st.toggle("Use employee from dataset", value=True)
    if use_sample:
        choice = st.selectbox("Select employee", range(len(labels)), format_func=lambda i: labels[i], key="employee_choice")
        defaults = row_to_inputs(samples.iloc[choice])
        actual = str(samples.iloc[choice]["Attrition"])
        st.markdown(f"**Actual attrition in data:** `{actual}`")
    else:
        choice = 0
        defaults = row_to_inputs(df.iloc[0])
        actual = None

    # Unique key per selected employee so widgets reset when selection changes
    sk = f"e{choice}"

    inputs = {}
    with st.expander("Demographics", expanded=True):
        inputs["Age"] = st.slider("Age", 18, 60, int(defaults["Age"]), key=f"{sk}_Age")
        inputs["Gender"] = st.selectbox(
            "Gender", ["Male", "Female"], index=safe_index(["Male", "Female"], defaults["Gender"]), key=f"{sk}_Gender"
        )
        inputs["MaritalStatus"] = st.selectbox(
            "MaritalStatus",
            ["Single", "Married", "Divorced"],
            index=safe_index(["Single", "Married", "Divorced"], defaults["MaritalStatus"]),
            key=f"{sk}_MaritalStatus",
        )
        edu_fields = sorted(df["EducationField"].unique().tolist())
        inputs["EducationField"] = st.selectbox(
            "EducationField", edu_fields, index=safe_index(edu_fields, defaults["EducationField"]), key=f"{sk}_EducationField"
        )
        dist_max = int(df["DistanceFromHome"].max())
        inputs["DistanceFromHome"] = st.slider(
            "DistanceFromHome", 1, dist_max, int(defaults["DistanceFromHome"]), key=f"{sk}_DistanceFromHome"
        )

    with st.expander("Job details", expanded=True):
        depts = sorted(df["Department"].unique().tolist())
        inputs["Department"] = st.selectbox(
            "Department", depts, index=safe_index(depts, defaults["Department"]), key=f"{sk}_Department"
        )
        roles = sorted(df["JobRole"].unique().tolist())
        inputs["JobRole"] = st.selectbox(
            "JobRole", roles, index=safe_index(roles, defaults["JobRole"]), key=f"{sk}_JobRole"
        )
        inputs["JobLevel"] = st.selectbox(
            "JobLevel", [1, 2, 3, 4, 5], index=safe_index([1, 2, 3, 4, 5], defaults["JobLevel"]), key=f"{sk}_JobLevel"
        )
        inputs["OverTime"] = st.selectbox(
            "OverTime", ["No", "Yes"], index=safe_index(["No", "Yes"], defaults["OverTime"]), key=f"{sk}_OverTime"
        )
        travel = sorted(df["BusinessTravel"].unique().tolist())
        inputs["BusinessTravel"] = st.selectbox(
            "BusinessTravel", travel, index=safe_index(travel, defaults["BusinessTravel"]), key=f"{sk}_BusinessTravel"
        )
        yac_max = int(df["YearsAtCompany"].max())
        inputs["YearsAtCompany"] = st.slider(
            "YearsAtCompany", 0, yac_max, int(defaults["YearsAtCompany"]), key=f"{sk}_YearsAtCompany"
        )
        ycr_max = int(df["YearsInCurrentRole"].max())
        inputs["YearsInCurrentRole"] = st.slider(
            "YearsInCurrentRole", 0, ycr_max, int(defaults["YearsInCurrentRole"]), key=f"{sk}_YearsInCurrentRole"
        )
        twy_max = int(df["TotalWorkingYears"].max())
        inputs["TotalWorkingYears"] = st.slider(
            "TotalWorkingYears", 0, twy_max, int(defaults["TotalWorkingYears"]), key=f"{sk}_TotalWorkingYears"
        )

    with st.expander("Compensation & satisfaction", expanded=False):
        inputs["MonthlyIncome"] = st.number_input(
            "MonthlyIncome", 1000, 20000, int(defaults["MonthlyIncome"]), step=100, key=f"{sk}_MonthlyIncome"
        )
        hike_max = int(df["PercentSalaryHike"].max())
        inputs["PercentSalaryHike"] = st.slider(
            "PercentSalaryHike", 0, hike_max, int(defaults["PercentSalaryHike"]), key=f"{sk}_PercentSalaryHike"
        )
        for field in ("JobSatisfaction", "EnvironmentSatisfaction", "WorkLifeBalance", "RelationshipSatisfaction"):
            inputs[field] = st.selectbox(
                field, [1, 2, 3, 4], index=safe_index([1, 2, 3, 4], defaults[field]), key=f"{sk}_{field}"
            )

    remaining = [c for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES if c not in inputs]
    with st.expander("Other HR fields", expanded=False):
        for col in remaining:
            if col in CATEGORICAL_FEATURES:
                options = sorted(df[col].dropna().unique().tolist())
                inputs[col] = st.selectbox(col, options, index=safe_index(options, defaults[col]), key=f"{sk}_{col}")
            elif col in ("JobInvolvement", "PerformanceRating", "StockOptionLevel"):
                inputs[col] = st.selectbox(
                    col, [1, 2, 3, 4], index=safe_index([1, 2, 3, 4], defaults[col]), key=f"{sk}_{col}"
                )
            elif col == "Education":
                inputs[col] = st.selectbox(
                    col, [1, 2, 3, 4, 5], index=safe_index([1, 2, 3, 4, 5], defaults[col]), key=f"{sk}_{col}"
                )
            else:
                inputs[col] = st.number_input(col, value=int(defaults[col]), key=f"{sk}_{col}")

    predict_btn = st.button("Predict employee attrition", type="primary", use_container_width=True)

tab_predict, tab_data, tab_about = st.tabs(["Attrition prediction", "Employee dataset", "Model info"])

with tab_predict:
    col_stats1, col_stats2, col_stats3 = st.columns(3)
    col_stats1.metric("Employees in dataset", len(df))
    col_stats2.metric("Attrition rate", f"{attrition_rate:.1%}")
    col_stats3.metric("Features used", len(NUMERIC_FEATURES) + len(CATEGORICAL_FEATURES))

    if predict_btn or use_sample:
        try:
            result = predict_attrition(inputs, model=model)

            st.subheader("Prediction result")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Will leave?", "Yes" if result["will_leave"] else "No")
            c2.metric("Attrition probability", f"{result['attrition_probability']:.1%}")
            c3.metric("Retention probability", f"{result['retention_probability']:.1%}")
            c4.metric("Risk level", result["risk_level"])

            st.progress(float(result["attrition_probability"]))

            if actual is not None:
                predicted = "Yes" if result["will_leave"] else "No"
                if predicted == actual:
                    st.success(f"Model prediction matches actual attrition in data ({actual}).")
                else:
                    st.warning(f"Model prediction differs from actual record (actual: **{actual}**).")

            if result["will_leave"]:
                st.error("This employee profile has **high attrition risk**.")
            else:
                st.success("This employee profile has **low attrition risk**.")
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            with st.expander("Debug: current inputs"):
                st.json(inputs)
    else:
        st.info("Fill in the sidebar and click **Predict employee attrition**.")

with tab_data:
    st.subheader("Preview: employee_data.csv")
    st.dataframe(df.head(20), use_container_width=True)
    st.bar_chart(df["Attrition"].value_counts())

with tab_about:
    st.markdown(
        """
        ### Employee Attrition Prediction Project

        - **Dataset file:** `data/employee_data.csv`
        - **Model:** Logistic Regression
        - **Target column:** `Attrition` (`Yes` = left, `No` = stayed)

        **Retrain model:**
        ```
        python src/train_model.py
        ```
        """
    )
