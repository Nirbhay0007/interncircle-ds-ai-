from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered",
)

MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"
FEATURE_ORDER = ["pclass", "sex", "age", "fare"]


@st.cache_resource
def load_model(path: Path):
    """Load and cache the trained Scikit-Learn classifier."""
    if not path.exists():
        raise FileNotFoundError(f"Model file not found at {path}")
    return joblib.load(path)


st.title("Titanic Survival Predictor")
st.write(
    "Interactive machine learning web app powered by a Scikit-Learn "
    "`DecisionTreeClassifier` trained in Project 04."
)

try:
    model = load_model(MODEL_PATH)
except FileNotFoundError as exc:
    st.error(
        f"Could not load the trained model (`{exc}`). "
        "Please run Project 04 (`ml_pipeline.ipynb`) to generate `model.joblib`."
    )
    st.stop()
except Exception as exc:
    st.error(f"Unexpected error loading model: {exc}")
    st.stop()

st.subheader("Passenger Details")
col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Ticket Class (pclass)",
        options=[1, 2, 3],
        index=0,
        format_func=lambda c: {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}[c],
    )
    sex_label = st.radio("Gender (sex)", options=["Female", "Male"], horizontal=True)

with col2:
    age = st.slider("Age (years)", min_value=1, max_value=80, value=28, step=1)
    fare = st.slider("Ticket Fare (USD)", min_value=0.0, max_value=520.0, value=32.0, step=1.0)

sex_encoded = 1 if sex_label == "Female" else 0

if st.button("Predict Survival", type="primary", use_container_width=True):
    try:
        if age <= 0 or fare < 0:
            st.warning("Please enter valid non-negative values for age and fare.")
            st.stop()

        input_df = pd.DataFrame(
            [[pclass, sex_encoded, float(age), float(fare)]],
            columns=FEATURE_ORDER,
        )
        pred_class = int(model.predict(input_df)[0])
        proba = model.predict_proba(input_df)[0]
        survival_prob = float(proba[1]) * 100.0

        st.divider()
        res_col1, res_col2 = st.columns(2)
        with res_col1:
            st.metric(
                label="Predicted Outcome",
                value="Survived" if pred_class == 1 else "Did Not Survive",
            )
        with res_col2:
            st.metric(
                label="Estimated Survival Chance",
                value=f"{survival_prob:.1f}%",
            )

        st.progress(min(max(int(round(survival_prob)), 0), 100))
        st.caption(
            "Educational demo only: predictions are based on historical 1912 Titanic "
            "passenger records and a shallow Decision Tree trained on pclass, sex, age, and fare."
        )
    except Exception as exc:
        st.error(f"Prediction failed due to invalid input: {exc}")
