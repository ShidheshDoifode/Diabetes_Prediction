from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------------------------
# Page configuration
# -------------------------------------------------------------------
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "diabetes_knn_dataset.csv"
MODEL_PATH = BASE_DIR / "knn_pipeline.joblib"

FEATURES = [
    "age",
    "bmi",
    "glucose",
    "blood_pressure",
    "insulin",
    "cholesterol",
    "family_history",
    "physical_activity_hrs_week",
]
TARGET = "diabetes"

FEATURE_LABELS = {
    "age": "Age (years)",
    "bmi": "Body Mass Index (BMI)",
    "glucose": "Glucose level",
    "blood_pressure": "Blood pressure",
    "insulin": "Insulin level",
    "cholesterol": "Cholesterol level",
    "family_history": "Family history of diabetes",
    "physical_activity_hrs_week": "Physical activity (hours/week)",
}


# -------------------------------------------------------------------
# Styling
# -------------------------------------------------------------------
st.markdown(
    """
    <style>
      @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
      html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
      .stApp { background: #f5f7fb; }
      [data-testid="stSidebar"] { background: #101b35; }
      [data-testid="stSidebar"] * { color: #edf2ff !important; }
      .hero {
        padding: 2rem 2.2rem; border-radius: 22px; color: white;
        background: linear-gradient(115deg, #13264b 0%, #2456a6 58%, #3a8cba 100%);
        margin-bottom: 1.25rem; box-shadow: 0 12px 30px rgba(27,61,111,.16);
      }
      .hero h1 { font-family: 'Manrope', sans-serif; font-size: 2.15rem; margin: 0; color: white; }
      .hero p { color: #dceaff; margin: .55rem 0 0 0; font-size: 1rem; }
      .eyebrow { letter-spacing: 2px; text-transform: uppercase; font-size: .72rem; font-weight: 700; color: #b9d9ff; }
      .metric-card {
        background: white; border: 1px solid #e8edf5; border-radius: 16px;
        padding: 1rem 1.15rem; box-shadow: 0 5px 18px rgba(24,45,82,.045);
      }
      .metric-label { color: #64748b; font-size: .82rem; font-weight: 600; }
      .metric-value { color: #152747; font-family: 'Manrope', sans-serif; font-size: 1.65rem; font-weight: 800; margin-top: .2rem; }
      .section-title { color: #172b4d; font-family: 'Manrope', sans-serif; font-size: 1.25rem; font-weight: 800; margin: .35rem 0 .75rem; }
      .result {
        padding: 1.25rem 1.4rem; border-radius: 16px; margin: .7rem 0 1rem;
        border: 1px solid transparent;
      }
      .result-low { background: #eaf8f1; border-color: #bce8d0; color: #145c3b; }
      .result-high { background: #fff1ef; border-color: #ffd0ca; color: #9d3027; }
      .result h3 { margin: 0 0 .25rem; }
      div.stButton > button {
        border: 0; border-radius: 10px; padding: .65rem 1.2rem;
        background: linear-gradient(90deg,#2456a6,#327fc0); color: white; font-weight: 700;
      }
      div.stButton > button:hover { color: white; border: 0; filter: brightness(1.08); }
      .small-note { color: #64748b; font-size: .82rem; }
      .footer { color: #8190a6; text-align: center; font-size: .8rem; padding: 1.5rem 0 .5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


# -------------------------------------------------------------------
# Load data and build a reproducible preprocessing + KNN pipeline.
# The notebook scales features before KNN. The uploaded joblib file
# contains only the classifier, not the fitted scaler, so we rebuild
# and save the complete pipeline here.
# -------------------------------------------------------------------
@st.cache_data
def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "diabetes_knn_dataset.csv was not found. Place it in the same folder as app.py."
        )
    data = pd.read_csv(DATA_PATH)
    missing = [col for col in FEATURES + [TARGET] if col not in data.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    data = data[FEATURES + [TARGET]].dropna().copy()
    data[TARGET] = data[TARGET].astype(int)
    return data


@st.cache_resource
def load_pipeline():
    data = load_data()
    X = data[FEATURES]
    y = data[TARGET]

    # Keep the uploaded classifier's K value (13), if it can be read.
    n_neighbors = 13
    try:
        old_model = joblib.load(BASE_DIR / "knn_model.joblib")
        n_neighbors = int(getattr(old_model, "n_neighbors", n_neighbors))
    except Exception:
        pass

    n_neighbors = min(n_neighbors, len(data))
    pipeline = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("knn", KNeighborsClassifier(n_neighbors=n_neighbors)),
        ]
    )
    pipeline.fit(X, y)
    joblib.dump(pipeline, MODEL_PATH)
    return pipeline, n_neighbors


try:
    data = load_data()
    model, k_value = load_pipeline()
except Exception as exc:
    st.error(f"Unable to start the application: {exc}")
    st.info("Check that the CSV dataset and app.py are in the same project folder.")
    st.stop()


# -------------------------------------------------------------------
# Sidebar
# -------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🩺 Diabetes AI")
    st.caption("K-Nearest Neighbors prediction system")
    st.markdown("---")
    st.markdown("### 📌 Navigation")
    page = st.radio(
        "Choose a section",
        ["🏠 Overview", "🔍 Make a Prediction", "📊 Dataset Explorer", "ℹ️ About the Model"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("### Model details")
    st.write(f"**Algorithm:** KNN")
    st.write(f"**Neighbors (K):** {k_value}")
    st.write("**Preprocessing:** StandardScaler")
    st.write(f"**Dataset rows:** {len(data):,}")
    st.caption("Educational demonstration — not a medical diagnosis.")


# -------------------------------------------------------------------
# Header
# -------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Machine learning · Classification</div>
      <h1>Diabetes Risk Predictor</h1>
      <p>Explore your dataset and try a K-Nearest Neighbors model in an interactive experience.</p>
    </div>
    """,
    unsafe_allow_html=True,
)


def metric_card(label, value, note=""):
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="small-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


# -------------------------------------------------------------------
# Overview
# -------------------------------------------------------------------
if page == "🏠 Overview":
    st.markdown('<div class="section-title">📍 Project at a glance</div>', unsafe_allow_html=True)
    total = len(data)
    positive = int((data[TARGET] == 1).sum())
    negative = int((data[TARGET] == 0).sum())
    prevalence = positive / total * 100 if total else 0

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("Total records", f"{total:,}", "Rows in the dataset")
    with c2:
        metric_card("Input features", f"{len(FEATURES)}", "Predictor variables")
    with c3:
        metric_card("Class 1 records", f"{positive:,}", "Target value = 1")
    with c4:
        metric_card("Class 1 share", f"{prevalence:.1f}%", "Share of records")

    st.write("")
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown('<div class="section-title">📊 Target distribution</div>', unsafe_allow_html=True)
        chart_data = data[TARGET].value_counts().sort_index()
        chart_data.index = ["No diabetes (0)" if i == 0 else "Diabetes (1)" for i in chart_data.index]
        st.bar_chart(chart_data, color="#3478b8")
    with right:
        st.markdown('<div class="section-title">🧠 How the prediction works</div>', unsafe_allow_html=True)
        st.markdown(
            """
            1. Enter the eight health-related input values.
            2. The app standardizes the values using `StandardScaler`.
            3. KNN compares the new record with nearby training records.
            4. The majority class among the nearest neighbors becomes the prediction.
            """
        )
        st.info("KNN is a distance-based algorithm, so feature scaling is important.")

    st.markdown('<div class="section-title">🧾 Dataset preview</div>', unsafe_allow_html=True)
    st.dataframe(data.head(8), use_container_width=True, hide_index=True)


# -------------------------------------------------------------------
# Prediction
# -------------------------------------------------------------------
elif page == "🔍 Make a Prediction":
    st.markdown('<div class="section-title">Enter the input details</div>', unsafe_allow_html=True)
    st.write("Fill in the fields below, then select **Predict**.")

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            age = st.number_input("Age (years)", min_value=1, max_value=120, value=35, step=1)
            bmi = st.number_input("BMI", min_value=10.0, max_value=80.0, value=25.0, step=0.1)
            glucose = st.number_input("Glucose level", min_value=20, max_value=500, value=100, step=1)
            blood_pressure = st.number_input("Blood pressure", min_value=20, max_value=250, value=75, step=1)
        with col2:
            insulin = st.number_input("Insulin level", min_value=0, max_value=1000, value=80, step=1)
            cholesterol = st.number_input("Cholesterol level", min_value=50, max_value=500, value=180, step=1)
            family_history = st.selectbox(
                "Family history of diabetes",
                options=[0, 1],
                format_func=lambda x: "No (0)" if x == 0 else "Yes (1)",
            )
            activity = st.number_input(
                "Physical activity (hours/week)",
                min_value=0.0,
                max_value=40.0,
                value=3.0,
                step=0.5,
            )

        submitted = st.form_submit_button("✨ Predict diabetes class", use_container_width=True)

    if submitted:
        input_df = pd.DataFrame(
            [[age, bmi, glucose, blood_pressure, insulin, cholesterol, family_history, activity]],
            columns=FEATURES,
        )
        prediction = int(model.predict(input_df)[0])
        probability = None
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            class_index = list(model.classes_).index(1) if 1 in model.classes_ else None
            if class_index is not None:
                probability = float(probabilities[class_index]) * 100

        if prediction == 1:
            st.markdown(
                '<div class="result result-high"><h3>⚠️ Model prediction: Class 1</h3>'
                '<div>The model classified this input in the diabetes (1) category.</div></div>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="result result-low"><h3>✅ Model prediction: Class 0</h3>'
                '<div>The model classified this input in the non-diabetes (0) category.</div></div>',
                unsafe_allow_html=True,
            )

        if probability is not None:
            st.metric("Model-estimated probability for class 1", f"{probability:.1f}%")
            st.progress(int(round(probability)))
        st.caption(
            "This is a machine-learning classification output, not a personal medical risk score. "
            "It must not be used to diagnose, treat, or rule out diabetes."
        )
        with st.expander("View submitted input values"):
            st.dataframe(input_df, use_container_width=True, hide_index=True)


# -------------------------------------------------------------------
# Dataset explorer
# -------------------------------------------------------------------
elif page == "📊 Dataset Explorer":
    st.markdown('<div class="section-title">Explore the diabetes dataset</div>', unsafe_allow_html=True)
    st.write(f"The dataset contains **{len(data):,} rows** and **{len(FEATURES)} input features**, plus the target column.")
    selected = st.selectbox("Choose a feature to explore", FEATURES)
    a, b = st.columns(2)
    with a:
        st.markdown("**Summary statistics**")
        st.dataframe(data[[selected]].describe().T, use_container_width=True)
    with b:
        st.markdown("**Distribution**")
        st.bar_chart(data[selected].value_counts().sort_index().head(30), color="#3478b8")
    st.markdown("**Complete dataset preview**")
    st.dataframe(data, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download dataset as CSV",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="diabetes_knn_dataset.csv",
        mime="text/csv",
    )


# -------------------------------------------------------------------
# Model information
# -------------------------------------------------------------------
else:
    st.markdown('<div class="section-title">About the KNN model</div>', unsafe_allow_html=True)
    st.markdown(
        """
        **K-Nearest Neighbors (KNN)** is a supervised machine-learning algorithm used for
        classification and regression. For classification, it finds the nearest examples
        to a new observation and predicts the majority class among those neighbors.

        **Why scaling?** KNN relies on distances. Features with larger numeric ranges can
        dominate distance calculations, so this app applies `StandardScaler` before KNN.

        **Target column:** `diabetes` (0 or 1).
        """
    )
    st.markdown("**Input features used by the model**")
    st.dataframe(
        pd.DataFrame(
            {
                "Feature": FEATURES,
                "Meaning": [
                    "Age in years",
                    "Body Mass Index",
                    "Glucose measurement",
                    "Blood pressure measurement",
                    "Insulin measurement",
                    "Cholesterol measurement",
                    "Family history indicator (0/1)",
                    "Physical activity hours per week",
                ],
            }
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.warning(
        "The notebook's training/test split and printed accuracy are not reproduced as a "
        "test score here. This app refits a complete StandardScaler + KNN pipeline on the "
        "available dataset so that preprocessing and prediction stay consistent."
    )

st.markdown(
    '<div class="footer">Built with Streamlit · Scikit-learn · Pandas &nbsp;|&nbsp; '
    'For learning and demonstration only</div>',
    unsafe_allow_html=True,
)
