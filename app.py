import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Perceptron, LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.metrics import (
    accuracy_score, f1_score, ConfusionMatrixDisplay,
    classification_report
)

st.set_page_config(
    page_title="Student Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.stApp { background: #f4f7fc; color: #17243b; }
[data-testid="stHeader"] { background: rgba(244,247,252,.92); }
[data-testid="stSidebar"] { background: #10213d; }
[data-testid="stSidebar"] * { color: #eef4ff !important; }
.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1450px; }
.hero {
 background: linear-gradient(120deg,#10213d 0%,#1d4778 100%);
 padding: 28px 32px; border-radius: 18px; color: white;
 margin-bottom: 24px; box-shadow: 0 8px 24px rgba(16,33,61,.12);
}
.hero h1 { color:white; font-size:2rem; margin:0 0 8px 0; font-weight:700; }
.hero p { color:#dce8f8; margin:0; font-size:1rem; }
.eyebrow { color:#a9c9f2; text-transform:uppercase; letter-spacing:1.6px;
 font-size:.72rem; font-weight:700; margin-bottom:9px; }
.metric-card { background:white; border:1px solid #e4eaf3; border-radius:14px;
 padding:18px 20px; min-height:120px; box-shadow:0 3px 12px rgba(25,48,80,.04); }
.metric-label { color:#718096; font-size:.83rem; font-weight:600; margin-bottom:9px; }
.metric-value { color:#142b4d; font-size:1.75rem; font-weight:700; line-height:1.2; }
.metric-note { color:#718096; font-size:.76rem; margin-top:6px; }
.section-heading { color:#142b4d; font-size:1.25rem; font-weight:700; margin:12px 0 5px; }
.muted { color:#718096; font-size:.9rem; }
.result-card { background:white; border:1px solid #e4eaf3; border-radius:13px;
 padding:16px; text-align:center; box-shadow:0 3px 12px rgba(25,48,80,.04); }
.result-model { color:#65758b; font-size:.82rem; font-weight:600; min-height:38px; }
.result-label { color:#142b4d; font-size:1.35rem; font-weight:700; margin-top:7px; }
div[data-testid="stDataFrame"] { border:1px solid #e4eaf3; border-radius:10px; overflow:hidden; }
div.stButton > button[kind="primary"] { background:#1c5da8; border:none;
 border-radius:9px; padding:.65rem 1.3rem; font-weight:600; }
div.stButton > button[kind="primary"]:hover { background:#15477f; border:none; }
div[data-testid="stDownloadButton"] button { border-radius:8px; border-color:#cbd8e8; color:#174a80; }
.footer { color:#8492a6; font-size:.78rem; text-align:center; padding:25px 0 5px; }
</style>
""", unsafe_allow_html=True)

DATA_FILE = Path(__file__).resolve().parent / "AI-Data.csv"

@st.cache_resource
def train_models():
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"AI-Data.csv was not found beside app.py: {DATA_FILE}")

    data = pd.read_csv(DATA_FILE)
    required = ["Class", "StudentAbsenceDays", "raisedhands", "VisITedResources", "Discussion"]
    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError("Missing required dataset columns: " + ", ".join(missing))

    data["Class"] = data["Class"].map({"H": 0, "L": 1, "M": 2})
    data["StudentAbsenceDays"] = data["StudentAbsenceDays"].map(
        {"Above-7": 0, "Under-7": 1}
    )

    features = ["raisedhands", "VisITedResources", "Discussion", "StudentAbsenceDays"]
    data = data.dropna(subset=features + ["Class"]).copy()
    X = data[features].astype(float)
    y = data["Class"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    models = {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=3, min_samples_leaf=2, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=5, min_samples_leaf=1, random_state=42
        ),
        "Perceptron": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            Perceptron(
                alpha=0.0001, class_weight="balanced", eta0=0.1,
                max_iter=1000, penalty="l2", random_state=42
            )
        ),        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(C=100, max_iter=3000, random_state=42)
        ),
        "Neural Network": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(32,), alpha=0.001,
                learning_rate_init=0.0005, solver="adam",
                max_iter=3000, random_state=42
            )
        )
    }

    results, predictions_by_model = [], {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        predictions_by_model[name] = predictions
        results.append({
            "Model": name,
            "Accuracy (%)": round(accuracy_score(y_test, predictions) * 100, 2),
            "Weighted F1": round(f1_score(y_test, predictions, average="weighted"), 3),
            "Macro F1": round(f1_score(y_test, predictions, average="macro"), 3)
        })

    return data, models, X_test, y_test, results, features, predictions_by_model

try:
    data, models, X_test, y_test, results, features, predictions_by_model = train_models()
except Exception as error:
    st.error(f"Unable to load the project: {error}")
    st.info("Keep app.py and AI-Data.csv in the same folder and check the CSV column names.")
    st.stop()

comparison = pd.DataFrame(results)
best_model = comparison.loc[comparison["Accuracy (%)"].idxmax()]
class_labels = {0: "High", 1: "Low", 2: "Medium"}
display_labels = ["High", "Low", "Medium"]

def metric_card(label, value, note=""):
    st.markdown(f"""
    <div class="metric-card">
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}</div>
      <div class="metric-note">{note}</div>
    </div>""", unsafe_allow_html=True)

def page_header(title, description):
    st.markdown(f"""
    <div class="hero">
      <div class="eyebrow">STUDENT PERFORMANCE ANALYTICS</div>
      <h1>{title}</h1><p>{description}</p>
    </div>""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("## 🎓 Student Analytics")
    st.caption("Machine Learning Project")
    st.divider()
    page = st.radio("NAVIGATION", [
        "Overview", "Predict Performance", "Model Analysis", "Dataset Explorer"
    ])
    st.divider()
    st.markdown("**Project information**")
    st.caption("Five classification algorithms")
    st.caption("Three performance categories")
    st.caption("Four student activity features")
    st.divider()
    st.caption("Student Performance Prediction")

if page == "Overview":
    page_header("Student Performance Dashboard",
                "Explore model performance and understand student learning patterns.")

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("STUDENTS IN DATASET", f"{len(data):,}", "Usable records")
    with c2: metric_card("MODELS EVALUATED", str(len(models)), "Classification algorithms")
    with c3: metric_card("BEST TEST ACCURACY", f"{best_model['Accuracy (%)']:.2f}%", "Current best model")
    with c4: metric_card("PERFORMANCE CLASSES", str(data["Class"].nunique()), "High, Low and Medium")

    st.markdown('<div class="section-heading">Model performance comparison</div>', unsafe_allow_html=True)
    st.markdown('<div class="muted">All five algorithms are evaluated on the same test split.</div>', unsafe_allow_html=True)
    left, right = st.columns([1.5, 1])
    with left:
        st.bar_chart(comparison.set_index("Model")[["Accuracy (%)"]], height=320, color="#2d75bd")
    with right:
        st.markdown("**Evaluation summary**")
        st.dataframe(comparison.sort_values("Accuracy (%)", ascending=False),
                     use_container_width=True, hide_index=True)
        st.success(f"{best_model['Model']} has the highest test accuracy ({best_model['Accuracy (%)']:.2f}%).")

    st.markdown('<div class="section-heading">Student performance distribution</div>', unsafe_allow_html=True)
    counts = data["Class"].map(class_labels).value_counts().reindex(
        ["High", "Medium", "Low"], fill_value=0
    )
    col_a, col_b = st.columns([1, 1])
    with col_a:
        st.bar_chart(counts, height=260, color="#5b9bd5")
    with col_b:
        st.markdown("**About this project**")
        st.write("This project estimates a student performance category from activity information. It compares five machine learning classifiers on a held-out test set.")
        st.write("**Input features:** raised hands, learning resource visits, discussion participation and absence category.")
    st.caption("Test accuracy is not a guarantee of performance on every new student.")

elif page == "Predict Performance":
    page_header("Predict Student Performance",
                "Enter student activity details to compare predictions from all five models.")
    st.markdown('<div class="section-heading">Student activity details</div>', unsafe_allow_html=True)
    st.markdown('<div class="muted">Use values between 0 and 100 for activity features.</div>', unsafe_allow_html=True)

    with st.form("prediction_form"):
        col1, col2 = st.columns(2)
        with col1:
            raised = st.slider("Number of times hands raised", 0, 100, 70)
            resources = st.slider("Learning resource visits", 0, 100, 70)
        with col2:
            discussion = st.slider("Discussion participations", 0, 100, 50)
            absence = st.selectbox("Absence category", ["Under-7", "Above-7"])
        submitted = st.form_submit_button("✨  Predict Performance", type="primary", use_container_width=True)

    if submitted:
        absence_value = 1 if absence == "Under-7" else 0
        student = pd.DataFrame([[raised, resources, discussion, absence_value]], columns=features)
        rows = []
        for name, model in models.items():
            rows.append({
                "Model": name,
                "Predicted Performance": class_labels[int(model.predict(student)[0])]
            })
        st.session_state["latest_predictions"] = pd.DataFrame(rows)

    if "latest_predictions" in st.session_state:
        prediction_df = st.session_state["latest_predictions"]
        st.divider()
        st.markdown('<div class="section-heading">Prediction results</div>', unsafe_allow_html=True)
        result_cols = st.columns(5)
        for col, row in zip(result_cols, prediction_df.to_dict("records")):
            with col:
                st.markdown(f"""
                <div class="result-card">
                  <div class="result-model">{row['Model']}</div>
                  <div class="result-label">{row['Predicted Performance']}</div>
                </div>""", unsafe_allow_html=True)
        st.write("")
        st.dataframe(prediction_df, use_container_width=True, hide_index=True)
        counts = prediction_df["Predicted Performance"].value_counts()
        st.info(f"Most common prediction: **{counts.index[0]}** ({counts.iloc[0]} of {len(prediction_df)} models).")
        st.download_button("Download prediction results",
            prediction_df.to_csv(index=False).encode("utf-8"),
            "student_prediction_results.csv", "text/csv")
        st.caption("Predictions estimate a category from the selected features; they do not predict exact examination marks.")
    else:
        st.info("Complete the form and select Predict Performance to see results.")

elif page == "Model Analysis":
    page_header("Model Analysis",
                "Review classification metrics and inspect where each model makes mistakes.")
    st.markdown('<div class="section-heading">Performance metrics</div>', unsafe_allow_html=True)
    st.dataframe(comparison.sort_values("Accuracy (%)", ascending=False),
                 use_container_width=True, hide_index=True)

    tab1, tab2, tab3 = st.tabs(["Accuracy comparison", "F1-score comparison", "Confusion matrices"])
    with tab1:
        st.bar_chart(comparison.set_index("Model")[["Accuracy (%)"]], color="#2d75bd", height=350)
    with tab2:
        st.bar_chart(comparison.set_index("Model")[["Weighted F1", "Macro F1"]], height=350)
        st.caption("Weighted F1 accounts for class frequency. Macro F1 gives equal weight to each class.")
    with tab3:
        selected_model = st.selectbox("Choose a model", list(models.keys()))
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ConfusionMatrixDisplay.from_predictions(
            y_test, predictions_by_model[selected_model],
            labels=[0, 1, 2], display_labels=display_labels,
            cmap="Blues", colorbar=False, ax=ax
        )
        ax.set_title(selected_model, fontsize=13, pad=12)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Rows are actual classes; columns are predicted classes. Diagonal cells are correct predictions.")

    st.markdown('<div class="section-heading">Classification report</div>', unsafe_allow_html=True)
    report_model = st.selectbox("Select model for detailed report", list(models.keys()), key="report_model")
    report = classification_report(
        y_test, predictions_by_model[report_model],
        labels=[0, 1, 2], target_names=display_labels,
        output_dict=True, zero_division=0
    )
    st.dataframe(pd.DataFrame(report).transpose().round(3), use_container_width=True)
    st.download_button("Download model comparison CSV",
        comparison.to_csv(index=False).encode("utf-8"),
        "model_comparison.csv", "text/csv")

elif page == "Dataset Explorer":
    page_header("Dataset Explorer",
                "Inspect the dataset used to train and evaluate the models.")
    d1, d2, d3 = st.columns(3)
    with d1: metric_card("ROWS", f"{len(data):,}", "Usable records")
    with d2: metric_card("FEATURES USED", str(len(features)), "Input variables")
    with d3: metric_card("MISSING VALUES", str(int(data[features + ["Class"]].isna().sum().sum())), "In model columns after cleaning")

    st.markdown('<div class="section-heading">Dataset preview</div>', unsafe_allow_html=True)
    st.dataframe(data.head(30), use_container_width=True, hide_index=True)

    st.markdown('<div class="section-heading">Feature overview</div>', unsafe_allow_html=True)
    feature_info = pd.DataFrame({
        "Feature": ["raisedhands", "VisITedResources", "Discussion", "StudentAbsenceDays"],
        "Meaning": [
            "Number of times the student raised their hand",
            "Visits to learning resources",
            "Participation in class discussions",
            "Absence category encoded numerically"
        ],
        "Encoding": ["Numeric value", "Numeric value", "Numeric value", "Under-7 = 1, Above-7 = 0"]
    })
    st.dataframe(feature_info, use_container_width=True, hide_index=True)
    st.download_button("Download cleaned dataset",
        data.to_csv(index=False).encode("utf-8"),
        "student_performance_cleaned.csv", "text/csv")
    st.caption("Target class encoding: H = High, L = Low and M = Medium.")

st.markdown("---")
st.markdown("""
<div class="footer">
Student Performance Prediction · Machine Learning Project<br>
Decision Tree · Random Forest · Perceptron · Logistic Regression · Neural Network
</div>
""", unsafe_allow_html=True)
