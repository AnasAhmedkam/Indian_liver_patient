import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)


# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="HepatoCare · Liver Health Prediction",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="collapsed",  # <-- Now it starts closed
)


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
DATA_PATHS = [
    BASE_DIR / "indian_liver_patient.csv",
    BASE_DIR / "indian_liver_patient",
]
# Resolve dataset path once, shared by Dataset and Model Evaluation pages
dataset_path = next((path for path in DATA_PATHS if path.exists()), None)


FEATURES = [
    "Age",
    "Gender",
    "Total_Bilirubin",
    "Direct_Bilirubin",
    "Alkaline_Phosphotase",
    "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase",
    "Total_Protiens",
    "Albumin",
    "Albumin_and_Globulin_Ratio",
]


# ---------------------------------------------------------
# Theme: dark teal + white
# ---------------------------------------------------------
TEAL = "#0E7C7B"
TEAL_DARK = "#0B5D5C"
INK = "#12343B"
BG_CARD = "#FFFFFF"
BG_SOFT = "#F2F7F7"


st.markdown(
    f"""
    <style>
    /* ---------- Global ---------- */
    .stApp {{
        background-color: {BG_SOFT};
        color: {INK};
        font-family: "Inter", "Segoe UI", sans-serif;
    }}
    #MainMenu {{ visibility: hidden; }}
    footer {{ visibility: hidden; }}


    /* ---------- Sidebar ---------- */
    section[data-testid="stSidebar"] {{
        background-color: {TEAL_DARK};
    }}
    section[data-testid="stSidebar"] * {{
        color: #EAF6F6 !important;
    }}
    .brand-title {{
        font-size: 1.55rem;
        font-weight: 800;
        letter-spacing: 0.06em;
        color: #FFFFFF !important;
        margin-bottom: 0.1rem;
    }}
    .brand-sub {{
        font-size: 0.72rem;
        letter-spacing: 0.28em;
        text-transform: uppercase;
        color: #9FD3D2 !important;
        margin-bottom: 1.2rem;
    }}


    /* ---------- Hero ---------- */
    .hero {{
        background: linear-gradient(120deg, {TEAL_DARK} 0%, {TEAL} 60%, #14A09D 100%);
        border-radius: 18px;
        padding: 2.2rem 2.4rem;
        color: white;
        margin-bottom: 1.6rem;
        box-shadow: 0 10px 30px rgba(11, 93, 92, 0.25);
    }}
    .hero h1 {{
        margin: 0 0 0.4rem 0;
        font-size: 2.1rem;
        font-weight: 800;
        color: white;
    }}
    .hero p {{
        margin: 0;
        opacity: 0.9;
        font-size: 1rem;
    }}


    /* ---------- Section cards ---------- */
    div[data-testid="stForm"] {{
        background: {BG_CARD};
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        border: 1px solid #DCE9E9;
        box-shadow: 0 4px 14px rgba(18, 52, 59, 0.06);
    }}
    .section-label {{
        display: inline-block;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.18em;
        text-transform: uppercase;
        color: {TEAL};
        border-left: 4px solid {TEAL};
        padding-left: 0.6rem;
        margin: 0.8rem 0 0.4rem 0;
    }}


    /* ---------- Result cards ---------- */
    .result-card {{
        border-radius: 16px;
        padding: 1.6rem 1.8rem;
        margin-top: 0.5rem;
        color: white;
        box-shadow: 0 8px 22px rgba(18, 52, 59, 0.15);
    }}
    .result-risk {{
        background: linear-gradient(120deg, #B23A48 0%, #D96A5B 100%);
    }}
    .result-safe {{
        background: linear-gradient(120deg, #0B6E4F 0%, #2FA97C 100%);
    }}
    .result-class {{
        font-size: 0.75rem;
        letter-spacing: 0.22em;
        text-transform: uppercase;
        opacity: 0.85;
    }}
    .result-headline {{
        font-size: 1.7rem;
        font-weight: 800;
        margin: 0.3rem 0 0.5rem 0;
    }}
    .result-note {{
        font-size: 0.85rem;
        opacity: 0.9;
    }}


    /* ---------- Score bars ---------- */
    .score-wrap {{
        background: {BG_CARD};
        border-radius: 16px;
        border: 1px solid #DCE9E9;
        padding: 1.4rem 1.6rem;
        margin-top: 1rem;
    }}
    .score-row {{ margin-bottom: 0.9rem; }}
    .score-name {{
        font-size: 0.8rem;
        font-weight: 600;
        color: {INK};
        margin-bottom: 0.25rem;
    }}
    .score-track {{
        background: #E3EDEE;
        border-radius: 999px;
        height: 12px;
        overflow: hidden;
    }}
    .score-fill {{
        height: 100%;
        border-radius: 999px;
        background: linear-gradient(90deg, {TEAL_DARK}, #14A09D);
    }}
    .score-pct {{
        float: right;
        font-size: 0.78rem;
        font-weight: 700;
        color: {TEAL_DARK};
    }}


    /* ---------- Confusion matrix ---------- */
    .cm-cell {{
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 72px;
        height: 56px;
        border-radius: 10px;
        font-size: 1.2rem;
        font-weight: 800;
        color: white;
        margin: 3px;
    }}
    .cm-tp {{ background: #0B6E4F; }}
    .cm-fp {{ background: #B23A48; }}
    .cm-fn {{ background: #D96A5B; }}
    .cm-tn {{ background: #0E7C7B; }}
    .cm-label {{
        font-size: 0.7rem;
        font-weight: 600;
        text-align: center;
        margin-bottom: 0.4rem;
        color: {INK};
    }}


    /* ---------- Metric cards ---------- */
    .metric-card {{
        background: {BG_CARD};
        border-radius: 14px;
        border: 1px solid #DCE9E9;
        padding: 1rem 1.2rem;
        text-align: center;
        box-shadow: 0 2px 10px rgba(18, 52, 59, 0.05);
    }}
    .metric-value {{
        font-size: 1.8rem;
        font-weight: 800;
        color: {TEAL_DARK};
    }}
    .metric-label {{
        font-size: 0.7rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.12em;
        color: {INK};
        opacity: 0.7;
    }}


    /* ---------- Misc ---------- */
    .stButton > button, .stFormSubmitButton > button {{
        background: {TEAL};
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.65rem 1rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }}
    .stButton > button:hover, .stFormSubmitButton > button:hover {{
        background: {TEAL_DARK};
        color: white;
    }}
    div[data-testid="stMetricValue"] {{ color: {TEAL_DARK}; }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# Cached loaders
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    with open(MODEL_PATH, "rb") as file:
        model = pickle.load(file)
    with open(SCALER_PATH, "rb") as file:
        scaler = pickle.load(file)
    return model, scaler


@st.cache_data
def load_dataset(path):
    return pd.read_csv(path)


# ---------------------------------------------------------
# Load model and scaler
# ---------------------------------------------------------
try:
    model, scaler = load_artifacts()
except FileNotFoundError as error:
    st.error(
        f"Could not find {error.filename}. Put model.pkl and scaler.pkl "
        "in the same folder as app.py."
    )
    st.stop()
except Exception as error:
    st.error(f"Could not load the model files: {error}")
    st.stop()


if getattr(scaler, "n_features_in_", None) != len(FEATURES):
    st.error("The scaler does not expect the 10 features configured in this app.")
    st.stop()


if getattr(model, "n_features_in_", None) != len(FEATURES):
    st.error("The model does not expect the 10 features configured in this app.")
    st.stop()


# ---------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand-title">HEPATOCARE</div>'
        '<div class="brand-sub">Machine Learning</div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Navigate",
        ["Prediction", "Dataset", "Model Evaluation", "About"],
        label_visibility="collapsed",
    )
    st.divider()
    st.caption("Educational demo • Not a medical device")


# =========================================================
# PAGE 1 — PREDICTION
# =========================================================
if page == "Prediction":
    st.markdown(
        """
        <div class="hero">
            <h1>Liver Health Prediction</h1>
            <p>A modern machine-learning interface built on the Indian Liver Patient dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.info(
        "Enter values from a real laboratory report. This app is a learning project, "
        "not a medical device. Its predictions cannot diagnose or rule out liver disease.",
        icon="⚕️",
    )

    with st.form("prediction_form"):
        st.markdown('<div class="section-label">Patient information</div>', unsafe_allow_html=True)
        patient_col1, patient_col2 = st.columns(2)
        with patient_col1:
            age = st.number_input("Age (years)", min_value=1, max_value=120, value=35, step=1)
        with patient_col2:
            gender_label = st.selectbox("Gender", ["Male", "Female"])

        st.markdown('<div class="section-label">Bilirubin tests</div>', unsafe_allow_html=True)
        bilirubin_col1, bilirubin_col2 = st.columns(2)
        with bilirubin_col1:
            total_bilirubin = st.number_input(
                "Total Bilirubin", min_value=0.0, value=0.8, step=0.1, format="%.2f"
            )
        with bilirubin_col2:
            direct_bilirubin = st.number_input(
                "Direct Bilirubin", min_value=0.0, value=0.2, step=0.1, format="%.2f"
            )

        st.markdown('<div class="section-label">Liver enzyme tests</div>', unsafe_allow_html=True)
        enzyme_col1, enzyme_col2, enzyme_col3 = st.columns(3)
        with enzyme_col1:
            alkaline_phosphotase = st.number_input(
                "Alkaline Phosphotase", min_value=0.0, value=200.0, step=1.0
            )
        with enzyme_col2:
            alamine_aminotransferase = st.number_input(
                "Alamine Aminotransferase (ALT)", min_value=0.0, value=25.0, step=1.0
            )
        with enzyme_col3:
            aspartate_aminotransferase = st.number_input(
                "Aspartate Aminotransferase (AST)", min_value=0.0, value=25.0, step=1.0
            )

        st.markdown('<div class="section-label">Protein tests</div>', unsafe_allow_html=True)
        protein_col1, protein_col2, protein_col3 = st.columns(3)
        with protein_col1:
            total_proteins = st.number_input(
                "Total Proteins", min_value=0.0, value=6.8, step=0.1, format="%.2f"
            )
        with protein_col2:
            albumin = st.number_input(
                "Albumin", min_value=0.0, value=3.5, step=0.1, format="%.2f"
            )
        with protein_col3:
            albumin_globulin_ratio = st.number_input(
                "Albumin and Globulin Ratio", min_value=0.0, value=1.0, step=0.01, format="%.2f"
            )

        submitted = st.form_submit_button("Run prediction", type="primary", use_container_width=True)

    # -----------------------------------------------------
    # Prediction output
    # -----------------------------------------------------
    if submitted:
        gender_encoded = 1 if gender_label == "Female" else 0

        input_data = pd.DataFrame(
            [[
                age,
                gender_encoded,
                total_bilirubin,
                direct_bilirubin,
                alkaline_phosphotase,
                alamine_aminotransferase,
                aspartate_aminotransferase,
                total_proteins,
                albumin,
                albumin_globulin_ratio,
            ]],
            columns=FEATURES,
        )

        try:
            scaled_input = scaler.transform(input_data)
            prediction = int(model.predict(scaled_input)[0])

            st.markdown("### Prediction result")

            if prediction == 1:
                st.markdown(
                    """
                    <div class="result-card result-risk">
                        <div class="result-class">Model output · Class 1</div>
                        <div class="result-headline">⚠️ Indicative of liver disease</div>
                        <div class="result-note">
                            Commonly encoded as liver disease in this dataset.
                            Illustrative result only — not a medical diagnosis.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    """
                    <div class="result-card result-safe">
                        <div class="result-class">Model output · Class 0</div>
                        <div class="result-headline">✅ No liver disease indicated</div>
                        <div class="result-note">
                            Commonly encoded as no liver disease in this dataset.
                            Illustrative result only — not a medical diagnosis.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            if hasattr(model, "predict_proba"):
                probabilities = model.predict_proba(scaled_input)[0]
                class_scores = dict(zip(model.classes_, probabilities))

                rows = []
                for class_label, score in class_scores.items():
                    pct = float(score) * 100
                    name = f"Class {class_label}" + (" · Liver disease" if class_label == 1 else " · No liver disease")
                    rows.append(
                        f'''
                        <div class="score-row">
                            <div class="score-name">{name}<span class="score-pct">{pct:.1f}%</span></div>
                            <div class="score-track"><div class="score-fill" style="width:{pct:.1f}%"></div></div>
                        </div>
                        '''
                    )
                st.markdown(
                    '<div class="score-wrap"><div class="section-label">Model confidence scores</div>'
                    + "".join(rows) + "</div>",
                    unsafe_allow_html=True,
                )

            st.caption(
                "Important: the class meanings above assume the training labels were "
                "encoded as 1 = liver disease and 0 = no liver disease. Confirm this "
                "against the code used to train model.pkl. A healthcare professional "
                "must interpret laboratory results."
            )

        except Exception as error:
            st.error(f"Prediction failed: {error}")


# =========================================================
# PAGE 2 — DATASET
# =========================================================
elif page == "Dataset":
    st.markdown(
        """
        <div class="hero">
            <h1>Dataset Explorer</h1>
            <p>Indian Liver Patient Dataset (ILPD) overview.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    dataset_path = next((path for path in DATA_PATHS if path.exists()), None)

    if dataset_path is None:
        st.write(
            "To show the dataset overview, place indian_liver_patient.csv "
            "beside app.py. The CSV is not required to make predictions."
        )
    else:
        try:
            data = load_dataset(str(dataset_path))

            st.metric("Rows", f"{data.shape[0]:,}")
            st.metric("Columns", data.shape[1])

            st.markdown("### Sample records")
            st.dataframe(data.head(10), use_container_width=True)

            if "Dataset" in data.columns:
                st.markdown("### Target distribution")
                dist = data["Dataset"].value_counts().sort_index()
                st.bar_chart(dist)
                st.caption(
                    "Class 1 is commonly encoded as liver disease and class 0 as "
                    "no liver disease — verify against your training code."
                )

            st.markdown("### Feature statistics")
            numeric_cols = data.select_dtypes(include="number").columns
            st.dataframe(data[numeric_cols].describe(), use_container_width=True)

            st.markdown("### Download")
            st.download_button(
                "Download full CSV",
                data=data.to_csv(index=False).encode("utf-8"),
                file_name="indian_liver_patient.csv",
                mime="text/csv",
                use_container_width=True,
            )
        except Exception as error:
            st.warning(f"Could not read the dataset: {error}")


# =========================================================
# PAGE 3 — MODEL EVALUATION
# =========================================================
elif page == "Model Evaluation":
    st.markdown(
        """
        <div class="hero">
            <h1>Model Evaluation</h1>
            <p>Explore how the machine learning model performs on unseen data.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.subheader("Validation experiment")
    st.info(
        "This experiment trains a fresh copy of the Random Forest using "
        "the saved model's settings. It evaluates that copy on a separate "
        "test set; these results are not claimed to be the saved model's "
        "original test results."
    )

    if st.button("Run Evaluation", type="primary"):
        try:
            # ---------- Load dataset ----------
            eval_data = load_dataset(str(dataset_path)).copy()
            feature_columns = [
                "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
                "Alkaline_Phosphotase", "Alamine_Aminotransferase",
                "Aspartate_Aminotransferase", "Total_Protiens",
                "Albumin", "Albumin_and_Globulin_Ratio",
            ]

            # ---------- Prepare features & target ----------
            if "Dataset" not in eval_data.columns:
                st.error("Target column 'Dataset' not found in the CSV.")
            else:
                X = eval_data[feature_columns].copy()
                y = eval_data["Dataset"].copy()

                # Encode Gender: Female=1, Male=0 (as inferred from scaler)
                X["Gender"] = X["Gender"].map({"Female": 1, "Male": 0})

                # Drop any rows with missing values
                mask = X.notna().all(axis=1) & y.notna()
                X = X[mask].dropna()
                y = y[mask].dropna().astype(int)

                if len(X) == 0:
                    st.error("No valid rows remaining after cleaning.")
                else:
                    # ---------- Train / test split ----------
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42, stratify=y
                    )

                    # ---------- Scale ----------
                    fresh_scaler = StandardScaler()
                    X_train_scaled = fresh_scaler.fit_transform(X_train)
                    X_test_scaled = fresh_scaler.transform(X_test)

                    # ---------- Clone model & train ----------
                    # Extract original model hyperparameters if possible
                    if hasattr(model, "get_params"):
                        fresh_model = clone(model)
                        fresh_model.fit(X_train_scaled, y_train)
                    else:
                        from sklearn.ensemble import RandomForestClassifier
                        fresh_model = RandomForestClassifier(
                            n_estimators=100, random_state=42
                        )
                        fresh_model.fit(X_train_scaled, y_train)

                    # ---------- Predict ----------
                    y_pred = fresh_model.predict(X_test_scaled)

                    # ---------- Metrics ----------
                    acc = accuracy_score(y_test, y_pred)
                    prec = precision_score(y_test, y_pred, pos_label=1, zero_division=0)
                    rec = recall_score(y_test, y_pred, pos_label=1, zero_division=0)
                    f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
                    cm = confusion_matrix(y_test, y_pred, labels=[0, 1])

                    # Display metric cards
                    st.markdown("### Performance metrics")
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Accuracy", f"{acc:.1%}")
                    m2.metric("Precision", f"{prec:.1%}")
                    m3.metric("Recall", f"{rec:.1%}")
                    m4.metric("F1-score", f"{f1:.1%}")

                    st.markdown(
                        """
                        <div style="display:flex;gap:1rem;font-size:0.75rem;margin-bottom:1.5rem;">
                            <div><b>Accuracy</b> — How many predictions were correct overall</div>
                            <div><b>Precision</b> — How often class 1 predictions were correct</div>
                            <div><b>Recall</b> — How many actual class 1 records were identified</div>
                            <div><b>F1-score</b> — Balance between precision and recall</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                    # ---------- Confusion matrix ----------
                    st.markdown("### Confusion matrix")
                    cm_html = f"""
                    <div style="text-align:center;">
                        <div class="cm-label">Predicted →</div>
                        <div style="display:flex;justify-content:center;gap:0;">
                            <div style="text-align:center;">
                                <div class="cm-label">Actual ↓</div>
                                <div class="cm-cell cm-fn">{cm[1][0]}</div>
                                <div style="font-size:0.65rem;font-weight:600;color:{INK};">0</div>
                            </div>
                            <div style="text-align:center;">
                                <div class="cm-cell cm-tp">{cm[1][1]}</div>
                                <div style="font-size:0.65rem;font-weight:600;color:{INK};">1</div>
                            </div>
                        </div>
                        <div style="display:flex;justify-content:center;gap:0;margin-top:3px;">
                            <div style="text-align:center;">
                                <div class="cm-cell cm-fp">{cm[0][0]}</div>
                                <div style="font-size:0.65rem;font-weight:600;color:{INK};">0</div>
                            </div>
                            <div style="text-align:center;">
                                <div class="cm-cell cm-tn">{cm[0][1]}</div>
                                <div style="font-size:0.65rem;font-weight:600;color:{INK};">1</div>
                            </div>
                        </div>
                        <div style="display:flex;justify-content:center;gap:0;">
                            <div style="font-size:0.65rem;font-weight:600;color:{INK};width:72px;text-align:center;">0</div>
                            <div style="font-size:0.65rem;font-weight:600;color:{INK};width:72px;text-align:center;">1</div>
                        </div>
                    </div>
                    """
                    st.markdown(cm_html, unsafe_allow_html=True)
                    st.caption(
                        "Top row = actual class 0 · Bottom row = actual class 1 · "
                        "Left col = predicted 0 · Right col = predicted 1"
                    )

                    # ---------- Feature importance ----------
                    st.markdown("### Feature importance")
                    if hasattr(fresh_model, "feature_importances_"):
                        importances = fresh_model.feature_importances_
                        feat_imp = pd.DataFrame(
                            {"Feature": feature_columns, "Importance": importances}
                        ).sort_values("Importance", ascending=False)

                        rows_imp = []
                        for _, row in feat_imp.iterrows():
                            pct = float(row["Importance"]) * 100
                            rows_imp.append(
                                f'''
                                <div class="score-row">
                                    <div class="score-name">{row["Feature"]}<span class="score-pct">{pct:.1f}%</span></div>
                                    <div class="score-track"><div class="score-fill" style="width:{pct:.1f}%"></div></div>
                                </div>
                                '''
                            )
                        st.markdown(
                            '<div class="score-wrap"><div class="section-label">Random Forest feature importance</div>'
                            + "".join(rows_imp) + "</div>",
                            unsafe_allow_html=True,
                        )
                        st.caption(
                            "Feature importance shows which features the Random Forest relied on most. "
                            "It is not proof that a feature causes disease, and these results do not "
                            "establish clinical accuracy."
                        )

                    # ---------- Disclaimer ----------
                    st.warning(
                        "Feature importance is not proof that a feature causes disease, "
                        "and these results do not establish clinical accuracy. "
                        "HepatoCare should remain an educational ML project, not a "
                        "medical diagnosis tool.",
                        icon="⚠️",
                    )

        except Exception as error:
            st.error(f"Evaluation failed: {error}")


# =========================================================
# PAGE 4 — ABOUT
# =========================================================
else:  # page == "About"
    st.markdown(
        """
        <div class="hero">
            <h1>About HepatoCare</h1>
            <p>An educational machine-learning demonstration.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### What this app does")
        st.markdown(
            """
            - Takes **10 laboratory values** from a patient record.
            - Scales them with the same `scaler.pkl` used during training.
            - Runs them through `model.pkl` to classify the input into one of two classes.
            - Shows per-class confidence scores for transparency.
            """
        )

        st.markdown("### Features used")
        for feature in FEATURES:
            st.markdown(f"- `{feature}`")

    with col_b:
        st.markdown("### Model details")
        st.markdown(f"- **Model type:** `{type(model).__name__}`")
        st.markdown(f"- **Scaler:** `{type(scaler).__name__}`")
        st.markdown(f"- **Expected inputs:** `{len(FEATURES)} features`")
        if hasattr(model, "classes_"):
            st.markdown(f"- **Classes:** `{list(model.classes_)}`")

        st.markdown("### Class encoding")
        st.markdown(
            """
            | Class | Common ILPD meaning |
            |-------|---------------------|
            | 1 | Liver disease |
            | 0 | No liver disease |

            _Confirm this against the code that trained `model.pkl`._
            """
        )

    st.markdown("### Disclaimer")
    st.error(
        "HepatoCare is a student/learning project. It is **not** a medical device and "
        "must never be used for diagnosis, treatment, or any clinical decision. "
        "Always consult a qualified healthcare professional about laboratory results.",
        icon="⚠️",
    )

st.divider()
st.caption("For educational use only • Not intended for diagnosis, treatment, or medical decisions.")
