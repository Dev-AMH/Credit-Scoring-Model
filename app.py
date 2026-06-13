"""
app.py
─────────────────────────────────────────────
Credit Scoring Model Analyzer — Streamlit App

All ML models (Logistic Regression, Decision Tree, Random Forest)
are implemented FROM SCRATCH in pure Python/NumPy — no sklearn,
no external AI APIs.
─────────────────────────────────────────────
"""

import io
import time
import pickle

import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from models.logistic_regression import LogisticRegressionScratch
from models.decision_tree import DecisionTreeScratch
from models.random_forest import RandomForestScratch
from utils.preprocessing import preprocess_dataset, impute_missing
from utils.metrics import evaluate_model


# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="CreditScore AI — Model Analyzer",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS — Dark Fintech Theme
# ============================================================
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"]  {
    font-family: 'DM Sans', sans-serif;
}

/* Main background */
.stApp {
    background-color: #0a0f1e;
    color: #e8edf7;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background-color: #0f1628;
    border-right: 1px solid #1e2d4a;
}

/* Headings */
h1, h2, h3, h4 {
    font-weight: 600 !important;
    color: #e8edf7 !important;
}

/* Hero title gradient */
.hero-title {
    font-size: 42px;
    font-weight: 700;
    background: linear-gradient(135deg, #3b82f6, #8b5cf6);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 4px;
}
.hero-sub {
    color: #8b9cbf;
    font-size: 15px;
    margin-bottom: 24px;
}

/* Metric cards */
[data-testid="stMetric"] {
    background-color: #141c35;
    border: 1px solid #1e2d4a;
    border-radius: 12px;
    padding: 14px 18px;
}
[data-testid="stMetricLabel"] {
    color: #8b9cbf !important;
    font-size: 12px !important;
    text-transform: uppercase;
    letter-spacing: 0.04em;
}
[data-testid="stMetricValue"] {
    color: #e8edf7 !important;
    font-weight: 600 !important;
}

/* Buttons */
.stButton button {
    background-color: #3b82f6;
    color: white;
    border-radius: 8px;
    border: none;
    font-weight: 500;
    padding: 0.5rem 1.2rem;
    transition: all 0.2s;
}
.stButton button:hover {
    background-color: #2563eb;
    color: white;
}

/* Download buttons */
.stDownloadButton button {
    background-color: #141c35;
    color: #e8edf7;
    border: 1px solid #243558;
    border-radius: 8px;
}
.stDownloadButton button:hover {
    border-color: #3b82f6;
    color: #3b82f6;
}

/* Dataframe */
[data-testid="stDataFrame"] {
    border: 1px solid #1e2d4a;
    border-radius: 8px;
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background-color: #141c35;
    padding: 4px;
    border-radius: 8px;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 6px;
    color: #8b9cbf;
    font-weight: 500;
}
.stTabs [aria-selected="true"] {
    background-color: #1a2340;
    color: #3b82f6 !important;
}

/* Winner banner */
.winner-banner {
    background: rgba(16,185,129,0.08);
    border: 1px solid rgba(16,185,129,0.25);
    border-radius: 12px;
    padding: 16px 20px;
    color: #6ee7b7;
    margin-bottom: 16px;
    font-size: 14px;
}

/* Result card */
.result-worthy {
    background: rgba(16,185,129,0.08);
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 12px;
    padding: 24px;
    text-align: center;
}
.result-unworthy {
    background: rgba(239,68,68,0.08);
    border: 1px solid rgba(239,68,68,0.3);
    border-radius: 12px;
    padding: 24px;
    text-align: center;
}

/* Badges */
.badge-rf { background: rgba(16,185,129,0.15); color: #10b981; padding: 3px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;}
.badge-lr { background: rgba(59,130,246,0.15); color: #3b82f6; padding: 3px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;}
.badge-dt { background: rgba(245,158,11,0.15); color: #f59e0b; padding: 3px 10px; border-radius: 6px; font-size: 12px; font-weight: 600;}

hr { border-color: #1e2d4a; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# CONSTANTS
# ============================================================
MODEL_META = {
    "logistic_regression": {"label": "Logistic Regression", "color": "#3b82f6", "icon": "📈", "badge": "badge-lr"},
    "decision_tree":        {"label": "Decision Tree",        "color": "#f59e0b", "icon": "🌳", "badge": "badge-dt"},
    "random_forest":        {"label": "Random Forest",        "color": "#10b981", "icon": "🌲", "badge": "badge-rf"},
}

TARGET_KEYWORDS = [
    "default", "target", "label", "credit_risk", "creditworthy",
    "approved", "status", "outcome", "bad_loan", "loan_status", "class", "risk"
]


def infer_target_column(columns):
    lower = [c.lower() for c in columns]
    for kw in TARGET_KEYWORDS:
        for i, c in enumerate(lower):
            if kw in c:
                return columns[i]
    return columns[-1]


# ============================================================
# SESSION STATE INIT
# ============================================================
for key, default in {
    "df": None,
    "trained": False,
    "results": None,
    "preprocessed": None,
    "winner": None,
    "models": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("### 💳 CreditScore **AI**")
    st.caption("All models trained from scratch — Logistic Regression, Decision Tree & Random Forest. No external AI API.")

    st.markdown("---")
    st.markdown("#### ⚙️ Settings")

    impute_strategy = st.selectbox("Missing value imputation", ["mean", "median"], index=0)

    st.markdown("**Decision Tree / Random Forest**")
    dt_max_depth = st.slider("Max depth", 2, 15, 6)
    dt_min_split = st.slider("Min samples to split", 2, 50, 10)

    st.markdown("**Random Forest**")
    rf_n_estimators = st.slider("Number of trees", 5, 50, 15)

    st.markdown("**Logistic Regression**")
    lr_iterations = st.slider("Training iterations", 100, 3000, 1000, step=100)
    lr_rate = st.select_slider("Learning rate", options=[0.001, 0.01, 0.05, 0.1, 0.3, 0.5], value=0.1)

    st.markdown("---")
    if st.button("↺ Reset App", use_container_width=True):
        for key in ["df", "trained", "results", "preprocessed", "winner", "models"]:
            st.session_state[key] = None if key != "trained" else False
        st.rerun()

    st.markdown("---")
    st.caption("Built with pure Python + NumPy + Pandas + Streamlit.")


# ============================================================
# HERO
# ============================================================
st.markdown('<div class="hero-title">Credit Scoring Model Analyzer</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="hero-sub">Upload a credit dataset and compare Logistic Regression, '
    'Decision Tree, and Random Forest — all implemented from scratch in Python.</div>',
    unsafe_allow_html=True,
)


# ============================================================
# 1. DATASET UPLOAD
# ============================================================
st.markdown("### 📂 1. Upload Dataset")

col_a, col_b = st.columns([3, 1])
with col_a:
    uploaded_file = st.file_uploader("Upload a CSV file (credit / loan dataset)", type=["csv"])
with col_b:
    st.markdown("&nbsp;")
    use_demo = st.button("▶ Use Demo Dataset", use_container_width=True)


def generate_demo_data(n=300, seed=42):
    rng = np.random.RandomState(seed)
    age = rng.randint(22, 70, n)
    income = rng.randint(20000, 100000, n)
    loan_amount = rng.randint(5000, 50000, n)
    credit_history = rng.choice(["good", "bad"], n, p=[0.7, 0.3])
    employment_years = rng.randint(0, 25, n)
    debt_ratio = np.round(rng.uniform(0.05, 0.7, n), 2)
    num_accounts = rng.randint(1, 9, n)

    default_prob = (
        (income < 40000).astype(float) * 0.35
        + (credit_history == "bad").astype(float) * 0.3
        + (debt_ratio > 0.4).astype(float) * 0.2
        + 0.05
    )
    default = (rng.uniform(0, 1, n) < default_prob).astype(int)

    return pd.DataFrame({
        "age": age,
        "income": income,
        "loan_amount": loan_amount,
        "credit_history": credit_history,
        "employment_years": employment_years,
        "debt_ratio": debt_ratio,
        "num_accounts": num_accounts,
        "default": default,
    })


if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
        st.session_state.df = df
        st.session_state.trained = False
    except Exception as e:
        st.error(f"Failed to read CSV: {e}")

if use_demo:
    st.session_state.df = generate_demo_data()
    st.session_state.trained = False


# ============================================================
# DATASET OVERVIEW
# ============================================================
if st.session_state.df is not None:
    df = st.session_state.df

    st.markdown("### 🔍 2. Dataset Overview")

    n_rows, n_cols = df.shape
    missing_total = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Total Records", f"{n_rows:,}")
    m2.metric("Total Features", n_cols)
    m3.metric("Missing Values", missing_total)
    m4.metric("Duplicate Rows", duplicate_rows)
    m5.metric("Numeric / Categorical", f"{len(numeric_cols)} / {len(categorical_cols)}")

    with st.expander("📋 Dataset Preview", expanded=True):
        st.dataframe(df.head(10), use_container_width=True)

    with st.expander("📊 Feature Data Types"):
        dtype_df = pd.DataFrame({
            "Column": df.columns,
            "Data Type": df.dtypes.astype(str).values,
            "Missing": df.isna().sum().values,
            "Unique Values": [df[c].nunique() for c in df.columns],
        })
        st.dataframe(dtype_df, use_container_width=True, hide_index=True)

    # ---- Target column selection ----
    st.markdown("#### 🎯 Select Target Column")
    default_target = infer_target_column(df.columns.tolist())
    target_col = st.selectbox(
        "This is the column the models will learn to predict (must be binary: 0/1, good/bad, yes/no, etc.)",
        df.columns.tolist(),
        index=df.columns.tolist().index(default_target),
    )

    # Validate target is binary
    n_unique_target = df[target_col].nunique()
    if n_unique_target != 2:
        st.warning(f"⚠️ Target column '{target_col}' has {n_unique_target} unique values. "
                   f"Credit scoring requires a **binary** target (exactly 2 classes).")

    train_clicked = st.button("🚀 Train All Models", type="primary", use_container_width=False,
                               disabled=(n_unique_target != 2))


    # ============================================================
    # 3. FEATURE ANALYSIS (visualizations before training)
    # ============================================================
    st.markdown("### 📈 3. Feature Analysis")

    tab1, tab2, tab3, tab4 = st.tabs(["Distributions", "Correlation Heatmap", "Box Plots", "Class Balance"])

    with tab1:
        if numeric_cols:
            sel_col = st.selectbox("Select numeric feature", numeric_cols, key="hist_col")
            fig = px.histogram(df, x=sel_col, nbins=30, color_discrete_sequence=["#3b82f6"])
            fig.update_layout(template="plotly_dark", plot_bgcolor="#111827", paper_bgcolor="#111827",
                               height=350, margin=dict(t=30, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numeric columns found.")

    with tab2:
        if len(numeric_cols) >= 2:
            corr = df[numeric_cols].corr()
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", aspect="auto")
            fig.update_layout(template="plotly_dark", plot_bgcolor="#111827", paper_bgcolor="#111827",
                               height=400, margin=dict(t=30, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("Need at least 2 numeric columns for a correlation heatmap.")

    with tab3:
        if numeric_cols:
            sel_box = st.selectbox("Select numeric feature", numeric_cols, key="box_col")
            fig = px.box(df, y=sel_box, color_discrete_sequence=["#10b981"])
            fig.update_layout(template="plotly_dark", plot_bgcolor="#111827", paper_bgcolor="#111827",
                               height=350, margin=dict(t=30, b=20))
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No numeric columns found.")

    with tab4:
        class_counts = df[target_col].value_counts().reset_index()
        class_counts.columns = [target_col, "count"]
        fig = px.pie(class_counts, names=target_col, values="count",
                      color_discrete_sequence=["#10b981", "#ef4444", "#3b82f6", "#f59e0b"])
        fig.update_layout(template="plotly_dark", plot_bgcolor="#111827", paper_bgcolor="#111827",
                           height=350, margin=dict(t=30, b=20))
        st.plotly_chart(fig, use_container_width=True)


    # ============================================================
    # 4. TRAINING PIPELINE
    # ============================================================
    if train_clicked:
        progress = st.progress(0, text="Preprocessing data...")

        # Step 1: Preprocess
        try:
            prep = preprocess_dataset(df, target_col, impute_strategy=impute_strategy)
        except ValueError as e:
            st.error(str(e))
            st.stop()

        progress.progress(15, text="Encoding categorical features & scaling...")
        time.sleep(0.2)

        X_train, X_test = prep["X_train"], prep["X_test"]
        y_train, y_test = prep["y_train"], prep["y_test"]
        feature_names = prep["feature_names"]

        # Step 2: Train Logistic Regression
        progress.progress(30, text="Training Logistic Regression...")
        lr_model = LogisticRegressionScratch(learning_rate=lr_rate, n_iterations=lr_iterations)
        lr_model.fit(X_train, y_train)
        time.sleep(0.2)

        # Step 3: Train Decision Tree
        progress.progress(55, text="Training Decision Tree...")
        dt_model = DecisionTreeScratch(max_depth=dt_max_depth, min_samples_split=dt_min_split)
        dt_model.fit(X_train, y_train)
        time.sleep(0.2)

        # Step 4: Train Random Forest
        progress.progress(75, text="Training Random Forest...")
        rf_model = RandomForestScratch(n_estimators=rf_n_estimators, max_depth=dt_max_depth,
                                        min_samples_split=dt_min_split)
        rf_model.fit(X_train, y_train)
        time.sleep(0.2)

        # Step 5: Evaluate
        progress.progress(90, text="Computing evaluation metrics...")

        results = {}
        for key, model in [("logistic_regression", lr_model),
                            ("decision_tree", dt_model),
                            ("random_forest", rf_model)]:
            y_scores = model.predict_proba(X_test)
            y_pred = (y_scores >= 0.5).astype(int)
            metrics = evaluate_model(y_test, y_pred, y_scores)
            metrics["feature_importance"] = model.feature_importance(feature_names)
            results[key] = metrics

        # Determine winner (highest ROC AUC)
        winner = max(results, key=lambda k: results[k]["roc_auc"])

        progress.progress(100, text="Done!")
        time.sleep(0.3)
        progress.empty()

        st.session_state.results = results
        st.session_state.preprocessed = prep
        st.session_state.winner = winner
        st.session_state.models = {
            "logistic_regression": lr_model,
            "decision_tree": dt_model,
            "random_forest": rf_model,
        }
        st.session_state.trained = True
        st.success("✅ All 3 models trained successfully!")


# ============================================================
# 5. RESULTS SECTION
# ============================================================
if st.session_state.trained and st.session_state.results:

    results = st.session_state.results
    winner = st.session_state.winner
    prep = st.session_state.preprocessed

    st.markdown("---")
    st.markdown("### 🤖 4. Model Training Results")

    cols = st.columns(3)
    for i, (key, meta) in enumerate(MODEL_META.items()):
        d = results[key]
        with cols[i]:
            is_winner = key == winner
            badge = '🏆 Best' if is_winner else f'Model {i+1}'
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px">'
                f'<span style="font-size:16px;font-weight:600">{meta["icon"]} {meta["label"]}</span>'
                f'<span class="{meta["badge"]}">{badge}</span></div>',
                unsafe_allow_html=True,
            )
            mc1, mc2 = st.columns(2)
            mc1.metric("Accuracy", f"{d['accuracy']*100:.1f}%")
            mc2.metric("Precision", f"{d['precision']*100:.1f}%")
            mc3, mc4 = st.columns(2)
            mc3.metric("Recall", f"{d['recall']*100:.1f}%")
            mc4.metric("F1 Score", f"{d['f1']*100:.1f}%")
            st.metric("ROC AUC", f"{d['roc_auc']:.3f}")

            cm = d["confusion_matrix"]
            st.caption(f"Confusion Matrix: [[{cm[0][0]}, {cm[0][1]}], [{cm[1][0]}, {cm[1][1]}]]")


    # ============================================================
    # ROC CURVE COMPARISON
    # ============================================================
    st.markdown("### 📉 5. ROC Curve Comparison")

    fig = go.Figure()
    for key, meta in MODEL_META.items():
        d = results[key]
        fig.add_trace(go.Scatter(
            x=d["roc_fpr"], y=d["roc_tpr"],
            mode="lines",
            name=f"{meta['label']} (AUC={d['roc_auc']:.3f})",
            line=dict(color=meta["color"], width=2.5 if key == winner else 2,
                      dash="dot" if key == "decision_tree" else "solid"),
        ))
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                              name="Random Baseline", line=dict(color="#334155", dash="dash", width=1)))
    fig.update_layout(
        template="plotly_dark", plot_bgcolor="#111827", paper_bgcolor="#111827",
        xaxis_title="False Positive Rate", yaxis_title="True Positive Rate",
        height=420, legend=dict(orientation="h", y=-0.2),
        margin=dict(t=30, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)


    # ============================================================
    # MODEL COMPARISON TABLE
    # ============================================================
    st.markdown("### 🏆 6. Model Comparison")

    winner_label = MODEL_META[winner]["label"]
    st.markdown(
        f'<div class="winner-banner">🏆 <strong>Best Model: {winner_label}</strong> — '
        f'ROC AUC {results[winner]["roc_auc"]:.3f} · F1 Score {results[winner]["f1"]:.3f}</div>',
        unsafe_allow_html=True,
    )

    comp_df = pd.DataFrame([
        {
            "Rank": "🥇" if key == winner else ("🥈" if i == 1 else "🥉"),
            "Model": meta["label"],
            "Accuracy": f"{results[key]['accuracy']*100:.1f}%",
            "Precision": f"{results[key]['precision']*100:.1f}%",
            "Recall": f"{results[key]['recall']*100:.1f}%",
            "F1 Score": f"{results[key]['f1']*100:.1f}%",
            "ROC AUC": f"{results[key]['roc_auc']:.3f}",
            "_sort": results[key]["roc_auc"],
        }
        for i, (key, meta) in enumerate(MODEL_META.items())
    ]).sort_values("_sort", ascending=False).drop(columns="_sort").reset_index(drop=True)

    # Re-assign medal ranks after sorting
    medals = ["🥇", "🥈", "🥉"]
    comp_df["Rank"] = medals[:len(comp_df)]

    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    # Metric bar charts
    bc1, bc2 = st.columns(2)
    metric_names = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    with bc1:
        fig = go.Figure()
        for metric in ["accuracy", "f1"]:
            fig.add_trace(go.Bar(
                name=metric.upper(),
                x=[MODEL_META[k]["label"] for k in MODEL_META],
                y=[results[k][metric] * (100 if metric != "roc_auc" else 1) for k in MODEL_META],
            ))
        fig.update_layout(template="plotly_dark", plot_bgcolor="#111827", paper_bgcolor="#111827",
                           title="Accuracy vs F1 Score (%)", height=350, barmode="group",
                           margin=dict(t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)

    with bc2:
        fig = go.Figure()
        fig.add_trace(go.Bar(
            name="ROC AUC",
            x=[MODEL_META[k]["label"] for k in MODEL_META],
            y=[results[k]["roc_auc"] for k in MODEL_META],
            marker_color=[MODEL_META[k]["color"] for k in MODEL_META],
        ))
        fig.update_layout(template="plotly_dark", plot_bgcolor="#111827", paper_bgcolor="#111827",
                           title="ROC AUC Comparison", height=350, margin=dict(t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)


    # ============================================================
    # FEATURE IMPORTANCE
    # ============================================================
    st.markdown("### 🧬 7. Feature Importance")

    fi_model = st.selectbox("Select model", list(MODEL_META.keys()),
                             format_func=lambda k: MODEL_META[k]["label"], key="fi_select")
    fi_data = results[fi_model]["feature_importance"]
    fi_df = pd.DataFrame(fi_data)

    fig = px.bar(fi_df, x="importance", y="feature", orientation="h",
                  color_discrete_sequence=[MODEL_META[fi_model]["color"]])
    fig.update_layout(template="plotly_dark", plot_bgcolor="#111827", paper_bgcolor="#111827",
                       height=350, yaxis=dict(autorange="reversed"),
                       xaxis_title="Importance", yaxis_title="", margin=dict(t=30, b=20))
    st.plotly_chart(fig, use_container_width=True)


    # ============================================================
    # PREDICTION SECTION
    # ============================================================
    st.markdown("---")
    st.markdown("### 🔮 8. Predict Creditworthiness")

    pred_model_key = st.radio(
        "Select model for prediction",
        list(MODEL_META.keys()),
        format_func=lambda k: f"{MODEL_META[k]['icon']} {MODEL_META[k]['label']}" + (" (Recommended)" if k == winner else ""),
        index=list(MODEL_META.keys()).index(winner),
        horizontal=True,
    )

    feature_names = prep["feature_names"]
    feature_encoders = prep["feature_encoders"]
    scaler = prep["scaler"]
    target_encoder = prep["target_encoder"]
    df_full = st.session_state.df

    st.markdown("#### Enter Applicant Details")
    input_cols = st.columns(3)
    user_inputs = {}

    for i, feat in enumerate(feature_names):
        col = input_cols[i % 3]
        with col:
            if feat in feature_encoders:
                options = list(feature_encoders[feat].classes_.keys())
                user_inputs[feat] = st.selectbox(feat, options, key=f"pred_{feat}")
            else:
                series = df_full[feat]
                default_val = float(series.mean())
                min_val = float(series.min())
                max_val = float(series.max())
                user_inputs[feat] = st.number_input(
                    feat, value=round(default_val, 2),
                    min_value=min_val - abs(min_val), max_value=max_val * 2 if max_val > 0 else 100.0,
                    key=f"pred_{feat}"
                )

    if st.button("🔍 Analyze Creditworthiness", type="primary"):
        # Build feature vector in correct order
        raw_vector = []
        for feat in feature_names:
            val = user_inputs[feat]
            if feat in feature_encoders:
                encoder = feature_encoders[feat]
                code = encoder.classes_.get(str(val), len(encoder.classes_))
                raw_vector.append(code)
            else:
                raw_vector.append(float(val))

        X_input = np.array(raw_vector, dtype=float).reshape(1, -1)
        X_scaled = scaler.transform(X_input)

        model = st.session_state.models[pred_model_key]
        proba = float(model.predict_proba(X_scaled)[0])
        pred_class = int(proba >= 0.5)

        # Interpret: assume class 1 = "default / not creditworthy" if target name suggests it
        target_lower = target_col.lower()
        positive_means_bad = any(k in target_lower for k in ["default", "risk", "bad"])

        if positive_means_bad:
            is_creditworthy = pred_class == 0
            risk_score = int(proba * 100)
            confidence = (1 - proba) if is_creditworthy else proba
        else:
            is_creditworthy = pred_class == 1
            risk_score = int((1 - proba) * 100)
            confidence = proba if is_creditworthy else (1 - proba)

        st.markdown("#### Result")
        rc1, rc2 = st.columns([1, 1])

        with rc1:
            css_class = "result-worthy" if is_creditworthy else "result-unworthy"
            icon = "✅" if is_creditworthy else "❌"
            label = "Creditworthy" if is_creditworthy else "Not Creditworthy"
            color = "#10b981" if is_creditworthy else "#ef4444"

            st.markdown(f"""
            <div class="{css_class}">
                <div style="font-size:48px;margin-bottom:8px">{icon}</div>
                <div style="font-size:22px;font-weight:700;color:{color};margin-bottom:6px">{label}</div>
                <div style="display:flex;gap:24px;justify-content:center;margin-top:16px">
                    <div>
                        <div style="font-size:11px;color:#8b9cbf">CONFIDENCE</div>
                        <div style="font-size:22px;font-weight:600;color:{color}">{confidence*100:.1f}%</div>
                    </div>
                    <div>
                        <div style="font-size:11px;color:#8b9cbf">RISK SCORE</div>
                        <div style="font-size:22px;font-weight:600;color:{'#10b981' if risk_score < 30 else '#f59e0b' if risk_score < 60 else '#ef4444'}">{risk_score}/100</div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with rc2:
            st.markdown("**🧠 Explainability — Top Contributing Features**")
            fi = results[pred_model_key]["feature_importance"][:5]

            for f in fi:
                feat_name = f["feature"]
                importance = f["importance"]
                # Determine direction heuristically: compare user value to dataset mean
                if feat_name in feature_encoders:
                    direction = "neutral"
                else:
                    mean_val = df_full[feat_name].mean()
                    user_val = float(user_inputs[feat_name])
                    direction = "positive" if user_val >= mean_val else "negative"

                bar_color = "#10b981" if direction == "positive" else ("#ef4444" if direction == "negative" else "#8b9cbf")
                sign = "+" if direction == "positive" else ("−" if direction == "negative" else "")

                st.markdown(f"""
                <div style="display:flex;align-items:center;gap:10px;padding:6px 0;border-bottom:1px solid #1e2d4a">
                    <span style="flex:1;font-size:13px">{feat_name}</span>
                    <div style="flex:2;height:8px;background:#1e2d4a;border-radius:4px;overflow:hidden">
                        <div style="width:{importance*100}%;height:100%;background:{bar_color};border-radius:4px"></div>
                    </div>
                    <span style="font-size:12px;font-family:monospace;color:{bar_color};width:50px;text-align:right">{sign}{importance*100:.0f}%</span>
                </div>
                """, unsafe_allow_html=True)

            st.caption(f"Raw model probability of class '1' ({target_col}): {proba:.3f}")


    # ============================================================
    # 9. DOWNLOADS
    # ============================================================
    st.markdown("---")
    st.markdown("### ⬇️ 9. Download Results")

    dl1, dl2, dl3 = st.columns(3)

    # CSV of metrics
    with dl1:
        metrics_csv = comp_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "📄 Download Metrics (CSV)",
            data=metrics_csv,
            file_name="model_metrics.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # Pickle the winning model
    with dl2:
        winner_model = st.session_state.models[winner]
        buf = io.BytesIO()
        pickle.dump({
            "model": winner_model,
            "scaler": prep["scaler"],
            "feature_encoders": prep["feature_encoders"],
            "target_encoder": prep["target_encoder"],
            "feature_names": prep["feature_names"],
            "target_col": target_col,
        }, buf)
        st.download_button(
            f"🧠 Download Best Model ({MODEL_META[winner]['label']}) (.pkl)",
            data=buf.getvalue(),
            file_name="best_credit_model.pkl",
            mime="application/octet-stream",
            use_container_width=True,
        )

    # Full results JSON
    with dl3:
        import json
        export_results = {
            k: {kk: vv for kk, vv in v.items() if kk != "feature_importance"}
            for k, v in results.items()
        }
        for k in export_results:
            export_results[k]["feature_importance"] = results[k]["feature_importance"]
        json_str = json.dumps(export_results, indent=2, default=str)
        st.download_button(
            "📊 Download Full Report (JSON)",
            data=json_str,
            file_name="model_results.json",
            mime="application/json",
            use_container_width=True,
        )


# ============================================================
# FOOTER
# ============================================================
st.markdown("---")
st.caption(
    "💳 CreditScore AI — Logistic Regression, Decision Tree & Random Forest implemented from scratch "
    "in pure Python/NumPy. Preprocessing (imputation, label encoding, StandardScaler) and metrics "
    "(accuracy, precision, recall, F1, ROC-AUC) are also implemented from scratch — no scikit-learn, no external AI APIs."
)
