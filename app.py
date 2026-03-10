"""
Boston Housing Price Predictor — Streamlit App
================================================
Reproduces the full ML pipeline from *boston_housing_model.ipynb* and exposes
it through an interactive web UI.

Models available:
    • Linear Regression
    • Decision Tree  (GridSearchCV, max_depth tuned)
    • Random Forest  (n_estimators=100, max_depth=5)
    • Gradient Boosting (n_estimators=100, max_depth=5)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.tree import DecisionTreeRegressor

# ──────────────────────────── constants ────────────────────────────
FEATURES = ["RM", "LSTAT", "PTRATIO"]
TARGET = "MEDV"

FEATURE_DESCRIPTIONS = {
    "RM": "Average number of rooms per dwelling",
    "LSTAT": "% of lower-status workers in the neighbourhood",
    "PTRATIO": "Student-to-teacher ratio",
}

MODEL_NAMES = [
    "Linear Regression",
    "Decision Tree (GridSearchCV)",
    "Random Forest",
    "Gradient Boosting",
]


# ──────────────────────────── data / model helpers ─────────────────
@st.cache_data
def load_data() -> pd.DataFrame:
    """Load the Boston housing CSV that lives alongside this script."""
    csv_path = Path(__file__).resolve().parent / "housing.csv"
    return pd.read_csv(csv_path)


@st.cache_resource
def train_all_models():
    """Train every model used in the notebook and return them with metrics."""
    df = load_data()
    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # --- Linear Regression ---
    lr = LinearRegression()
    lr.fit(X_train, y_train)

    # --- Decision Tree with GridSearchCV (mirrors notebook) ---
    dt_grid = GridSearchCV(
        DecisionTreeRegressor(random_state=42),
        param_grid={"max_depth": [3, 4, 5, 6, 7, 8]},
        cv=5,
        scoring="r2",
    )
    dt_grid.fit(X_train, y_train)
    dt = dt_grid.best_estimator_

    # --- Random Forest ---
    rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42)
    rf.fit(X_train, y_train)

    # --- Gradient Boosting ---
    gb = GradientBoostingRegressor(n_estimators=100, max_depth=5, random_state=42)
    gb.fit(X_train, y_train)

    models = {"Linear Regression": lr, "Decision Tree (GridSearchCV)": dt,
              "Random Forest": rf, "Gradient Boosting": gb}

    all_metrics: dict[str, dict] = {}
    for name, mdl in models.items():
        y_pred = mdl.predict(X_test)
        all_metrics[name] = {
            "R²": r2_score(y_test, y_pred),
            "RMSE": float(np.sqrt(mean_squared_error(y_test, y_pred))),
            "MAE": float(mean_absolute_error(y_test, y_pred)),
        }

    return models, all_metrics, (X_test, y_test)


# ──────────────────────────── plot theme ──────────────────────────────
PLOT_BG   = "#f8f9ff"
PLOT_FG   = "#1e293b"
PLOT_GRID = "#e2e8f0"
ACCENT    = "#4f46e5"

def _apply_dark_style(fig, *axes):
    """Apply a light, app-consistent style to a matplotlib figure."""
    fig.patch.set_facecolor(PLOT_BG)
    for ax in axes:
        ax.set_facecolor(PLOT_BG)
        ax.tick_params(colors=PLOT_FG, labelsize=8)
        ax.xaxis.label.set_color(PLOT_FG)
        ax.yaxis.label.set_color(PLOT_FG)
        ax.title.set_color(PLOT_FG)
        for spine in ax.spines.values():
            spine.set_edgecolor(PLOT_GRID)
        ax.yaxis.grid(True, color=PLOT_GRID, linewidth=0.6, linestyle="--")
        ax.set_axisbelow(True)


# ──────────────────────────── plotting helpers ─────────────────────
def plot_correlation_heatmap(df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(4, 3))
    _apply_dark_style(fig, ax)
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm",
                linewidths=0.5, ax=ax,
                annot_kws={"size": 8, "color": "white"})
    ax.set_title("Feature Correlation Heatmap", color=PLOT_FG)
    ax.tick_params(colors=PLOT_FG)
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def plot_distributions(df: pd.DataFrame):
    fig, axes = plt.subplots(2, 2, figsize=(7, 5))
    _apply_dark_style(fig, *axes.flat)
    for ax, col in zip(axes.flat, df.columns):
        sns.histplot(df[col], kde=True, ax=ax, color=ACCENT, alpha=0.8)
        ax.set_title(f"Distribution of {col}", color=PLOT_FG)
    fig.tight_layout(pad=1.2)
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def plot_feature_scatter(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3))
    _apply_dark_style(fig, *axes)
    for ax, feat in zip(axes, FEATURES):
        ax.scatter(df[feat], df[TARGET], alpha=0.55, s=22, color=ACCENT,
                   edgecolors="#e0e7ff", linewidths=0.4)
        ax.set_xlabel(feat)
        ax.set_ylabel(TARGET)
        ax.set_title(f"{feat} vs {TARGET}")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def plot_feature_importance(model, model_name: str):
    if not hasattr(model, "feature_importances_"):
        st.info(f"{model_name} does not provide feature importances.")
        return
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    _apply_dark_style(fig, ax)
    colors_bar = ["#e74c3c", "#4f46e5", "#10b981"]
    ax.bar([FEATURES[i] for i in idx], importances[idx],
           color=colors_bar, edgecolor=PLOT_BG, linewidth=0.5)
    ax.set_ylabel("Importance")
    ax.set_title(f"Feature Importance — {model_name}")
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def plot_actual_vs_predicted(model, X_test, y_test, model_name: str):
    y_pred = model.predict(X_test)
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    _apply_dark_style(fig, ax)
    ax.scatter(y_test, y_pred, alpha=0.75, s=28, color=ACCENT,
               edgecolors="#e0e7ff", linewidths=0.4)
    mn, mx = min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())
    ax.plot([mn, mx], [mn, mx], "--", color="#ef4444", lw=1.5, label="Perfect prediction")
    ax.set_xlabel("Actual Price ($)")
    ax.set_ylabel("Predicted Price ($)")
    ax.set_title(f"Actual vs Predicted — {model_name}")
    ax.legend(facecolor=PLOT_BG, edgecolor=PLOT_GRID, labelcolor=PLOT_FG, fontsize=7)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


def plot_model_comparison(all_metrics: dict):
    names = list(all_metrics.keys())
    r2_vals = [all_metrics[n]["R²"] for n in names]

    fig, ax = plt.subplots(figsize=(4.5, 2.5))
    _apply_dark_style(fig, ax)
    colors = ["#e74c3c", "#f59e0b", "#4f46e5", "#10b981"]
    bars = ax.barh(names, r2_vals, color=colors, edgecolor=PLOT_BG, linewidth=0.5)
    ax.set_xlabel("R² Score")
    ax.set_title("Model Comparison (R²)")
    ax.set_xlim(0, 1)
    ax.xaxis.grid(True, color=PLOT_GRID, linewidth=0.5, linestyle="--")
    for bar, val in zip(bars, r2_vals):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8, color=PLOT_FG)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=False)
    plt.close(fig)


# ──────────────────────────── main UI ──────────────────────────────
def main():
    st.set_page_config(
        page_title="Boston Housing Predictor",
        page_icon="🏠",
        layout="wide",
    )

    # ---- premium custom CSS (light theme) ----
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }

    /* ── page background ── */
    .stApp {
        background: linear-gradient(150deg, #f0f4ff 0%, #faf5ff 50%, #ecfdf5 100%);
        color: #1e293b;
    }

    /* ── main container ── */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* ── hero banner ── */
    .hero-banner {
        background: linear-gradient(120deg, #4f46e5, #7c3aed, #0ea5e9);
        border-radius: 20px;
        padding: 2.2rem 2.8rem;
        margin-bottom: 1.8rem;
        box-shadow: 0 12px 40px rgba(79,70,229,0.25);
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -50%; right: -10%;
        width: 300px; height: 300px;
        background: rgba(255,255,255,0.07);
        border-radius: 50%;
    }
    .hero-banner h1 {
        font-size: 2.2rem;
        font-weight: 700;
        color: #ffffff;
        margin: 0 0 0.4rem 0;
        text-shadow: 0 2px 8px rgba(0,0,0,0.15);
    }
    .hero-banner p {
        color: rgba(255,255,255,0.82);
        font-size: 0.95rem;
        margin: 0;
    }

    /* ── metric cards ── */
    div[data-testid="stMetric"] {
        background: #ffffff;
        border: 1px solid #e0e7ff;
        border-radius: 14px;
        padding: 1.1rem 1.3rem;
        box-shadow: 0 4px 16px rgba(79,70,229,0.08);
        transition: transform 0.2s, box-shadow 0.2s;
    }
    div[data-testid="stMetric"]:hover {
        transform: translateY(-3px);
        box-shadow: 0 10px 28px rgba(79,70,229,0.16);
    }
    div[data-testid="stMetric"] label {
        color: #6366f1 !important;
        font-weight: 600;
        font-size: 0.82rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
    }
    div[data-testid="stMetricValue"] > div {
        color: #1e293b !important;
        font-size: 1.7rem !important;
        font-weight: 700 !important;
    }

    /* ── prediction result card ── */
    .predict-card {
        background: linear-gradient(135deg, #4f46e5, #7c3aed);
        border-radius: 18px;
        padding: 1.8rem 2rem;
        border: none;
        box-shadow: 0 12px 36px rgba(79,70,229,0.3);
        text-align: center;
    }
    .predict-card .price {
        font-size: 2.8rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.02em;
    }
    .predict-card .label {
        font-size: 0.82rem;
        color: rgba(255,255,255,0.75);
        text-transform: uppercase;
        letter-spacing: 0.12em;
        margin-bottom: 0.4rem;
    }
    .predict-card .model-tag {
        margin-top: 0.6rem;
        font-size: 0.8rem;
        color: rgba(255,255,255,0.65);
        background: rgba(255,255,255,0.12);
        display: inline-block;
        padding: 0.2rem 0.8rem;
        border-radius: 99px;
    }

    /* ── tabs ── */
    div[data-testid="stTabs"] button {
        font-weight: 600;
        color: #64748b;
        border-radius: 10px;
        padding: 0.4rem 0.9rem;
        transition: all 0.2s;
    }
    div[data-testid="stTabs"] button:hover {
        color: #4f46e5;
        background: rgba(79,70,229,0.07);
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: #4f46e5 !important;
        background: rgba(79,70,229,0.1);
        box-shadow: 0 2px 0 #4f46e5;
    }

    /* ── sidebar ── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #ffffff 0%, #f0f4ff 100%);
        border-right: 1px solid #e0e7ff;
    }
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p {
        color: #4f46e5 !important;
    }

    /* ── section header badges ── */
    .section-badge {
        display: inline-block;
        background: linear-gradient(90deg, #4f46e5, #0ea5e9);
        color: white;
        font-size: 0.73rem;
        font-weight: 700;
        padding: 0.25rem 0.9rem;
        border-radius: 99px;
        margin-bottom: 0.7rem;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        box-shadow: 0 2px 8px rgba(79,70,229,0.25);
    }

    /* ── dataframe ── */
    .stDataFrame {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 2px 10px rgba(0,0,0,0.06);
    }

    /* ── divider ── */
    hr {
        border-color: #e0e7ff !important;
    }

    /* ── sliders accent ── */
    div[data-testid="stSlider"] > div > div > div[role="slider"] {
        background: #4f46e5;
    }
    </style>""", unsafe_allow_html=True)

    # ---- hero header ----
    st.markdown("""
    <div class="hero-banner">
        <h1>🏠 Boston Housing Price Predictor</h1>
        <p>Trained on the same pipeline as <strong>boston_housing_model.ipynb</strong> &mdash;
        4 models &bull; 3 features (RM, LSTAT, PTRATIO) &bull; Target: MEDV</p>
    </div>
    """, unsafe_allow_html=True)

    # ---- sidebar: model picker ----
    st.sidebar.markdown("## ⚙️ Settings")
    st.sidebar.markdown("---")
    selected_model_name = st.sidebar.selectbox("🤖 Active Model", MODEL_NAMES, index=2)
    st.sidebar.markdown("---")
    st.sidebar.markdown("""
    <small style='color:#6b7280'>
    Adjust the slider above to switch between trained models. All models are trained on the same 80/20 split.
    </small>""", unsafe_allow_html=True)

    df = load_data()
    models, all_metrics, (X_test, y_test) = train_all_models()
    model = models[selected_model_name]
    metrics = all_metrics[selected_model_name]

    # ---- tabs ----
    tab_predict, tab_eda, tab_perf, tab_imp = st.tabs(
        ["🔮 Predict", "📊 Data Explorer", "📈 Model Performance", "🧩 Feature Importance"]
    )

    # ======================= PREDICT TAB ==========================
    with tab_predict:
        st.markdown('<span class="section-badge">🔮 Price Estimator</span>', unsafe_allow_html=True)
        st.markdown("#### Adjust the house features below")

        c1, c2, c3 = st.columns(3)
        rm = c1.slider(
            "🛏 RM — Avg. rooms",
            min_value=float(df["RM"].min()),
            max_value=float(df["RM"].max()),
            value=6.0, step=0.05,
        )
        lstat = c2.slider(
            "📉 LSTAT — % lower-status",
            min_value=float(df["LSTAT"].min()),
            max_value=float(df["LSTAT"].max()),
            value=10.0, step=0.1,
        )
        ptratio = c3.slider(
            "🏫 PTRATIO — Pupil-teacher ratio",
            min_value=float(df["PTRATIO"].min()),
            max_value=float(df["PTRATIO"].max()),
            value=15.0, step=0.1,
        )

        input_df = pd.DataFrame([{"RM": rm, "LSTAT": lstat, "PTRATIO": ptratio}])
        prediction = model.predict(input_df)[0]

        st.divider()
        col_left, col_right = st.columns([1, 2])
        with col_left:
            st.markdown(f"""
            <div class="predict-card">
                <div class="label">💰 Estimated Price</div>
                <div class="price">${prediction:,.0f}</div>
                <div class="model-tag">Model: {selected_model_name}</div>
            </div>
            """, unsafe_allow_html=True)
        with col_right:
            st.markdown("##### 📋 Your inputs")
            st.dataframe(input_df, hide_index=True, use_container_width=True)

    # ======================= EDA TAB ==============================
    with tab_eda:
        st.markdown('<span class="section-badge">📊 Exploratory Data Analysis</span>', unsafe_allow_html=True)
        st.markdown("#### Dataset statistical summary")
        st.dataframe(df.describe(), use_container_width=True)

        st.divider()
        st.markdown("#### Feature distributions")
        plot_distributions(df)

        st.divider()
        st.markdown("#### Feature vs Price scatter plots")
        plot_feature_scatter(df)

        st.divider()
        st.markdown("#### Correlation heatmap")
        plot_correlation_heatmap(df)

    # ======================= PERFORMANCE TAB ======================
    with tab_perf:
        st.markdown('<span class="section-badge">📈 Model Performance</span>', unsafe_allow_html=True)
        st.markdown(f"#### Metrics for **{selected_model_name}**")
        m1, m2, m3 = st.columns(3)
        m1.metric("R² Score", f"{metrics['R²']:.4f}")
        m2.metric("RMSE", f"${metrics['RMSE']:,.0f}")
        m3.metric("MAE", f"${metrics['MAE']:,.0f}")

        st.divider()
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("**📍 Actual vs Predicted**")
            plot_actual_vs_predicted(model, X_test, y_test, selected_model_name)
        with col2:
            st.markdown("**🏆 All models — R² comparison**")
            plot_model_comparison(all_metrics)

        st.divider()
        st.markdown("#### Full metrics table")
        metrics_df = pd.DataFrame(all_metrics).T
        metrics_df["RMSE"] = metrics_df["RMSE"].map(lambda x: f"${x:,.0f}")
        metrics_df["MAE"] = metrics_df["MAE"].map(lambda x: f"${x:,.0f}")
        metrics_df["R²"] = metrics_df["R²"].map(lambda x: f"{x:.4f}")
        st.dataframe(metrics_df, use_container_width=True)

    # ======================= FEATURE IMPORTANCE TAB ===============
    with tab_imp:
        st.markdown('<span class="section-badge">🧩 Feature Importance</span>', unsafe_allow_html=True)
        st.markdown(f"#### Which features matter most? — {selected_model_name}")
        
        col1, col2 = st.columns([1.2, 1])
        with col1:
            plot_feature_importance(model, selected_model_name)
        with col2:
            st.markdown("#### 📖 Feature Descriptions")
            st.markdown("<br>", unsafe_allow_html=True)
            for feat, desc in FEATURE_DESCRIPTIONS.items():
                st.markdown(f"""
                <div style='background:#ffffff;
                             border-left:3px solid #4f46e5;
                             border-radius:10px;
                             padding:0.65rem 1rem;
                             margin-bottom:0.5rem;
                             box-shadow:0 2px 8px rgba(79,70,229,0.08)'>
                    <strong style='color:#4f46e5'>{feat}</strong><br>
                    <span style='color:#475569;font-size:0.9rem'>{desc}</span>
                </div>""", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
