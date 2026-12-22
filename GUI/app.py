import os
import subprocess
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Movie Rating Predictor",
    page_icon="🎬",
    layout="centered"
)

# Simple, clean custom styling (won't affect model logic)
st.markdown("""
    <style>
        .main-title {
            text-align: center;
            font-size: 2.3rem;
            font-weight: 800;
            margin-bottom: 0.2rem;
            background: linear-gradient(90deg, #E50914, #FF6B6B);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
        }
        .subtitle {
            text-align: center;
            color: #6c757d;
            font-size: 1rem;
            margin-bottom: 1.5rem;
        }
        .result-card {
            background: linear-gradient(135deg, #1e1e2f 0%, #2a2a40 100%);
            color: white;
            padding: 1.8rem;
            border-radius: 16px;
            text-align: center;
            box-shadow: 0 8px 24px rgba(0,0,0,0.15);
            margin-top: 1rem;
            margin-bottom: 1rem;
        }
        .result-score {
            font-size: 3rem;
            font-weight: 800;
            color: #FFD700;
            margin: 0.2rem 0;
        }
        .result-label {
            font-size: 0.95rem;
            letter-spacing: 1px;
            text-transform: uppercase;
            color: #b0b3c6;
        }
    </style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_artifacts():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(base_dir, "movie_rating_models.pkl")
    if not os.path.exists(model_path):
        train_script = os.path.join(base_dir, "train_model.py")
        subprocess.run([sys.executable, train_script], cwd=base_dir, check=True)
    return joblib.load(model_path)

data = load_artifacts()

st.markdown('<div class="main-title">🎬 Movie Rating Predictor</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Data Analysis Project • Random Forest Regression Model</div>', unsafe_allow_html=True)

# Scenario selection inside a clean container
with st.container(border=True):
    st.markdown("##### 1. Choose Prediction Scenario")
    scenario = st.radio(
        "Scenario",
        ["Pre-release (Before Release)", "Post-release (After Release)"],
        horizontal=True,
        label_visibility="collapsed"
    )

# Movie details inside a clean container
with st.container(border=True):
    st.markdown("##### 2. Movie Details")
    col1, col2 = st.columns(2)
    with col1:
        runtime = st.slider("⏱️ Runtime (minutes)", min_value=60, max_value=240, value=110, step=1)
    with col2:
        release_year = st.slider("📅 Release Year", min_value=1915, max_value=2017, value=2005, step=1)

    st.markdown("**🎭 Select Genres**")
    g_col1, g_col2, g_col3, g_col4, g_col5 = st.columns(5)
    action = g_col1.checkbox("Action")
    comedy = g_col2.checkbox("Comedy")
    drama = g_col3.checkbox("Drama")
    history = g_col4.checkbox("History")
    horror = g_col5.checkbox("Horror")

is_post = scenario.startswith("Post-release")
if is_post:
    with st.container(border=True):
        st.markdown("##### 3. Post-release Performance")
        p_col1, p_col2, p_col3 = st.columns(3)
        popularity = p_col1.number_input("🔥 Popularity", min_value=0.0, max_value=600.0, value=12.0, step=0.5)
        revenue = p_col2.number_input("💰 Revenue ($)", min_value=1000, max_value=3_000_000_000, value=50_000_000, step=1_000_000)
        log_roi = p_col3.number_input("📈 Log ROI", min_value=-5.0, max_value=10.0, value=0.8, step=0.1)

st.write("")
if st.button("✨ Predict Movie Rating", type="primary", use_container_width=True):
    if is_post:
        features = data["post_features"]
        values = [[runtime, release_year, int(action), int(comedy), int(drama), int(history), int(horror), popularity, revenue, log_roi]]
        model = data["post_model"]
        mae = data["post_mae"]
        r2 = data["post_r2"]
        mode_text = "Post-release Model"
    else:
        features = data["pre_features"]
        values = [[runtime, release_year, int(action), int(comedy), int(drama), int(history), int(horror)]]
        model = data["pre_model"]
        mae = data["pre_mae"]
        r2 = data["pre_r2"]
        mode_text = "Pre-release Model"

    row = pd.DataFrame(values, columns=features)
    pred = float(np.clip(model.predict(row)[0], 0, 10))
    stars_count = int(round(pred / 2))
    stars = "⭐" * stars_count

    st.markdown(f"""
        <div class="result-card">
            <div class="result-label">{mode_text} Prediction</div>
            <div class="result-score">{pred:.1f} <span style="font-size:1.5rem; color:#d1d5db;">/ 10</span></div>
            <div style="font-size:1.3rem;">{stars}</div>
        </div>
    """, unsafe_allow_html=True)

    st.progress(pred / 10.0)

    m1, m2, m3 = st.columns(3)
    m1.metric("Predicted Score", f"{pred:.2f} / 10")
    m2.metric("Typical Error (MAE)", f"± {mae:.2f}")
    m3.metric("Model R² (Test)", f"{r2:.3f}")

    if not is_post:
        st.caption("ℹ️ Note: Pre-release predictions are rough estimates based only on information known before launch.")