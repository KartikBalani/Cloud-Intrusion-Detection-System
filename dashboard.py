# =============================================================================
# dashboard.py — Streamlit Interactive Dashboard
# Run with:  streamlit run dashboard.py
# =============================================================================

import streamlit as st
import numpy as np
import pickle
import pandas as pd
from pathlib import Path
from response_engine import handle_detection, load_event_log, SEVERITY_MAP

# ---- Page configuration ----
st.set_page_config(
    page_title = "NSL-KDD Intrusion Detection System",
    page_icon  = "🛡️",
    layout     = "wide",
)

# ---- Custom CSS ----
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background-color: #0f172a; color: #e2e8f0; }
section[data-testid="stSidebar"] { background-color: #1e293b !important; }
.card {
    background: #1e293b;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 20px 24px;
    margin-bottom: 12px;
}
.badge-none   { background:#166534; color:#bbf7d0; padding:4px 12px; border-radius:20px; font-weight:600; }
.badge-low    { background:#854d0e; color:#fef08a; padding:4px 12px; border-radius:20px; font-weight:600; }
.badge-medium { background:#9a3412; color:#fed7aa; padding:4px 12px; border-radius:20px; font-weight:600; }
.badge-high   { background:#7f1d1d; color:#fca5a5; padding:4px 12px; border-radius:20px; font-weight:600; }
.stButton > button {
    background: linear-gradient(135deg, #3b82f6, #6366f1) !important;
    color: white !important; border: none !important;
    border-radius: 8px !important; font-weight: 600 !important;
    padding: 10px 28px !important; width: 100% !important;
}
.stNumberInput input { background: #0f172a !important; color: #e2e8f0 !important; border: 1px solid #475569 !important; }
label { color: #94a3b8 !important; font-size: 0.82rem !important; }
</style>
""", unsafe_allow_html=True)


# ---- Load model ----
@st.cache_resource(show_spinner=False)
def load_model():
    path = Path("models/ids_model.pkl")
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


# ---- Severity badge HTML ----
def severity_badge(severity):
    cls = {"None": "none", "Low": "low", "Medium": "medium", "High": "high"}
    c = cls.get(severity, "high")
    return f'<span class="badge-{c}">{severity}</span>'


# ---- Header ----
st.markdown("""
<div style="padding:16px 0 8px 0">
  <p style="color:#38bdf8;font-size:0.75rem;letter-spacing:0.15em;text-transform:uppercase;margin:0">
    Machine Learning · Network Security · Cloud Computing
  </p>
  <h1 style="margin:4px 0 0 0; font-size:2.2rem; font-weight:700;">
    🛡️ NSL-KDD Intrusion Detection System
  </h1>
  <p style="color:#64748b;margin-top:6px;">
    Binary Tree SVM + XGBoost Feature Selection + Crow Search Algorithm
  </p>
</div>
""", unsafe_allow_html=True)
st.divider()

bundle = load_model()

if bundle is None:
    st.error("No trained model found. Please run `python train.py KDDTrain+.txt` first.")
    st.code("python train.py KDDTrain+.txt --fast   # quick demo\n"
            "python train.py KDDTrain+.txt           # full CSA training")
    st.stop()

processor  = bundle["processor"]
selector   = bundle["selector"]
classifier = bundle["classifier"]
feat_names = selector.get_selected_names()

# ---- Sidebar ----
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    container_id = st.text_input(
        "Docker Container ID (optional)",
        placeholder="e.g. a1b2c3d4e5f6",
        help="If provided, HIGH severity detections will isolate this container."
    )
    st.divider()
    st.markdown("### 🏷️ Attack Categories")
    for label, colour, desc in [
        ("Normal", "#4ade80", "Legitimate network traffic"),
        ("Probe",  "#facc15", "Scanning / reconnaissance"),
        ("DoS",    "#fb923c", "Denial of Service flooding"),
        ("R2L",    "#f87171", "Remote to Local break-in"),
    ]:
        st.markdown(
            f'<span style="color:{colour}">●</span> '
            f'<b style="color:{colour}">{label}</b>'
            f' — <span style="color:#64748b;font-size:0.85rem;">{desc}</span>',
            unsafe_allow_html=True
        )
    st.divider()
    st.markdown("### 📊 Selected Features")
    st.caption(f"{len(feat_names)} features chosen by XGBoost")
    for i, name in enumerate(feat_names, 1):
        st.markdown(f'<span style="color:#475569;font-size:0.78rem;">{i}. {name}</span>',
                    unsafe_allow_html=True)

# ---- Main Layout ----
left, right = st.columns([3, 2], gap="large")

with left:
    st.markdown("### 📥 Enter Network Traffic Features")
    st.caption("Values from one connection record in NSL-KDD format.")

    # Fallback defaults (used only on very first page load before any preset is clicked)
    DEFAULTS = {
        "duration": 0.0, "protocol_type": 1.0, "service": 0.0, "flag": 1.0,
        "src_bytes": 181.0, "dst_bytes": 5450.0, "land": 0.0,
        "wrong_fragment": 0.0, "urgent": 0.0, "hot": 0.0,
        "num_failed_logins": 0.0, "logged_in": 1.0, "num_compromised": 0.0,
        "root_shell": 0.0, "su_attempted": 0.0, "num_root": 0.0,
        "num_file_creations": 0.0, "num_shells": 0.0, "num_access_files": 0.0,
        "num_outbound_cmds": 0.0, "is_host_login": 0.0, "is_guest_login": 0.0,
        "count": 8.0, "srv_count": 8.0, "serror_rate": 0.0,
        "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
        "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
        "dst_host_count": 9.0, "dst_host_srv_count": 9.0,
        "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
        "dst_host_same_src_port_rate": 0.11, "dst_host_srv_diff_host_rate": 0.0,
        "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
        "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
    }

    # ----------------------------------------------------------------
    # Full preset values — every feature is specified so the inputs
    # always reflect a realistic traffic profile for each category
    # ----------------------------------------------------------------
    PRESETS = {
        "Normal": {
            "duration": 0.0, "protocol_type": 1.0, "service": 0.0, "flag": 1.0,
            "src_bytes": 181.0, "dst_bytes": 5450.0, "land": 0.0,
            "wrong_fragment": 0.0, "urgent": 0.0, "hot": 0.0,
            "num_failed_logins": 0.0, "logged_in": 1.0, "num_compromised": 0.0,
            "root_shell": 0.0, "su_attempted": 0.0, "num_root": 0.0,
            "num_file_creations": 0.0, "num_shells": 0.0, "num_access_files": 0.0,
            "num_outbound_cmds": 0.0, "is_host_login": 0.0, "is_guest_login": 0.0,
            "count": 8.0, "srv_count": 8.0, "serror_rate": 0.0,
            "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 9.0, "dst_host_srv_count": 9.0,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 0.11, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        },
        "DoS": {
            "duration": 0.0, "protocol_type": 2.0, "service": 0.0, "flag": 0.0,
            "src_bytes": 0.0, "dst_bytes": 0.0, "land": 0.0,
            "wrong_fragment": 0.0, "urgent": 0.0, "hot": 0.0,
            "num_failed_logins": 0.0, "logged_in": 0.0, "num_compromised": 0.0,
            "root_shell": 0.0, "su_attempted": 0.0, "num_root": 0.0,
            "num_file_creations": 0.0, "num_shells": 0.0, "num_access_files": 0.0,
            "num_outbound_cmds": 0.0, "is_host_login": 0.0, "is_guest_login": 0.0,
            "count": 511.0, "srv_count": 511.0, "serror_rate": 1.0,
            "srv_serror_rate": 1.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 255.0, "dst_host_srv_count": 255.0,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 1.0, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 1.0, "dst_host_srv_serror_rate": 1.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        },
        "Probe": {
            "duration": 0.0, "protocol_type": 0.0, "service": 0.0, "flag": 1.0,
            "src_bytes": 0.0, "dst_bytes": 0.0, "land": 0.0,
            "wrong_fragment": 0.0, "urgent": 0.0, "hot": 0.0,
            "num_failed_logins": 0.0, "logged_in": 0.0, "num_compromised": 0.0,
            "root_shell": 0.0, "su_attempted": 0.0, "num_root": 0.0,
            "num_file_creations": 0.0, "num_shells": 0.0, "num_access_files": 0.0,
            "num_outbound_cmds": 0.0, "is_host_login": 0.0, "is_guest_login": 0.0,
            "count": 300.0, "srv_count": 4.0, "serror_rate": 0.0,
            "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 0.02, "diff_srv_rate": 0.8, "srv_diff_host_rate": 0.5,
            "dst_host_count": 255.0, "dst_host_srv_count": 4.0,
            "dst_host_same_srv_rate": 0.02, "dst_host_diff_srv_rate": 0.9,
            "dst_host_same_src_port_rate": 0.0, "dst_host_srv_diff_host_rate": 0.5,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        },
        "R2L": {
            "duration": 1.0, "protocol_type": 1.0, "service": 2.0, "flag": 1.0,
            "src_bytes": 2000.0, "dst_bytes": 1200.0, "land": 0.0,
            "wrong_fragment": 0.0, "urgent": 0.0, "hot": 2.0,
            "num_failed_logins": 3.0, "logged_in": 1.0, "num_compromised": 5.0,
            "root_shell": 0.0, "su_attempted": 0.0, "num_root": 0.0,
            "num_file_creations": 0.0, "num_shells": 0.0, "num_access_files": 1.0,
            "num_outbound_cmds": 0.0, "is_host_login": 0.0, "is_guest_login": 0.0,
            "count": 1.0, "srv_count": 1.0, "serror_rate": 0.0,
            "srv_serror_rate": 0.0, "rerror_rate": 0.0, "srv_rerror_rate": 0.0,
            "same_srv_rate": 1.0, "diff_srv_rate": 0.0, "srv_diff_host_rate": 0.0,
            "dst_host_count": 1.0, "dst_host_srv_count": 1.0,
            "dst_host_same_srv_rate": 1.0, "dst_host_diff_srv_rate": 0.0,
            "dst_host_same_src_port_rate": 1.0, "dst_host_srv_diff_host_rate": 0.0,
            "dst_host_serror_rate": 0.0, "dst_host_srv_serror_rate": 0.0,
            "dst_host_rerror_rate": 0.0, "dst_host_srv_rerror_rate": 0.0,
        },
    }

    # Quick-fill preset buttons
    # FIX: write values directly into st.session_state using the same keys
    # as the number_input widgets (f"f_{name}"). This is the only reliable
    # way to update number_input values programmatically in Streamlit.
    st.markdown("**Quick presets:**")
    q1, q2, q3, q4 = st.columns(4)
    if q1.button("✅ Normal"): 
        for name in feat_names:
            st.session_state[f"f_{name}"] = float(PRESETS["Normal"].get(name, DEFAULTS.get(name, 0.0)))
    if q2.button("🔶 DoS"):
        for name in feat_names:
            st.session_state[f"f_{name}"] = float(PRESETS["DoS"].get(name, DEFAULTS.get(name, 0.0)))
    if q3.button("⚠️ Probe"):
        for name in feat_names:
            st.session_state[f"f_{name}"] = float(PRESETS["Probe"].get(name, DEFAULTS.get(name, 0.0)))
    if q4.button("🚨 R2L"):
        for name in feat_names:
            st.session_state[f"f_{name}"] = float(PRESETS["R2L"].get(name, DEFAULTS.get(name, 0.0)))

    # Input grid — 2 columns, only show selected features
    # No default= needed here since session_state already holds the value
    values = {}
    col_a, col_b = st.columns(2)
    for i, name in enumerate(feat_names):
        # Set initial value only if not already in session_state
        if f"f_{name}" not in st.session_state:
            st.session_state[f"f_{name}"] = float(DEFAULTS.get(name, 0.0))
        with (col_a if i % 2 == 0 else col_b):
            values[name] = st.number_input(name, key=f"f_{name}", step=1.0)

    st.markdown("<br>", unsafe_allow_html=True)
    run_btn = st.button("🔍  Analyze This Traffic Record", use_container_width=True)

with right:
    st.markdown("### 🔔 Detection Result")

    if run_btn:
        # Build the full 41-feature vector, put selected features back in place
        n_all  = processor.scaler.mean_.shape[0]
        x_full = np.zeros(n_all)
        for i, idx in enumerate(selector.selected_idx):
            x_full[idx] = values[feat_names[i]]

        # Scale and select
        x_scaled   = processor.scaler.transform(x_full.reshape(1, -1))
        x_selected = selector.transform(x_scaled)

        # Predict
        prediction = classifier.predict_single(x_selected[0])
        severity, action = handle_detection(
            prediction,
            container_id=container_id if container_id else None
        )

        # Display
        colour_map = {
            "Normal": "#4ade80", "Probe": "#facc15",
            "DoS": "#fb923c",    "R2L":   "#f87171"
        }
        clr = colour_map.get(prediction, "#94a3b8")
        icon = {"Normal": "✅", "Probe": "⚠️", "DoS": "🔶", "R2L": "🚨"}.get(prediction, "ℹ️")

        st.markdown(f"""
        <div class="card" style="border-color:{clr}40; text-align:center;">
          <div style="font-size:3rem">{icon}</div>
          <div style="font-size:0.7rem;color:#64748b;letter-spacing:0.12em;text-transform:uppercase;margin:8px 0 4px">
            Traffic Classification
          </div>
          <div style="font-size:2.5rem;font-weight:700;color:{clr}">{prediction}</div>
        </div>
        """, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        c1.markdown(f"""
        <div class="card" style="text-align:center">
          <div style="font-size:0.7rem;color:#64748b;letter-spacing:0.1em;text-transform:uppercase">Severity</div>
          <div style="margin-top:8px">{severity_badge(severity)}</div>
        </div>""", unsafe_allow_html=True)

        c2.markdown(f"""
        <div class="card" style="text-align:center">
          <div style="font-size:0.7rem;color:#64748b;letter-spacing:0.1em;text-transform:uppercase">Action Taken</div>
          <div style="margin-top:8px;font-size:0.85rem;color:{clr}">{action.split("—")[0].strip()}</div>
        </div>""", unsafe_allow_html=True)

        # Advice text
        advice = {
            "Normal" : "This connection record matches normal traffic patterns. No further action required.",
            "Probe"  : "Reconnaissance activity detected. Recommend reviewing firewall rules and enabling enhanced logging.",
            "DoS"    : "Denial of Service patterns detected. Consider rate limiting and blocking the source IP range.",
            "R2L"    : "Remote-to-Local attack detected. Container isolation has been triggered to contain the breach.",
        }
        st.info(advice.get(prediction, ""))

    else:
        st.markdown("""
        <div class="card" style="text-align:center;padding:60px 20px">
          <div style="font-size:2.5rem;margin-bottom:12px">🛡️</div>
          <div style="color:#475569">
            Enter feature values and click<br>
            <b style="color:#38bdf8">Analyze This Traffic Record</b>
          </div>
        </div>
        """, unsafe_allow_html=True)

# ---- Detection Log ----
st.divider()
st.markdown("### 📋 Detection Event Log")
log = load_event_log()
if log:
    df_log = pd.DataFrame(log)
    st.dataframe(df_log[::-1], use_container_width=True, height=220)
    if st.button("Clear Log"):
        import os
        if os.path.exists("detection_log.csv"):
            os.remove("detection_log.csv")
        st.rerun()
else:
    st.caption("No events logged yet. Run an analysis above.")

# ---- Architecture explainer ----
st.divider()
with st.expander("📖 How the system works", expanded=False):
    st.markdown("""
    **Pipeline summary:**

    1. **Data Processor** — loads the NSL-KDD CSV (no header), fills missing values, label-encodes
       the three categorical columns (`protocol_type`, `service`, `flag`), maps 38 attack names
       to 4 categories, and normalizes all features with StandardScaler.

    2. **Feature Selector** — trains an XGBoost classifier on all 41 features and ranks them by
       average gain. Only the top 20 features are kept, reducing noise and speeding up the SVM.

    3. **Crow Search Algorithm** — treats each (C, gamma) pair as a crow's position.
       Crows fly toward each other's best remembered positions over 30 iterations, converging
       on the parameter combination that maximizes 3-fold cross-validation accuracy.

    4. **Binary Tree SVM** — three RBF-kernel SVMs in sequence:
       - SVM1 asks "Normal or Attack?"
       - SVM2 (for attacks only) asks "DoS or Probe/R2L?"
       - SVM3 (for Probe/R2L only) asks "Probe or R2L?"

    5. **Response Engine** — maps the final label to a severity level, logs the event,
       and triggers Docker container isolation for HIGH severity detections.
    """)
