"""Smart Attendance Command Center: streamlit run app.py"""
import io
import pickle
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

import config
import db
from ensemble import EnsembleModel  # noqa: F401 (needed to unpickle)

st.set_page_config(
    page_title="Smart Attendance | AI Command Center",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2rem; }
    .hero-box {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%);
        padding: 1.3rem 1.6rem;
        border-radius: 14px;
        color: #f8fafc;
        margin-bottom: 1.2rem;
        border: 1px solid rgba(148, 163, 184, 0.25);
    }
    .hero-box h1 { margin: 0; font-size: 1.75rem; font-weight: 700; color: #ffffff; }
    .hero-box p { margin: 0.35rem 0 0 0; font-size: 0.95rem; color: #cbd5e1; }
    .status-pill {
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: rgba(34, 197, 94, 0.18);
        color: #4ade80;
        border: 1px solid rgba(74, 222, 128, 0.4);
        margin-right: 0.4rem;
    }
    div[data-testid="stMetric"] {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.2);
        padding: 0.85rem 1rem;
        border-radius: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

db.init()


def load_pkg():
    if not config.MODEL_FILE.exists():
        return None
    try:
        with open(config.MODEL_FILE, "rb") as f:
            return pickle.load(f)
    except Exception:
        return None


pkg = load_pkg()
sessions = db.list_sessions()
students = db.students_df()
unknowns = db.unknown_df()

# --- Sidebar Control Center ---
with st.sidebar:
    st.markdown("## 🎛️ Control Center")

    st.markdown("### 🎥 Live Attendance")
    course_name = st.text_input("Course Name", value="Machine Learning")
    c_cam, c_scale = st.columns(2)
    cam_idx = c_cam.number_input("Camera ID", min_value=0, max_value=5, value=0, step=1)
    scale_val = c_scale.selectbox("Scale", [0.5, 0.75, 1.0], index=1)
    use_liveness = st.toggle("Anti-Spoofing (Blink Liveness)", value=True)

    if st.button("🚀 Launch Live Camera", use_container_width=True, type="primary"):
        if pkg is None:
            st.error("Train the model first before launching the camera.")
        else:
            cmd = [
                sys.executable, str(config.ROOT / "live.py"),
                "--course", course_name.strip() or "General",
                "--camera", str(int(cam_idx)),
                "--scale", str(scale_val),
            ]
            if use_liveness:
                cmd.append("--liveness")
            subprocess.Popen(cmd, cwd=str(config.ROOT))
            st.success("Camera launched! Press 'q' in the camera window to end the session, then click Refresh.")

    if st.button("🔄 Refresh Dashboard", use_container_width=True):
        st.rerun()

    st.divider()

    st.markdown("### 🎯 Threshold Calibration")
    if pkg is not None:
        cur_thr = float(pkg.get("threshold", config.DEFAULT_THRESHOLD))
        new_thr = st.slider("Open-Set Threshold", 0.30, 0.99, cur_thr, 0.01)
        if st.button("💾 Save Threshold", use_container_width=True):
            pkg["threshold"] = float(new_thr)
            with open(config.MODEL_FILE, "wb") as f:
                pickle.dump(pkg, f)
            st.success(f"Threshold updated to {new_thr:.2f}")
            st.rerun()
    else:
        st.warning("No trained model found.")

    st.divider()

    st.markdown("### 👤 Enroll & Retrain")
    new_student = st.text_input("New Student Name", placeholder="e.g. ahmed_ali")
    if st.button("📸 Capture Photos (collect.py)", use_container_width=True):
        clean_name = new_student.strip().replace(" ", "_")
        if not clean_name:
            st.warning("Enter a student name first.")
        else:
            subprocess.Popen(
                [sys.executable, str(config.ROOT / "collect.py"), clean_name],
                cwd=str(config.ROOT),
            )
            st.info(f"Camera opened for '{clean_name}'. Press SPACE for each pose.")

    col_fast, col_full = st.columns(2)
    if col_fast.button("⚡ Quick Train", use_container_width=True, help="Extract + 3-fold train without open-set"):
        with st.spinner("Extracting embeddings & training..."):
            r1 = subprocess.run([sys.executable, str(config.ROOT / "extract.py")],
                                cwd=str(config.ROOT), capture_output=True, text=True)
            r2 = subprocess.run([sys.executable, str(config.ROOT / "train.py"), "--folds", "3", "--no-openset"],
                                cwd=str(config.ROOT), capture_output=True, text=True)
        if r1.returncode == 0 and r2.returncode == 0:
            st.success("Model updated successfully!")
            with st.expander("View Logs"):
                st.code(r1.stdout + "\n" + r2.stdout)
            st.rerun()
        else:
            st.error("Training failed.")
            st.code((r1.stderr or "") + "\n" + (r2.stderr or ""))

    if col_full.button("📊 Full Train", use_container_width=True, help="Full CV + Open-Set Calibration + Reports"):
        with st.spinner("Running full pipeline & reports..."):
            r1 = subprocess.run([sys.executable, str(config.ROOT / "extract.py")],
                                cwd=str(config.ROOT), capture_output=True, text=True)
            r2 = subprocess.run([sys.executable, str(config.ROOT / "train.py")],
                                cwd=str(config.ROOT), capture_output=True, text=True)
        if r1.returncode == 0 and r2.returncode == 0:
            st.success("Full training & reports complete!")
            with st.expander("View Logs"):
                st.code(r1.stdout + "\n" + r2.stdout)
            st.rerun()
        else:
            st.error("Training failed.")
            st.code((r1.stderr or "") + "\n" + (r2.stderr or ""))

# --- Hero Header ---
mode_label = pkg["mode"].upper() if pkg else "NOT TRAINED"
thr_label = f"{pkg['threshold']:.2f}" if pkg else "N/A"
n_enrolled = len(pkg["label_encoder"].classes_) if pkg else len(students)

st.markdown(
    f"""
    <div class="hero-box">
        <h1>🎓 Smart Attendance System — AI Command Center</h1>
        <p>Open-Set Face Recognition • Stacking Ensemble (kNN + Random Forest + MLP) • EAR Blink Anti-Spoofing</p>
        <div style="margin-top:0.75rem;">
            <span class="status-pill">MODEL: {mode_label}</span>
            <span class="status-pill">THRESHOLD: {thr_label}</span>
            <span class="status-pill">ENROLLED: {n_enrolled}</span>
            <span class="status-pill">SESSIONS: {len(sessions)}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Main Tabs ---
tabs = st.tabs([
    "📋 Attendance & Export",
    "📈 Analytics",
    f"🚨 Security Alerts ({len(unknowns)})",
    "🤖 Model Performance",
])

with tabs[0]:
    if sessions.empty:
        st.info("No sessions recorded yet. Click **Launch Live Camera** in the sidebar to start your first session.")
    else:
        label = sessions.apply(lambda r: f"Session #{r.id}  |  {r.course}  |  {r.started_at}", axis=1)
        pick = st.selectbox("Select Lecture Session", label)
        sid = int(sessions.loc[label == pick, "id"].iloc[0])
        att = db.attendance_df(sid)
        absent = sorted(set(students["name"]) - set(att["student"]))

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Present Students", len(att))
        c2.metric("Absent Students", len(absent))
        c3.metric("Attendance Rate", f"{len(att) / max(len(students), 1):.0%}")
        c4.metric("Unknown Detections", len(db.unknown_df(sid)))

        left, right = st.columns([2, 1])
        with left:
            st.subheader("Present Log (with Ensemble Votes)")
            st.dataframe(att, use_container_width=True, hide_index=True)
        with right:
            st.subheader("Absent List")
            st.dataframe(pd.DataFrame({"student": absent}), use_container_width=True, hide_index=True)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as xw:
            att.to_excel(xw, sheet_name="Present", index=False)
            pd.DataFrame({"student": absent}).to_excel(xw, sheet_name="Absent", index=False)
        st.download_button(
            "📥 Export Session Report (Excel)",
            buf.getvalue(),
            file_name=f"attendance_session_{sid}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
        )

with tabs[1]:
    allatt = db.all_attendance_df()
    if allatt.empty:
        st.info("No attendance records yet.")
    else:
        n_sessions = max(len(sessions), 1)
        rate = (allatt.groupby("student")["session_id"].nunique() / n_sessions).sort_values(ascending=False)
        a1, a2 = st.columns(2)
        with a1:
            st.subheader("Attendance Rate per Student")
            st.bar_chart(rate)
        with a2:
            st.subheader("Attendance Trend per Session")
            st.bar_chart(sessions.set_index("id")["present"])

with tabs[2]:
    if unknowns.empty:
        st.success("No unknown persons detected yet.")
    else:
        st.subheader("Unknown Faces Gallery (Latest 12 Alerts)")
        snaps = [
            (row["timestamp"], row["confidence"], row["snapshot"])
            for _, row in unknowns.head(12).iterrows()
            if row["snapshot"] and Path(row["snapshot"]).exists()
        ]
        if snaps:
            cols = st.columns(4)
            for idx, (ts, conf, path) in enumerate(snaps):
                with cols[idx % 4]:
                    st.image(str(path), use_container_width=True, caption=f"{ts} | conf: {conf:.2f}")
        st.subheader("Full Unknown Detection Log")
        st.dataframe(unknowns, use_container_width=True, hide_index=True)

with tabs[3]:
    csv_path = config.REPORT_DIR / "model_comparison.csv"
    if csv_path.exists():
        df_cmp = pd.read_csv(csv_path).round(4)
        st.subheader("Grouped Cross-Validation Benchmark (Original Photos Only)")
        st.dataframe(df_cmp, use_container_width=True, hide_index=True)

        g1, g2 = st.columns(2)
        p_cmp = config.REPORT_DIR / "model_comparison.png"
        p_thr = config.REPORT_DIR / "threshold_calibration.png"
        p_cm = config.REPORT_DIR / "confusion_matrix.png"
        if p_cmp.exists():
            g1.image(str(p_cmp), caption="Model Comparison (CV Accuracy & Std)", use_container_width=True)
        if p_thr.exists():
            g2.image(str(p_thr), caption="Open-Set Threshold Calibration (Leave-One-Student-Out)", use_container_width=True)
        if p_cm.exists():
            st.image(str(p_cm), caption="Ensemble Confusion Matrix", width=700)
    else:
        st.info("No evaluation reports found yet. Click **Full Train** in the sidebar to generate all charts.")
