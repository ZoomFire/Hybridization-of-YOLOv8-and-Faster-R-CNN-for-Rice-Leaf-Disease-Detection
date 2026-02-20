import streamlit as st
from ultralytics import YOLO
from pathlib import Path
import tempfile

from risk_advisory import (
    severity_from_confidence,
    risk_level,
    ADVISORY
)

from gradcam import generate_gradcam


# ============================
# SESSION STATE INIT (CRITICAL)
# ============================
if "image_path" not in st.session_state:
    st.session_state.image_path = None

if "analyzed" not in st.session_state:
    st.session_state.analyzed = False

if "show_cam" not in st.session_state:
    st.session_state.show_cam = False


# ============================
# PAGE CONFIG
# ============================
st.set_page_config(page_title="AgroGuard-X", layout="centered")
st.title("🌾 AgroGuard-X : Rice Disease Risk & Advisory System")

st.write(
    "Upload a rice leaf image to detect disease, severity, risk level, "
    "treatment advisory, and explainability (Grad-CAM)."
)


# ============================
# MODEL CONFIG
# ============================
MODEL_DIR = Path("runs/classify")


def get_latest_model():
    if not MODEL_DIR.exists():
        return None

    train_dirs = sorted(
        [d for d in MODEL_DIR.iterdir() if d.is_dir() and d.name.startswith("train")],
        key=lambda x: x.stat().st_mtime,
        reverse=True
    )

    for d in train_dirs:
        best = d / "weights" / "best.pt"
        if best.exists():
            return str(best)

    return None


# ============================
# IMAGE UPLOAD
# ============================
uploaded_file = st.file_uploader(
    "📷 Upload Rice Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.read())
        st.session_state.image_path = tmp.name

    # Reset flags on new image
    st.session_state.analyzed = False
    st.session_state.show_cam = False


# ============================
# SHOW IMAGE
# ============================
if st.session_state.image_path:
    st.image(
        st.session_state.image_path,
        caption="Uploaded Image",
        use_column_width=True
    )


# ============================
# ANALYZE BUTTON
# ============================
if st.session_state.image_path and st.button("🔍 Analyze Image"):
    st.session_state.analyzed = True
    st.session_state.show_cam = False


# ============================
# ANALYSIS + RESULTS
# ============================
if st.session_state.analyzed and st.session_state.image_path:
    with st.spinner("Analyzing rice leaf..."):
        model_path = get_latest_model()

        if model_path is None:
            st.error("❌ Trained model not found. Train the model first.")
        else:
            # ----------------------------
            # YOLO Prediction (Python API)
            # ----------------------------
            model = YOLO(model_path)
            results = model(st.session_state.image_path)

            probs = results[0].probs
            confidence = float(probs.top1conf)
            disease = results[0].names[probs.top1]

            # ----------------------------
            # Risk & Advisory
            # ----------------------------
            severity = severity_from_confidence(confidence)
            damage_area = confidence * 12.5
            risk = risk_level(severity, damage_area)
            advisory = ADVISORY.get(disease, "Consult agriculture expert.")

            # ----------------------------
            # DISPLAY RESULTS
            # ----------------------------
            st.success("✅ Analysis Complete")

            st.subheader("🦠 Disease Detection")
            st.write(f"**Disease Detected:** {disease.upper()}")
            st.write(f"**Confidence:** {confidence * 100:.2f}%")

            st.subheader("⚠ Risk Assessment")
            st.write(f"**Severity Level:** {severity}")
            st.write(f"**Estimated Damage Area:** {damage_area:.2f}%")
            st.write(f"**Risk Level:** {risk}")

            st.subheader("💡 Advisory")
            st.info(advisory)

            # ----------------------------
            # GRAD-CAM SECTION
            # ----------------------------
            st.subheader("🔍 Explainability (Grad-CAM Heatmap)")

            if st.button("Show Model Focus Area"):
                st.session_state.show_cam = True

            if st.session_state.show_cam:
                with st.spinner("Generating Grad-CAM heatmap..."):
                    heatmap = generate_gradcam(
                        model_path,
                        st.session_state.image_path
                    )

                st.image(
                    heatmap,
                    caption="Grad-CAM Heatmap (Red = High Attention Region)",
                    use_column_width=True
                )
