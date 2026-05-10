import streamlit as st
import os
from PIL import Image
from inference import MedicalPredictor  # Imports your backend logic

# --- CONFIGURATION ---
# ✅ EXACT path to your saved model
MODEL_FILE = r"C:\Projects\MedFuse_ff\model_3class_Lung_Opacity_Cardiomegaly_NoFinding.pth"
TEMP_DIR = "temp_uploads"

# Create a temp directory for uploaded images if it doesn't exist
if not os.path.exists(TEMP_DIR):
    os.makedirs(TEMP_DIR)

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="MedFuse AI Diagnostician",
    page_icon="🩺",
    layout="centered"
)

# --- CSS STYLING ---
st.markdown("""
    <style>
    .main-header {font-size: 3rem; color: #4A90E2; text-align: center; margin-bottom: 0px;}
    .sub-header {font-size: 1.2rem; color: #555; text-align: center; margin-bottom: 20px;}
    .result-box {padding: 20px; border-radius: 12px; text-align: center; margin-top: 20px; box-shadow: 0 4px 6px rgba(0,0,0,0.1);}
    .stProgress > div > div > div > div {background-color: #4A90E2;}
    </style>
""", unsafe_allow_html=True)

# --- LOAD MODEL (Cached) ---
@st.cache_resource
def get_predictor():
    return MedicalPredictor(MODEL_FILE)

# --- HEADER ---
st.markdown('<h1 class="main-header">🩺 MedFuse AI</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Multi-Modal Chest X-Ray Analysis (Image + Clinical Notes)</p>', unsafe_allow_html=True)

# --- MODEL LOADING SPINNER ---
with st.spinner("🚀 Booting up AI Diagnostic System... (This takes 10-20 seconds)"):
    try:
        predictor = get_predictor()
        st.success("✅ System Online & Ready")
    except Exception as e:
        st.error(f"❌ Failed to load model from: {MODEL_FILE}")
        st.error(f"Error details: {e}")
        st.stop()

st.markdown("---")

# --- INPUT SECTION (2 Columns) ---
col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Upload X-Ray")
    uploaded_file = st.file_uploader("Upload Image (JPG/PNG)", type=["jpg", "png", "jpeg"])
    
    file_path = None
    if uploaded_file is not None:
        # Save the uploaded file temporarily
        file_path = os.path.join(TEMP_DIR, uploaded_file.name)
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Display the image
        image = Image.open(uploaded_file)
        st.image(image, caption="Patient Scan", use_column_width=True)

# with col2:
#     st.subheader("2. Clinical Notes")
#     clinical_text = st.text_area(
#         "Enter Doctor's Observations:",
#         height=250,
#         placeholder="e.g., Patient presents with difficulty breathing. Opacity observed in lower right lobe. No prior history of..."
#     )
with col2:
    st.subheader("2. Clinical Notes")
    
    # Toggle between typing and uploading
    input_method = st.radio("Choose input method:", ("Type Notes", "Upload .txt File"))
    
    clinical_text = ""
    if input_method == "Type Notes":
        clinical_text = st.text_area("Enter Notes:", height=150)
    else:
        uploaded_txt = st.file_uploader("Upload Report", type=['txt'])
        if uploaded_txt:
            clinical_text = uploaded_txt.read().decode("utf-8")
            st.caption("File loaded successfully!")

def get_clinical_insight(prediction, confidence_val):
    # Strip '%' and convert to float
    conf = float(confidence_val.replace('%', ''))
    
    if prediction == "No Finding":
        return "Low", "Routine follow-up as per standard screening protocols."
    
    # Severity based on confidence (Logic: Higher confidence often correlates with clearer markers)
    severity = "Mild" if conf < 85 else "Moderate" if conf < 95 else "Severe"
    
    suggestions = {
        "Cardiomegaly": "Suggest Echocardiogram to assess ejection fraction and heart failure markers.",
        "Lung Opacity": "Suggest lateral view X-ray or CT Chest to rule out pneumonia or localized effusion."
    }
    
    return severity, suggestions.get(prediction, "Clinical correlation required.")

def get_advanced_insights(prediction, confidence_str):
    # Convert "96.1%" string to float 96.1
    conf = float(confidence_str.replace('%', ''))
    
    # 1. Define Severity (0-100 scale)
    if prediction == "No Finding":
        severity_score = 10  # Baseline for healthy
        status = "Normal"
        color = "#28a745" # Green
    elif conf < 80:
        severity_score = 45
        status = "Mild / Early Stage"
        color = "#ffc107" # Yellow
    elif conf < 92:
        severity_score = 70
        status = "Moderate"
        color = "#fd7e14" # Orange
    else:
        severity_score = 95
        status = "Severe / Acute"
        color = "#dc3545" # Red

    # 2. Elaborate Recommendations
    recommendations = {
        "Cardiomegaly": (
            "**Primary Action:** Urgent referral to Cardiology for an **Echocardiogram** to evaluate Left Ventricular Ejection Fraction (LVEF). "
            "\n\n**Diagnostic Follow-up:** Correlate with Serum BNP levels and clinical signs of Congestive Heart Failure (e.g., peripheral edema). "
            "\n\n**Management:** Consider diuretic therapy if fluid overload is present, pending specialist review."
        ),
        "Lung Opacity": (
            "**Primary Action:** Immediate clinical correlation with body temperature and sputum culture to rule out **Bacterial Pneumonia**. "
            "\n\n**Diagnostic Follow-up:** Recommend a **Lateral View X-ray** or high-resolution CT (HRCT) to better characterize the consolidation patterns. "
            "\n\n**Management:** If febrile, consider empirical antibiotic therapy as per hospital pneumonia protocols."
        ),
        "No Finding": (
            "**Primary Action:** No immediate radiologic intervention required. "
            "\n\n**Note:** If the patient remains symptomatic (persistent cough/chest pain), consider non-radiologic causes or a follow-up scan in 7-14 days. "
            "\n\n**Routine:** Maintain standard age-appropriate thoracic screening."
        )
    }

    return severity_score, status, color, recommendations.get(prediction)

severity = None
rec = None
status_color=None
status_text=None
# --- PREDICTION LOGIC ---
st.markdown("---")

if st.button("🔍 Analyze Patient Case", type="primary", use_container_width=True):
    # Validation checks
    if uploaded_file is None:
        st.warning("⚠️ Please upload an X-Ray image first.")
    elif not clinical_text.strip():
        st.warning("⚠️ Please enter clinical notes (or type 'No notes' if unavailable).")
    else:
        with st.spinner("🤖 Analyzing visual patterns and textual data..."):
            # Call the backend
            result = predictor.predict(file_path, clinical_text)
            severity, rec = get_clinical_insight(result['prediction'], result['confidence'])
            severity_val, status_text, status_color, detailed_rec = get_advanced_insights(result['prediction'], result['confidence'])
        
        # --- DISPLAY RESULTS ---
        if "error" in result:
            st.error(result["error"])
        else:
            st.markdown("### 📋 Diagnostic Results")
            
            prediction = result["prediction"]
            confidence = result["confidence"]
            probs = result["probabilities"]

            # Dynamic Styling based on prediction
            if prediction == "No Finding":
                box_color = "#d4edda" # Green
                text_color = "#155724"
                icon = "✅"
            else:
                box_color = "#f8d7da" # Red
                text_color = "#721c24"
                icon = "⚠️"

            # Result Box
            st.markdown(
                f"""
                <div class="result-box" style="background-color: {box_color};">
                    <h2 style="color: {text_color}; margin:0;">{icon} PREDICTION: {prediction}</h2>
                    <p style="font-size: 18px; color: {text_color}; margin-top: 5px;">Confidence: <strong>{confidence}</strong></p>
                </div>
                """, 
                unsafe_allow_html=True
            )
            
            # --- PROBABILITY BARS (Updated for 3 Classes) ---
            st.markdown("#### Confidence Breakdown")
            
            c1, c2, c3 = st.columns(3)
            
            # Helper to display metrics safely
            def display_metric(col, label, prob_dict):
                val = prob_dict.get(label, 0.0)
                col.metric(label, f"{val*100:.1f}%")
                col.progress(val)

            with c1: display_metric(c1, "Lung Opacity", probs)
            with c2: display_metric(c2, "Cardiomegaly", probs)
            with c3: display_metric(c3, "No Finding", probs)

# --- FOOTER ---
st.markdown("---")
st.caption("AI Diagnostic Tool | Powered by PyTorch, ClinicalBERT & DenseNet121 | v2.0 (3-Class Model)")
st.markdown(f"**Estimated Severity:** {severity}")
st.info(f"📋 **Recommendation:** {rec}")
st.select_slider(
    "Current Patient Status",
    options=["Normal", "Mild", "Moderate", "Severe"],
    value=status_text.split(" / ")[0] if " / " in status_text else status_text,
    disabled=True
)

# Color-coded Status Box
st.markdown(f"""
    <div style="background-color:{status_color}; padding:10px; border-radius:5px; text-align:center;">
        <h4 style="color:white; margin:0;">STAGES: {status_text}</h4>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")
st.markdown("### 📋 Elaborate Recommendations")
st.write(detailed_rec)