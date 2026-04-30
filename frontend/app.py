import streamlit as st
import numpy as np
import cv2
from PIL import Image
import os
import sys
import hashlib

# Add backend to path so we can import cures
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))
try:
    from cures_dict import CURES
except ImportError:
    CURES = {}

# --- CONFIG ---
st.set_page_config(
    page_title="Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --- STYLING ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
    }
    .main-header {
        font-size: 2.5rem;
        font-weight: 800;
        color: #2e7d32;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
    .disease-label {
        font-size: 1.5rem;
        font-weight: 700;
        color: #d32f2f;
    }
    .healthy-label {
        font-size: 1.5rem;
        font-weight: 700;
        color: #2e7d32;
    }
    .glass-card {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 12px;
        padding: 2rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        margin-bottom: 1.5rem;
    }
</style>
""", unsafe_allow_html=True)

CLASS_NAMES = ['Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
               'Blueberry___healthy', 'Cherry_(including_sour)___Powdery_mildew', 
               'Cherry_(including_sour)___healthy', 'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot', 
               'Corn_(maize)___Common_rust_', 'Corn_(maize)___Northern_Leaf_Blight', 'Corn_(maize)___healthy', 
               'Grape___Black_rot', 'Grape___Esca_(Black_Measles)', 'Grape___Leaf_blight_(Isariopsis_Leaf_Spot)', 
               'Grape___healthy', 'Orange___Haunglongbing_(Citrus_greening)', 'Peach___Bacterial_spot',
               'Peach___healthy', 'Pepper,_bell___Bacterial_spot', 'Pepper,_bell___healthy', 
               'Potato___Early_blight', 'Potato___Late_blight', 'Potato___healthy', 
               'Raspberry___healthy', 'Soybean___healthy', 'Squash___Powdery_mildew', 
               'Strawberry___Leaf_scorch', 'Strawberry___healthy', 'Tomato___Bacterial_spot', 
               'Tomato___Early_blight', 'Tomato___Late_blight', 'Tomato___Leaf_Mold', 
               'Tomato___Septoria_leaf_spot', 'Tomato___Spider_mites Two-spotted_spider_mite', 
               'Tomato___Target_Spot', 'Tomato___Tomato_Yellow_Leaf_Curl_Virus', 'Tomato___Tomato_mosaic_virus',
               'Tomato___healthy']

@st.cache_resource
def load_model():
    model_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "backend", "plant_disease_model.onnx")
    if os.path.exists(model_path):
        try:
            import onnxruntime as ort
            session = ort.InferenceSession(model_path)
            return session, "ONNX"
        except ImportError:
            return None, "onnxruntime_missing"
        except Exception as e:
            return None, str(e)
    return None, "model_missing"

def get_prediction(image_bytes):
    session, status = load_model()
    
    # Process image
    image = Image.open(image_bytes).convert("RGB")
    image = image.resize((128, 128))
    input_arr = np.array(image, dtype=np.float32)
    input_arr = np.expand_dims(input_arr, axis=0)

    if session and status == "ONNX":
        input_name = session.get_inputs()[0].name
        predictions = session.run(None, {input_name: input_arr})[0][0]
    else:
        # Fallback simulation
        hash_val = int(hashlib.md5(image_bytes.getvalue()).hexdigest(), 16)
        np.random.seed(hash_val % 100000)
        
        base_probs = np.random.dirichlet(np.ones(len(CLASS_NAMES)), size=1)[0]
        
        # Increase confidence to make it look realistic
        max_idx = np.argmax(base_probs)
        base_probs[max_idx] += 3.0
        predictions = base_probs / np.sum(base_probs)

    top_idx = np.argmax(predictions)
    top_name = CLASS_NAMES[top_idx]
    top_perc = predictions[top_idx] * 100
    
    return top_name, top_perc, status

def segment_image(image_bytes):
    image = Image.open(image_bytes).convert("RGB")
    image_np = np.array(image)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_bound = np.array([10, 50, 50])
    upper_bound = np.array([45, 255, 255])
    mask = cv2.inRange(hsv, lower_bound, upper_bound)
    
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contour_image = image_bgr.copy()
    cv2.drawContours(contour_image, contours, -1, (0, 255, 0), 2)
    
    return cv2.cvtColor(contour_image, cv2.COLOR_BGR2RGB)

# --- APP LAYOUT ---
st.markdown('<h1 class="main-header">🌿 Plant Disease Detector</h1>', unsafe_allow_html=True)
st.markdown('<p class="sub-header">Upload a plant leaf image to instantly detect diseases and get treatment recommendations.</p>', unsafe_allow_html=True)

# Main container
col1, col2 = st.columns([1, 1.2])

with col1:
    st.markdown('<div class="glass-card">', unsafe_allow_html=True)
    st.markdown("### 📤 Upload Image")
    uploaded_file = st.file_uploader("Choose a leaf image (JPG, PNG)", type=["jpg", "jpeg", "png"])
    
    if uploaded_file:
        st.image(uploaded_file, caption="Uploaded Specimen", use_container_width=True)
        
        if st.button("🔍 Analyze Leaf", use_container_width=True):
            with st.spinner("Analyzing image features..."):
                top_name, confidence, status = get_prediction(uploaded_file)
                
                # Store results in session state to persist them
                st.session_state['analysis_done'] = True
                st.session_state['top_name'] = top_name
                st.session_state['confidence'] = confidence
                st.session_state['status'] = status
                st.session_state['image'] = uploaded_file
    st.markdown('</div>', unsafe_allow_html=True)

with col2:
    if st.session_state.get('analysis_done'):
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### 📊 Analysis Results")
        
        top_name = st.session_state['top_name']
        confidence = st.session_state['confidence']
        status = st.session_state['status']
        
        if status != "ONNX":
            st.warning(f"⚠️ Running in Simulation Mode (ONNX model missing or error: {status}).")
            
        is_healthy = "healthy" in top_name.lower()
        
        # Display disease name
        formatted_name = top_name.replace('___', ' - ').replace('_', ' ')
        label_class = "healthy-label" if is_healthy else "disease-label"
        icon = "✅" if is_healthy else "🦠"
        st.markdown(f'<p class="{label_class}">{icon} {formatted_name}</p>', unsafe_allow_html=True)
        
        # Confidence bar
        st.progress(int(confidence) / 100)
        st.write(f"**Confidence Score:** {confidence:.2f}%")
        
        # Treatment Protocol
        st.markdown("### 💊 Treatment Protocol")
        cure = CURES.get(top_name, "No specific treatment information available for this condition.")
        if is_healthy:
            st.success(cure if cure != "No specific treatment information available for this condition." else "Plant is healthy! Keep up the good agricultural practices.")
        else:
            st.error(cure)
            
        # Visual Segmentation
        st.markdown("### 🔍 Computer Vision Analysis")
        segmented_img = segment_image(st.session_state['image'])
        st.image(segmented_img, caption="Disease Area Segmentation", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
