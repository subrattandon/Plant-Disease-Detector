import streamlit as st
import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
import os
import sys
import hashlib
import io
import base64
import tempfile
import time

import requests
from deep_translator import GoogleTranslator, MyMemoryTranslator
from fpdf import FPDF
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'backend'))
try:
    from cures_dict import CURES
except ImportError:
    CURES = {}

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # repo root
FONT_DIR = os.path.join(BASE_DIR, "assets", "fonts")

st.set_page_config(
    page_title="Verdura — Plant Disease Detector",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CLASS_NAMES = [
    'Apple___Apple_scab', 'Apple___Black_rot', 'Apple___Cedar_apple_rust', 'Apple___healthy',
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
    'Tomato___healthy'
]

DISEASE_CATEGORIES = {
    'Apple': 'apple', 'Blueberry': 'blueberry', 'Cherry': 'cherry',
    'Corn': 'corn', 'Grape': 'grape', 'Orange': 'citrus',
    'Peach': 'peach', 'Pepper': 'pepper', 'Potato': 'potato',
    'Raspberry': 'raspberry', 'Soybean': 'soybean', 'Squash': 'squash',
    'Strawberry': 'strawberry', 'Tomato': 'tomato'
}

DISEASE_INFO = {
    'Bacterial': 'A bacterial infection causing leaf spots, blight, or wilting. Spread through water splashing and contaminated tools.',
    'Fungal': 'A fungal pathogen causing discoloration, spots, or rot. Thrives in warm, humid conditions.',
    'Viral': 'A viral infection causing yellowing, curling, or mosaic patterns. Spread by insect vectors.',
    'Mold': 'Mold growth on leaves due to high humidity and poor air circulation.',
    'Mildew': 'Powdery or downy mildew caused by fungal organisms on leaf surfaces.',
    'Rust': 'A fungal disease producing orange-brown pustules on leaves and stems.',
    'Scab': 'A fungal disease causing raised, corky lesions on fruits and leaves.',
    'Spot': 'Localized necrotic lesions caused by fungi or bacteria.',
    'Blight': 'Rapid and complete chlorosis, browning, then death of plant tissues.',
    'mite': 'Microscopic arachnids causing stippling, webbing, and leaf discoloration.',
    'Virus': 'A viral pathogen causing systemic infection, mosaic, and stunting.',
    'healthy': None,
}

@st.cache_resource
def load_model():
    model_path = os.path.join(BASE_DIR, "backend", "plant_disease_model.onnx")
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
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize((128, 128))
    input_arr = np.array(image, dtype=np.float32)
    input_arr = np.expand_dims(input_arr, axis=0)

    if session and status == "ONNX":
        input_name = session.get_inputs()[0].name
        predictions = session.run(None, {input_name: input_arr})[0][0]
    else:
        hash_val = int(hashlib.md5(image_bytes).hexdigest(), 16)
        np.random.seed(hash_val % 100000)
        base_probs = np.random.dirichlet(np.ones(len(CLASS_NAMES)), size=1)[0]
        max_idx = np.argmax(base_probs)
        base_probs[max_idx] += 3.0
        predictions = base_probs / np.sum(base_probs)

    sorted_indices = np.argsort(predictions)[::-1]
    top_idx = sorted_indices[0]
    top_name = CLASS_NAMES[top_idx]
    top_perc = predictions[top_idx] * 100

    top_diseases = []
    for idx in sorted_indices[:4]:
        name = CLASS_NAMES[idx]
        perc = float(predictions[idx] * 100)
        plant = name.split('___')[0].replace('_', ' ').replace('(', '').replace(')', '').replace(',', '')
        condition = name.split('___')[1].replace('_', ' ')
        is_healthy = 'healthy' in name.lower()
        top_diseases.append({
            'name': name,
            'plant': plant,
            'condition': condition,
            'percentage': perc,
            'is_healthy': is_healthy,
        })

    return top_name, top_perc, status, top_diseases

@st.cache_data(show_spinner=False)
def segment_image(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image_np = np.array(image)
    image_bgr = cv2.cvtColor(image_np, cv2.COLOR_RGB2BGR)
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    lower_bound = np.array([10, 50, 50])
    upper_bound = np.array([45, 255, 255])
    mask = cv2.inRange(hsv, lower_bound, upper_bound)
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    contour_image = np.zeros_like(image_bgr)
    cv2.drawContours(contour_image, contours, -1, (0, 255, 100), 2)
    overlay = image_bgr.copy()
    cv2.drawContours(overlay, contours, -1, (0, 180, 80), -1)
    blended = cv2.addWeighted(overlay, 0.3, contour_image, 0.7, 0)
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w * h > 200:
            cv2.rectangle(blended, (x, y), (x + w, y + h), (0, 255, 150), 2)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)

def get_plant_emoji(plant):
    emojis = {
        'Apple': '🍎', 'Blueberry': '🫐', 'Cherry': '🍒', 'Corn': '🌽',
        'Grape': '🍇', 'Orange': '🍊', 'Peach': '🍑', 'Pepper': '🌶️',
        'Potato': '🥔', 'Raspberry': '🫐', 'Soybean': '🫘', 'Squash': '🎃',
        'Strawberry': '🍓', 'Tomato': '🍅',
    }
    return emojis.get(plant, '🌿')

INDIAN_LANGUAGES = {
    'English': 'en', 'Hindi': 'hi', 'Bengali': 'bn', 'Tamil': 'ta',
    'Telugu': 'te', 'Marathi': 'mr', 'Gujarati': 'gu', 'Kannada': 'kn',
    'Malayalam': 'ml', 'Punjabi': 'pa', 'Odia': 'or', 'Urdu': 'ur',
    'Nepali': 'ne', 'Sinhala': 'si',
}

# Noto font covering each language's script. Sinhala needs its own font
# (it is NOT Devanagari), and every Indic/Arabic script has its own here.
LANGUAGE_FONTS = {
    'Hindi': 'NotoSansDevanagari',
    'Marathi': 'NotoSansDevanagari',
    'Nepali': 'NotoSansDevanagari',
    'Bengali': 'NotoSansBengali',
    'Tamil': 'NotoSansTamil',
    'Telugu': 'NotoSansTelugu',
    'Gujarati': 'NotoSansGujarati',
    'Kannada': 'NotoSansKannada',
    'Malayalam': 'NotoSansMalayalam',
    'Punjabi': 'NotoSansGurmukhi',
    'Odia': 'NotoSansOriya',
    'Urdu': 'NotoSansArabic',
    'Sinhala': 'NotoSansSinhala',
}


def font_path(font_name):
    return os.path.join(FONT_DIR, f"{font_name}-Regular.ttf")


# --- Translation -----------------------------------------------------------
# Google's free gtx endpoint returns JSON directly. deep_translator's
# GoogleTranslator scrapes Google's HTML page instead and is rate-limited
# (HTTP 429) almost immediately, which is why live translation kept failing.
_GTX_URL = "https://translate.googleapis.com/translate_a/single"

# MyMemory needs locale-style codes ("hi-IN"), not plain ISO codes ("hi").
_MYMEMORY_TARGETS = {
    'hi': 'hi-IN', 'bn': 'bn-IN', 'ta': 'ta-IN', 'te': 'te-IN',
    'mr': 'mr-IN', 'gu': 'gu-IN', 'kn': 'kn-IN', 'ml': 'ml-IN',
    'pa': 'pa-IN', 'or': 'or-IN', 'ur': 'ur-PK', 'ne': 'ne-NP',
    'si': 'si-LK',
}


def _translate_gtx(text, target_lang_code):
    """Translate via Google's gtx JSON API, retrying on rate limits."""
    last_error = None
    for attempt in range(3):
        try:
            resp = requests.get(
                _GTX_URL,
                params={
                    "client": "gtx",
                    "sl": "en",
                    "tl": target_lang_code,
                    "dt": "t",
                    "q": text,
                },
                timeout=15,
            )
            if resp.status_code in (429, 500, 502, 503):
                last_error = RuntimeError(f"translation service HTTP {resp.status_code}")
                time.sleep(0.5 * (attempt + 1))
                continue
            resp.raise_for_status()
            segments = resp.json()[0] or []
            translated = "".join(seg[0] for seg in segments if seg and seg[0])
            if translated.strip():
                return translated
            last_error = RuntimeError("translation service returned an empty result")
        except requests.RequestException as e:
            last_error = e
            time.sleep(0.5 * (attempt + 1))
    raise last_error or RuntimeError("translation failed")


@st.cache_data(show_spinner=False, ttl=300)
def _translate_cached(text, target_lang_code):
    """Translate English `text` into `target_lang_code`.

    Tries the gtx JSON API, then deep_translator's Google client, then
    MyMemory. Never raises: if every engine fails it returns the original
    text (the caller shows a notice). Results — including failures — are
    cached for 5 minutes so a dead network cannot block every rerun and a
    working translation is not re-requested on every interaction.
    """
    try:
        return _translate_gtx(text, target_lang_code)
    except Exception:
        pass
    try:
        result = GoogleTranslator(source='en', target=target_lang_code).translate(text)
        if result:
            return result
    except Exception:
        pass
    mymemory_target = _MYMEMORY_TARGETS.get(target_lang_code)
    if mymemory_target:
        try:
            result = MyMemoryTranslator(source='en-US', target=mymemory_target).translate(text)
            if result:
                return result
        except Exception:
            pass
    return text  # All engines failed — show English and let the caller notice.


def translate_text(text, target_lang_code):
    if target_lang_code == 'en' or not text:
        return text
    return _translate_cached(text, target_lang_code)

@st.cache_data(show_spinner=False)
def generate_pdf(plant, condition, confidence, top_diseases, display_cure, translated_cure, selected_lang, status, image_bytes):
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=20)

    # Latin font shipped with the repo (Helvetica cannot encode Indic text).
    try:
        pdf.add_font('NotoSans', '', font_path('NotoSans'), uni=True)
        latin_font = 'NotoSans'
    except Exception:
        latin_font = 'Helvetica'

    # Script-appropriate font for the translated treatment page.
    lang_font = latin_font
    lang_font_name = LANGUAGE_FONTS.get(selected_lang)
    if lang_font_name:
        try:
            pdf.add_font(lang_font_name, '', font_path(lang_font_name), uni=True)
            lang_font = lang_font_name
        except Exception:
            lang_font = latin_font

    # Cover page
    pdf.add_page()
    pdf.set_fill_color(10, 15, 13)
    pdf.rect(0, 0, 210, 297, 'F')

    pdf.set_font(latin_font, '', 28)
    pdf.set_text_color(74, 222, 128)
    pdf.set_y(40)
    pdf.cell(0, 15, 'Verdura', ln=True, align='C')

    pdf.set_font(latin_font, '', 12)
    pdf.set_text_color(134, 239, 172)
    pdf.cell(0, 8, 'Plant Disease Detection Report', ln=True, align='C')

    pdf.ln(10)
    pdf.set_draw_color(74, 222, 128)
    pdf.set_line_width(0.5)
    pdf.line(60, pdf.get_y(), 150, pdf.get_y())
    pdf.ln(10)

    # Add uploaded image (unique temp path: a shared /tmp file would race
    # between concurrent users)
    if image_bytes:
        tmp_img_path = None
        try:
            img = Image.open(io.BytesIO(image_bytes))
            img = img.convert('RGB')
            img.thumbnail((120, 120))
            fd, tmp_img_path = tempfile.mkstemp(suffix='.jpg', prefix='verdura_leaf_')
            with os.fdopen(fd, 'wb') as tmp:
                img.save(tmp, 'JPEG', quality=90)
            pdf.image(tmp_img_path, x=45, y=pdf.get_y(), w=60)
            pdf.ln(70)
        except Exception:
            pass
        finally:
            if tmp_img_path:
                try:
                    os.unlink(tmp_img_path)
                except OSError:
                    pass

    # Plant info
    pdf.set_font(latin_font, '', 14)
    pdf.set_text_color(240, 253, 244)
    pdf.cell(0, 10, f'Plant: {plant}', ln=True, align='C')

    pdf.set_font(latin_font, '', 12)
    pdf.set_text_color(134, 239, 172)
    pdf.cell(0, 8, f'Condition: {condition}', ln=True, align='C')

    status_text = 'Healthy' if 'healthy' in condition.lower() else 'Diseased'
    status_color = (74, 222, 128) if 'healthy' in condition.lower() else (248, 113, 113)
    pdf.set_text_color(*status_color)
    pdf.cell(0, 8, f'Status: {status_text} | Confidence: {confidence:.1f}%', ln=True, align='C')

    pdf.set_text_color(134, 239, 172)
    pdf.set_font(latin_font, '', 10)
    pdf.cell(0, 8, f'Generated: {datetime.now().strftime("%d %B %Y, %I:%M %p")}', ln=True, align='C')
    pdf.cell(0, 6, f'Mode: {"AI Model" if status == "ONNX" else "Simulation"}', ln=True, align='C')

    # Disease probabilities
    pdf.add_page()
    pdf.set_fill_color(10, 15, 13)
    pdf.rect(0, 0, 210, 297, 'F')

    pdf.set_font(latin_font, '', 18)
    pdf.set_text_color(74, 222, 128)
    pdf.set_y(20)
    pdf.cell(0, 12, 'Disease Analysis', ln=True, align='C')
    pdf.ln(5)

    for i, d in enumerate(top_diseases):
        y = pdf.get_y()
        if y > 260:
            pdf.add_page()
            pdf.set_fill_color(10, 15, 13)
            pdf.rect(0, 0, 210, 297, 'F')

        pdf.set_fill_color(22, 30, 26)
        pdf.rect(15, y, 180, 28, 'F')
        pdf.set_draw_color(74, 222, 128)
        pdf.rect(15, y, 180, 28, 'D')

        pdf.set_font(latin_font, '', 11)
        pdf.set_text_color(240, 253, 244)
        pdf.set_xy(22, y + 3)
        pdf.cell(0, 8, f"#{i+1}  {d['condition']}")

        pdf.set_font(latin_font, '', 9)
        pdf.set_text_color(74, 222, 128)
        pdf.set_xy(22, y + 12)
        pdf.cell(0, 8, f"Plant: {d['plant']}")

        pdf.set_font(latin_font, '', 14)
        pdf.set_xy(155, y + 5)
        pdf.cell(30, 10, f"{d['percentage']:.1f}%", align='R')

        pdf.set_y(y + 32)

    # Treatment
    pdf.ln(5)
    y = pdf.get_y()
    if y > 220:
        pdf.add_page()
        pdf.set_fill_color(10, 15, 13)
        pdf.rect(0, 0, 210, 297, 'F')

    pdf.set_font(latin_font, '', 18)
    pdf.set_text_color(74, 222, 128)
    pdf.cell(0, 12, 'Treatment Protocol', ln=True, align='C')
    pdf.ln(5)

    pdf.set_fill_color(22, 30, 26)
    pdf.rect(15, pdf.get_y(), 180, 40, 'F')

    pdf.set_font(latin_font, '', 10)
    pdf.set_text_color(134, 239, 172)
    pdf.set_x(22)
    pdf.multi_cell(166, 6, display_cure)

    # Translation page if available. It is only added when a script-
    # appropriate font actually loaded — Helvetica cannot encode Indic or
    # Arabic text and would crash PDF generation with UnicodeEncodeError.
    if (selected_lang != 'English' and translated_cure
            and translated_cure != display_cure and lang_font != latin_font):
        try:
            pdf.add_page()
            pdf.set_fill_color(10, 15, 13)
            pdf.rect(0, 0, 210, 297, 'F')

            pdf.set_font(latin_font, '', 18)
            pdf.set_text_color(74, 222, 128)
            pdf.set_y(20)
            pdf.cell(0, 12, f'Treatment ({selected_lang})', ln=True, align='C')
            pdf.ln(5)

            pdf.set_fill_color(22, 30, 26)
            pdf.rect(15, pdf.get_y(), 180, 50, 'F')

            pdf.set_font(lang_font, '', 11)
            pdf.set_text_color(134, 239, 172)
            pdf.set_x(22)
            pdf.multi_cell(166, 7, translated_cure)
        except Exception:
            pass  # The rest of the report is still valid without this page.

    # Return PDF bytes directly (avoids a shared /tmp file racing between
    # concurrent users).
    return pdf.output(dest='S').encode('latin-1')

@st.cache_data(show_spinner=False)
def generate_result_image(plant, condition, confidence, top_diseases, display_cure, image_bytes):
    width, height = 800, 1200
    img = Image.new('RGB', (width, height), (10, 15, 13))
    draw = ImageDraw.Draw(img)

    try:
        font_bold = ImageFont.truetype(font_path('NotoSans'), 28)
        font_reg = ImageFont.truetype(font_path('NotoSans'), 18)
        font_small = ImageFont.truetype(font_path('NotoSans'), 14)
        font_title = ImageFont.truetype(font_path('NotoSans'), 36)
        font_big = ImageFont.truetype(font_path('NotoSans'), 52)
    except Exception:
        font_bold = ImageFont.load_default()
        font_reg = ImageFont.load_default()
        font_small = ImageFont.load_default()
        font_title = ImageFont.load_default()
        font_big = ImageFont.load_default()

    green = (74, 222, 128)
    white = (240, 253, 244)
    muted = (74, 99, 88)
    card_bg = (22, 30, 26)

    # Header
    draw.text((width // 2, 30), 'VERDURA', fill=green, font=font_bold, anchor='mt')
    draw.text((width // 2, 60), 'Plant Disease Report', fill=muted, font=font_reg, anchor='mt')
    draw.line([(100, 85), (width - 100, 85)], fill=green, width=1)

    # Leaf image
    if image_bytes:
        try:
            leaf_img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
            leaf_img.thumbnail((200, 200))
            leaf_x = (width - leaf_img.width) // 2
            img.paste(leaf_img, (leaf_x, 100))
            y_start = 100 + leaf_img.height + 20
        except Exception:
            y_start = 110
    else:
        y_start = 110

    # Plant info card
    draw.rounded_rectangle([(30, y_start), (width - 30, y_start + 90)], radius=16, fill=card_bg)
    draw.text((width // 2, y_start + 15), plant, fill=white, font=font_bold, anchor='mt')
    draw.text((width // 2, y_start + 48), condition, fill=muted, font=font_reg, anchor='mt')

    status_text = 'Healthy' if 'healthy' in condition.lower() else 'Diseased'
    status_color = green if 'healthy' in condition.lower() else (248, 113, 113)
    draw.text((width // 2, y_start + 72), status_text, fill=status_color, font=font_small, anchor='mt')

    y = y_start + 110

    # Confidence
    draw.text((width // 2, y), f'{confidence:.1f}%', fill=green, font=font_big, anchor='mt')
    draw.text((width // 2, y + 60), 'Confidence Score', fill=muted, font=font_small, anchor='mt')
    bar_y = y + 85
    draw.rounded_rectangle([(60, bar_y), (width - 60, bar_y + 8)], radius=4, fill=(20, 30, 25))
    bar_fill_w = int((width - 120) * min(confidence, 100) / 100)
    if bar_fill_w > 0:
        draw.rounded_rectangle([(60, bar_y), (60 + bar_fill_w, bar_y + 8)], radius=4, fill=green)

    y = bar_y + 40

    # Disease list
    draw.text((50, y), 'Probable Diseases', fill=green, font=font_bold, anchor='lt')
    y += 40

    for i, d in enumerate(top_diseases[:4]):
        draw.rounded_rectangle([(30, y), (width - 30, y + 50)], radius=12, fill=card_bg)
        draw.text((55, y + 8), f"#{i+1}", fill=green, font=font_small, anchor='lt')
        draw.text((80, y + 8), d['condition'], fill=white, font=font_reg, anchor='lt')
        draw.text((55, y + 30), d['plant'], fill=muted, font=font_small, anchor='lt')
        draw.text((width - 55, y + 15), f"{d['percentage']:.1f}%", fill=green, font=font_bold, anchor='rt')
        y += 60

    y += 10

    # Treatment
    draw.text((50, y), 'Treatment Protocol', fill=green, font=font_bold, anchor='lt')
    y += 35

    # Word wrap treatment text
    words = display_cure.split()
    lines = []
    current_line = ''
    for word in words:
        test_line = f"{current_line} {word}".strip()
        bbox = draw.textbbox((0, 0), test_line, font=font_small)
        if bbox[2] - bbox[0] < width - 120:
            current_line = test_line
        else:
            lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)

    draw.rounded_rectangle([(30, y), (width - 30, y + min(len(lines) * 20 + 20, 160))], radius=12, fill=card_bg)
    for line in lines[:7]:
        draw.text((50, y + 10), line, fill=(134, 239, 172), font=font_small, anchor='lt')
        y += 20

    # Footer
    draw.text((width // 2, height - 30), f'Generated {datetime.now().strftime("%d %b %Y")}', fill=muted, font=font_small, anchor='mb')

    buf = io.BytesIO()
    img.save(buf, format='PNG', quality=95)
    return buf.getvalue()


st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --bg-primary: #0a0f0d;
    --bg-secondary: #111916;
    --bg-card: #161e1a;
    --bg-card-hover: #1c2622;
    --accent-green: #4ade80;
    --accent-green-dim: #22c55e;
    --accent-emerald: #34d399;
    --accent-lime: #a3e635;
    --text-primary: #f0fdf4;
    --text-secondary: #86efac;
    --text-muted: #4a6358;
    --border-subtle: rgba(74, 222, 128, 0.08);
    --border-glow: rgba(74, 222, 128, 0.2);
    --glass-bg: rgba(22, 30, 26, 0.85);
    --glass-border: rgba(74, 222, 128, 0.12);
    --shadow-green: 0 0 40px rgba(74, 222, 128, 0.08);
    --gradient-green: linear-gradient(135deg, #4ade80 0%, #22c55e 50%, #16a34a 100%);
    --gradient-dark: linear-gradient(180deg, #0a0f0d 0%, #111916 100%);
    --radius-sm: 12px;
    --radius-md: 18px;
    --radius-lg: 24px;
    --radius-xl: 32px;
}

* { margin: 0; padding: 0; box-sizing: border-box; }

html, body, [class*="css"] {
    font-family: 'Plus Jakarta Sans', -apple-system, sans-serif;
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

section[data-testid="stSidebar"] {
    background: var(--bg-secondary) !important;
    border-right: 1px solid var(--border-subtle) !important;
}

.stApp {
    background: var(--gradient-dark) !important;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

#MainMenu, footer, .stDeployButton { display: none !important; }

.hero-section {
    text-align: center;
    padding: 3rem 2rem 2rem;
    position: relative;
}

.hero-section::before {
    content: '';
    position: absolute;
    top: -100px;
    left: 50%;
    transform: translateX(-50%);
    width: 600px;
    height: 600px;
    background: radial-gradient(circle, rgba(74, 222, 128, 0.06) 0%, transparent 70%);
    pointer-events: none;
    z-index: 0;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    background: rgba(74, 222, 128, 0.08);
    border: 1px solid rgba(74, 222, 128, 0.15);
    padding: 8px 20px;
    border-radius: 100px;
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--accent-green);
    letter-spacing: 1.5px;
    text-transform: uppercase;
    margin-bottom: 1.5rem;
    animation: fadeInDown 0.8s ease;
}

.hero-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 4rem;
    font-weight: 700;
    line-height: 1.05;
    color: var(--text-primary);
    margin-bottom: 1rem;
    animation: fadeInUp 0.8s ease 0.1s both;
}

.hero-title .accent {
    background: var(--gradient-green);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero-subtitle {
    font-size: 1.15rem;
    color: var(--text-muted);
    font-weight: 400;
    max-width: 520px;
    margin: 0 auto;
    line-height: 1.7;
    animation: fadeInUp 0.8s ease 0.2s both;
}

.upload-zone {
    background: var(--bg-card);
    border: 2px dashed var(--border-glow);
    border-radius: var(--radius-xl);
    padding: 3.5rem 2rem;
    text-align: center;
    transition: all 0.4s cubic-bezier(0.4, 0, 0.2, 1);
    cursor: pointer;
    position: relative;
    overflow: hidden;
    margin: 2rem 0;
    animation: fadeInUp 0.8s ease 0.3s both;
}

.upload-zone:hover {
    border-color: var(--accent-green);
    background: var(--bg-card-hover);
    box-shadow: var(--shadow-green);
    transform: translateY(-2px);
}

.upload-icon-ring {
    width: 100px;
    height: 100px;
    border-radius: 50%;
    background: rgba(74, 222, 128, 0.06);
    border: 2px solid rgba(74, 222, 128, 0.15);
    display: flex;
    align-items: center;
    justify-content: center;
    margin: 0 auto 1.5rem;
    font-size: 2.5rem;
    animation: pulse-ring 2s ease infinite;
}

.upload-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.4rem;
    font-weight: 600;
    color: var(--text-primary);
    margin-bottom: 0.5rem;
}

.upload-desc {
    font-size: 0.9rem;
    color: var(--text-muted);
    margin-bottom: 1.5rem;
}

.upload-btn-fancy {
    display: inline-flex;
    align-items: center;
    gap: 10px;
    background: var(--gradient-green);
    color: #0a0f0d;
    padding: 14px 36px;
    border-radius: 100px;
    font-weight: 700;
    font-size: 0.95rem;
    border: none;
    cursor: pointer;
    transition: all 0.3s ease;
    text-decoration: none;
    box-shadow: 0 4px 24px rgba(74, 222, 128, 0.3);
}

.upload-btn-fancy:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 32px rgba(74, 222, 128, 0.4);
}

.result-card {
    background: var(--glass-bg);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--glass-border);
    border-radius: var(--radius-lg);
    padding: 2.5rem;
    animation: slideInRight 0.6s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: var(--shadow-green);
}

.result-header {
    display: flex;
    align-items: center;
    gap: 1rem;
    margin-bottom: 2rem;
}

.result-plant-icon {
    width: 64px;
    height: 64px;
    border-radius: var(--radius-md);
    background: rgba(74, 222, 128, 0.08);
    border: 1px solid rgba(74, 222, 128, 0.15);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 2rem;
    flex-shrink: 0;
}

.result-plant-name {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.8rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.2;
}

.result-plant-type {
    font-size: 0.85rem;
    color: var(--text-muted);
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 4px;
}

.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 8px 18px;
    border-radius: 100px;
    font-size: 0.82rem;
    font-weight: 600;
    letter-spacing: 0.5px;
}

.status-badge.healthy {
    background: rgba(74, 222, 128, 0.1);
    border: 1px solid rgba(74, 222, 128, 0.25);
    color: var(--accent-green);
}

.status-badge.diseased {
    background: rgba(248, 113, 113, 0.1);
    border: 1px solid rgba(248, 113, 113, 0.25);
    color: #f87171;
}

.confidence-section {
    margin: 1.5rem 0;
}

.confidence-label-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 10px;
}

.confidence-label {
    font-size: 0.85rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1px;
}

.confidence-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2rem;
    font-weight: 700;
    background: var(--gradient-green);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.confidence-bar-bg {
    width: 100%;
    height: 8px;
    background: rgba(74, 222, 128, 0.08);
    border-radius: 100px;
    overflow: hidden;
}

.confidence-bar-fill {
    height: 100%;
    border-radius: 100px;
    background: var(--gradient-green);
    transition: width 1.5s cubic-bezier(0.4, 0, 0.2, 1);
    box-shadow: 0 0 16px rgba(74, 222, 128, 0.4);
}

.disease-list {
    margin-top: 2rem;
}

.disease-list-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 600;
    color: var(--text-secondary);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 8px;
}

.disease-item {
    display: flex;
    align-items: center;
    gap: 1rem;
    padding: 1rem 1.2rem;
    background: rgba(74, 222, 128, 0.03);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    margin-bottom: 0.75rem;
    transition: all 0.3s ease;
}

.disease-item:hover {
    background: rgba(74, 222, 128, 0.06);
    border-color: var(--border-glow);
    transform: translateX(4px);
}

.disease-item.top {
    background: rgba(74, 222, 128, 0.08);
    border: 1px solid rgba(74, 222, 128, 0.2);
}

.disease-item-rank {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: rgba(74, 222, 128, 0.1);
    display: flex;
    align-items: center;
    justify-content: center;
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    font-size: 0.8rem;
    color: var(--accent-green);
    flex-shrink: 0;
}

.disease-item-info {
    flex: 1;
}

.disease-item-name {
    font-weight: 600;
    font-size: 0.95rem;
    color: var(--text-primary);
}

.disease-item-desc {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-top: 2px;
}

.disease-item-pct {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 700;
    color: var(--accent-green);
    flex-shrink: 0;
}

.treatment-section {
    margin-top: 2rem;
    padding: 2rem;
    background: rgba(74, 222, 128, 0.04);
    border: 1px solid rgba(74, 222, 128, 0.1);
    border-radius: var(--radius-lg);
}

.treatment-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--accent-green);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 10px;
}

.treatment-text {
    font-size: 0.95rem;
    line-height: 1.8;
    color: var(--text-secondary);
}

.segmentation-section {
    margin-top: 2rem;
}

.segmentation-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--text-secondary);
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 10px;
}

.segmented-img-wrapper {
    border-radius: var(--radius-lg);
    overflow: hidden;
    border: 1px solid var(--glass-border);
    box-shadow: var(--shadow-green);
}

.preview-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 1.5rem;
    text-align: center;
    animation: fadeIn 0.5s ease;
}

.preview-label {
    font-size: 0.8rem;
    font-weight: 600;
    color: var(--text-muted);
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-top: 1rem;
}

.features-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 1.5rem;
    margin: 3rem 0;
    animation: fadeInUp 0.8s ease 0.5s both;
}

.feature-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-lg);
    padding: 2rem 1.5rem;
    text-align: center;
    transition: all 0.3s ease;
}

.feature-card:hover {
    border-color: var(--border-glow);
    transform: translateY(-4px);
    box-shadow: var(--shadow-green);
}

.feature-icon {
    width: 56px;
    height: 56px;
    border-radius: var(--radius-md);
    background: rgba(74, 222, 128, 0.08);
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.5rem;
    margin: 0 auto 1rem;
}

.feature-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    color: var(--text-primary);
    margin-bottom: 0.5rem;
}

.feature-desc {
    font-size: 0.82rem;
    color: var(--text-muted);
    line-height: 1.6;
}

.footer-section {
    text-align: center;
    padding: 3rem 0 2rem;
    border-top: 1px solid var(--border-subtle);
    margin-top: 4rem;
}

.footer-text {
    font-size: 0.8rem;
    color: var(--text-muted);
}

.footer-brand {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 700;
    background: var(--gradient-green);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.sim-banner {
    background: rgba(251, 191, 36, 0.08);
    border: 1px solid rgba(251, 191, 36, 0.2);
    border-radius: var(--radius-md);
    padding: 1rem 1.5rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    gap: 10px;
    font-size: 0.85rem;
    color: #fbbf24;
    animation: fadeInUp 0.5s ease;
}

.stFileUploader {
    background: transparent !important;
}

.stFileUploader [data-testid="stFileDropzone"] {
    display: none !important;
}

.stFileUploader [data-testid="stBaseButton-secondary"] {
    display: none !important;
}

.stButton > button {
    background: var(--gradient-green) !important;
    color: #0a0f0d !important;
    border: none !important;
    border-radius: 100px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 1rem !important;
    padding: 14px 48px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 4px 24px rgba(74, 222, 128, 0.3) !important;
    width: 100% !important;
    letter-spacing: 0.5px !important;
}

.stButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 32px rgba(74, 222, 128, 0.4) !important;
}

.stButton > button:active {
    transform: translateY(0) !important;
}

.stImage {
    border-radius: var(--radius-md) !important;
    overflow: hidden !important;
}

.stTabs [data-baseweb="tab-list"] {
    background: var(--bg-card) !important;
    border-radius: var(--radius-md) !important;
    padding: 4px !important;
    gap: 4px !important;
    border: 1px solid var(--border-subtle) !important;
}

.stTabs [data-baseweb="tab"] {
    border-radius: 14px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    color: var(--text-muted) !important;
    padding: 10px 20px !important;
}

.stTabs [aria-selected="true"] {
    background: rgba(74, 222, 128, 0.12) !important;
    color: var(--accent-green) !important;
}

.stProgress > div > div {
    background: var(--gradient-green) !important;
    border-radius: 100px !important;
}

.stProgress > div {
    background: rgba(74, 222, 128, 0.08) !important;
    border-radius: 100px !important;
    height: 8px !important;
}

@keyframes fadeInDown {
    from { opacity: 0; transform: translateY(-20px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes fadeInUp {
    from { opacity: 0; transform: translateY(30px); }
    to { opacity: 1; transform: translateY(0); }
}

@keyframes slideInRight {
    from { opacity: 0; transform: translateX(40px); }
    to { opacity: 1; transform: translateX(0); }
}

@keyframes fadeIn {
    from { opacity: 0; }
    to { opacity: 1; }
}

@keyframes pulse-ring {
    0% { box-shadow: 0 0 0 0 rgba(74, 222, 128, 0.15); }
    70% { box-shadow: 0 0 0 16px rgba(74, 222, 128, 0); }
    100% { box-shadow: 0 0 0 0 rgba(74, 222, 128, 0); }
}

@media (max-width: 768px) {
    .hero-title { font-size: 2.5rem; }
    .features-grid { grid-template-columns: 1fr; }
}

div[data-baseweb="notification"] {
    background: rgba(74, 222, 128, 0.1) !important;
    border: 1px solid rgba(74, 222, 128, 0.2) !important;
    border-radius: var(--radius-md) !important;
    color: var(--accent-green) !important;
}

div[data-baseweb="notification"][kind="warning"] {
    background: rgba(251, 191, 36, 0.08) !important;
    border: 1px solid rgba(251, 191, 36, 0.2) !important;
    color: #fbbf24 !important;
}

div[data-baseweb="notification"][kind="error"] {
    background: rgba(248, 113, 113, 0.08) !important;
    border: 1px solid rgba(248, 113, 113, 0.2) !important;
    color: #f87171 !important;
}

div[data-baseweb="notification"][kind="success"] {
    background: rgba(74, 222, 128, 0.08) !important;
    border: 1px solid rgba(74, 222, 128, 0.2) !important;
    color: var(--accent-green) !important;
}

.stSpinner > div {
    border-top-color: var(--accent-green) !important;
}

.translation-section {
    margin-top: 2rem;
    padding: 2rem;
    background: rgba(74, 222, 128, 0.03);
    border: 1px solid rgba(74, 222, 128, 0.08);
    border-radius: var(--radius-lg);
    animation: fadeInUp 0.5s ease;
}

.translation-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--accent-green);
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 10px;
}

.translation-subtitle {
    font-size: 0.85rem;
    color: var(--text-muted);
    margin-bottom: 1.2rem;
}

.translated-text {
    font-size: 1rem;
    line-height: 1.9;
    color: var(--text-secondary);
    padding: 1.2rem 1.5rem;
    background: rgba(74, 222, 128, 0.04);
    border-left: 3px solid var(--accent-green);
    border-radius: 0 var(--radius-md) var(--radius-md) 0;
    margin-top: 1rem;
    font-style: italic;
}

.lang-chip {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 14px;
    background: rgba(74, 222, 128, 0.06);
    border: 1px solid rgba(74, 222, 128, 0.12);
    border-radius: 100px;
    font-size: 0.78rem;
    font-weight: 600;
    color: var(--accent-green);
    margin: 2px;
}

.download-section {
    margin-top: 2rem;
    padding: 2rem;
    background: var(--glass-bg);
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border: 1px solid var(--glass-border);
    border-radius: var(--radius-lg);
    animation: fadeInUp 0.6s ease;
    box-shadow: var(--shadow-green);
}

.download-title {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.2rem;
    font-weight: 700;
    color: var(--text-primary);
    margin-bottom: 0.5rem;
    display: flex;
    align-items: center;
    gap: 10px;
}

.download-subtitle {
    font-size: 0.85rem;
    color: var(--text-muted);
    margin-bottom: 1.5rem;
}

.download-cards {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1rem;
}

.download-card {
    background: var(--bg-card);
    border: 1px solid var(--border-subtle);
    border-radius: var(--radius-md);
    padding: 1.5rem;
    text-align: center;
    transition: all 0.3s ease;
}

.download-card:hover {
    border-color: var(--border-glow);
    transform: translateY(-3px);
    box-shadow: var(--shadow-green);
}

.download-card-icon {
    font-size: 2rem;
    margin-bottom: 0.8rem;
}

.download-card-title {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 1rem;
    color: var(--text-primary);
    margin-bottom: 0.3rem;
}

.download-card-desc {
    font-size: 0.78rem;
    color: var(--text-muted);
    margin-bottom: 1rem;
}

.stDownloadButton > button {
    background: var(--gradient-green) !important;
    color: #0a0f0d !important;
    border: none !important;
    border-radius: 100px !important;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    padding: 10px 28px !important;
    transition: all 0.3s ease !important;
    box-shadow: 0 2px 16px rgba(74, 222, 128, 0.25) !important;
    width: 100% !important;
}

.stDownloadButton > button:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 4px 24px rgba(74, 222, 128, 0.35) !important;
}

.stSelectbox > div > div {
    background: var(--bg-card) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: var(--radius-md) !important;
    color: var(--text-primary) !important;
}

.divider-glow {
    height: 1px;
    background: linear-gradient(90deg, transparent, rgba(74, 222, 128, 0.2), transparent);
    margin: 2rem 0;
}
</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="hero-section">
    <div class="hero-badge">🌿 AI-POWERED DIAGNOSIS</div>
    <h1 class="hero-title">Identify Plant<br><span class="accent">Diseases Instantly</span></h1>
    <p class="hero-subtitle">Upload a leaf photo and let our deep learning model detect diseases, identify plant species, and recommend treatments.</p>
</div>
""", unsafe_allow_html=True)

features_html = """
<div class="features-grid">
    <div class="feature-card">
        <div class="feature-icon">🔬</div>
        <div class="feature-title">Deep Learning</div>
        <div class="feature-desc">Trained on 87K+ images across 38 plant disease classes for precise identification.</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">⚡</div>
        <div class="feature-title">Instant Results</div>
        <div class="feature-desc">Get diagnosis in under a second with our optimized ONNX inference engine.</div>
    </div>
    <div class="feature-card">
        <div class="feature-icon">🌐</div>
        <div class="feature-title">14 Indian Languages</div>
        <div class="feature-desc">Live translate treatment protocols into Hindi, Tamil, Bengali, Telugu and more.</div>
    </div>
</div>
"""
st.markdown(features_html, unsafe_allow_html=True)


col_upload, col_spacer, col_result = st.columns([1.2, 0.1, 1.5])

with col_upload:
    st.markdown("""
    <div class="upload-zone">
        <div class="upload-icon-ring">📷</div>
        <div class="upload-title">Take a picture of your plant</div>
        <div class="upload-desc">or upload an existing leaf image</div>
    </div>
    """, unsafe_allow_html=True)

    uploaded_file = st.file_uploader(
        "Upload leaf image",
        type=["jpg", "jpeg", "png"],
        label_visibility="collapsed",
    )

    if uploaded_file:
        st.markdown(f"""
        <div class="preview-card">
            <div class="preview-label">Uploaded Specimen</div>
        </div>
        """, unsafe_allow_html=True)
        st.image(uploaded_file, use_container_width=True)

        if st.button("🔍  Analyze Leaf", use_container_width=True):
            with st.spinner(""):
                st.markdown("""
                <div style="text-align:center; padding: 2rem 0;">
                    <div class="upload-icon-ring" style="animation: pulse-ring 0.8s ease infinite;">🔬</div>
                    <p style="color: #4a6358; font-size: 0.9rem; margin-top: 1rem;">Analyzing leaf structure...</p>
                </div>
                """, unsafe_allow_html=True)
                top_name, confidence, status, top_diseases = get_prediction(uploaded_file.getvalue())
                st.session_state['analysis_done'] = True
                st.session_state['top_name'] = top_name
                st.session_state['confidence'] = confidence
                st.session_state['status'] = status
                st.session_state['top_diseases'] = top_diseases
                st.session_state['image'] = uploaded_file.getvalue()

with col_result:
    if st.session_state.get('analysis_done'):
        top_name = st.session_state['top_name']
        confidence = st.session_state['confidence']
        status = st.session_state['status']
        top_diseases = st.session_state['top_diseases']

        is_healthy = "healthy" in top_name.lower()
        plant = top_name.split('___')[0].replace('_', ' ').replace('(', '').replace(')', '').replace(',', '')
        condition = top_name.split('___')[1].replace('_', ' ')
        emoji = get_plant_emoji(plant)

        if status != "ONNX":
            st.markdown(f"""
            <div class="sim-banner">
                ⚠️ Simulation Mode — ONNX model not loaded ({status}). Results are illustrative.
            </div>
            """, unsafe_allow_html=True)

        st.markdown('<div class="result-card">', unsafe_allow_html=True)

        status_class = "healthy" if is_healthy else "diseased"
        status_text = "✓ Healthy" if is_healthy else "⚠ Diseased"

        st.markdown(f"""
        <div class="result-header">
            <div class="result-plant-icon">{emoji}</div>
            <div>
                <div class="result-plant-name">{plant}</div>
                <div class="result-plant-type">{condition}</div>
            </div>
        </div>
        <span class="status-badge {status_class}">{status_text}</span>
        """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="confidence-section">
            <div class="confidence-label-row">
                <span class="confidence-label">Confidence Score</span>
            </div>
            <div class="confidence-value">{confidence:.1f}%</div>
            <div style="margin-top: 12px;">
                <div class="confidence-bar-bg">
                    <div class="confidence-bar-fill" style="width: {min(confidence, 100):.0f}%;"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown('<div class="disease-list">', unsafe_allow_html=True)
        st.markdown('<div class="disease-list-title">📋 Probable Diseases</div>', unsafe_allow_html=True)

        for i, d in enumerate(top_diseases):
            rank_class = "disease-item top" if i == 0 else "disease-item"
            # Find a brief description
            desc = ""
            for key, val in DISEASE_INFO.items():
                if key.lower() in d['condition'].lower():
                    desc = val
                    break
            if not desc and d['is_healthy']:
                desc = "No disease detected — plant appears healthy."
            elif not desc:
                desc = f"Detected condition: {d['condition']}"

            st.markdown(f"""
            <div class="{rank_class}">
                <div class="disease-item-rank">{i + 1}</div>
                <div class="disease-item-info">
                    <div class="disease-item-name">{d['condition']}</div>
                    <div class="disease-item-desc">{desc}</div>
                </div>
                <div class="disease-item-pct">{d['percentage']:.1f}%</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown('</div>', unsafe_allow_html=True)

        cure = CURES.get(top_name, "No specific treatment information available for this condition.")
        if is_healthy:
            display_cure = "Your plant is in excellent health! Continue providing adequate water, sunlight, and nutrients to maintain its vitality." if cure.startswith("The plant is perfectly") else cure
        else:
            display_cure = cure

        st.markdown(f"""
        <div class="treatment-section">
            <div class="treatment-title">💊 Treatment Protocol</div>
            <div class="treatment-text">{display_cure}</div>
        </div>
        """, unsafe_allow_html=True)

        # --- TRANSLATION SECTION ---
        st.markdown("""
        <div class="divider-glow"></div>
        <div class="translation-section">
            <div class="translation-title">🌐 Live Translation</div>
            <div class="translation-subtitle">Translate treatment protocol into Indian regional languages instantly</div>
        </div>
        """, unsafe_allow_html=True)

        lang_col1, lang_col2 = st.columns([1, 3])
        with lang_col1:
            selected_lang = st.selectbox(
                "Language",
                options=list(INDIAN_LANGUAGES.keys()),
                key="translation_lang",
                label_visibility="collapsed",
            )

        lang_code = INDIAN_LANGUAGES[selected_lang]
        translated_cure = ""
        if selected_lang != 'English':
            with st.spinner(f"Translating to {selected_lang}..."):
                translated_cure = translate_text(display_cure, lang_code)

            if translated_cure and translated_cure != display_cure:
                lang_code_display = lang_code.upper()
                st.markdown(f"""
                <div style="margin-top: 0.5rem;">
                    <span class="lang-chip">{selected_lang} ({lang_code_display})</span>
                </div>
                <div class="translated-text">{translated_cure}</div>
                """, unsafe_allow_html=True)
            else:
                st.info(f"Could not translate to {selected_lang}. Showing English text.")
                translated_cure = display_cure
        else:
            st.markdown("""
            <div class="translated-text" style="border-left-color: var(--text-muted); font-style: normal; color: var(--text-muted);">
                Select a language above to translate the treatment protocol.
            </div>
            """, unsafe_allow_html=True)
            translated_cure = display_cure

        # --- DOWNLOAD SECTION ---
        st.markdown("""
        <div class="divider-glow"></div>
        <div class="download-section">
            <div class="download-title">📥 Export Results</div>
            <div class="download-subtitle">Download your diagnosis report as PDF or shareable image</div>
        </div>
        """, unsafe_allow_html=True)

        dl_col1, dl_col2 = st.columns(2)

        with dl_col1:
            st.markdown("""
            <div class="download-card">
                <div class="download-card-icon">📄</div>
                <div class="download-card-title">PDF Report</div>
                <div class="download-card-desc">Full diagnosis report with treatment & translation</div>
            </div>
            """, unsafe_allow_html=True)

            pdf_bytes = generate_pdf(
                plant, condition, confidence, top_diseases,
                display_cure, translated_cure, selected_lang, status,
                st.session_state['image']
            )
            st.download_button(
                label="⬇  Download PDF",
                data=pdf_bytes,
                file_name=f"verdura_report_{plant.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="download_pdf",
            )

        with dl_col2:
            st.markdown("""
            <div class="download-card">
                <div class="download-card-icon">🖼️</div>
                <div class="download-card-title">Image Report</div>
                <div class="download-card-desc">Shareable result card for social media</div>
            </div>
            """, unsafe_allow_html=True)

            img_bytes = generate_result_image(
                plant, condition, confidence, top_diseases,
                display_cure, st.session_state['image']
            )
            st.download_button(
                label="⬇  Download Image",
                data=img_bytes,
                file_name=f"verdura_report_{plant.lower().replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.png",
                mime="image/png",
                use_container_width=True,
                key="download_image",
            )

        st.markdown("""
        <div class="divider-glow"></div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="segmentation-section">
            <div class="segmentation-title">🔍 Computer Vision Analysis</div>
        </div>
        """, unsafe_allow_html=True)

        segmented_img = segment_image(st.session_state['image'])
        st.image(segmented_img, caption="Disease Area Segmentation", use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)


st.markdown("""
<div class="footer-section">
    <p class="footer-text">Built with <span class="footer-brand">Verdura</span> — Deep Learning Plant Disease Detection</p>
</div>
""", unsafe_allow_html=True)
