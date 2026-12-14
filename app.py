"""FreshScan AI: Streamlit interface (Arabic).

Run with:  streamlit run app.py
"""
import streamlit as st
from PIL import Image

from freshscan.classifier import gradcam, load_classifier, overlay_heatmap, predict
from freshscan.config import ARABIC_NAMES, CLASSIFIER_PATH, EMOJIS
from freshscan.freshness_score import load_score_model, predict_score
from freshscan.styles import CSS

st.set_page_config(page_title="FreshScan AI", page_icon="🍃", layout="wide")
st.markdown(CSS, unsafe_allow_html=True)

load_classifier = st.cache_resource(load_classifier)
load_score_model = st.cache_resource(load_score_model)


def html(text: str) -> None:
    st.markdown(text, unsafe_allow_html=True)


def read_image(file, error_message: str):
    """Open an uploaded or captured file as RGB; show an error instead of crashing."""
    try:
        return Image.open(file).convert("RGB")
    except Exception:
        st.error(error_message)
        return None


# ── Sidebar ──────────────────────────────────────
with st.sidebar:
    st.markdown("### 🍃 FreshScan AI")
    st.markdown("---")
    st.markdown("**نبذة عن نموذج التصنيف**")
    html("""
    <div style='font-size:0.82rem;color:#5a7a60;line-height:2;'>
    • النموذج: <span style='color:#e8f5eb'>EfficientNetB0</span><br>
    • الفئات: <span style='color:#e8f5eb'>20 فئة</span><br>
    • دقة النموذج: <span style='color:#2dff6e'>~96%</span><br>
    • XAI: <span style='color:#e8f5eb'>Grad-CAM</span>
    </div>""")
    st.markdown("---")
    st.markdown("**الأصناف المدعومة**")
    for en, ar in ARABIC_NAMES.items():
        html(f"<div style='font-size:0.8rem;color:#5a7a60;'>{EMOJIS[en]} {ar}</div>")

# ── Main ─────────────────────────────────────────
st.markdown("## فحص النضارة 🔬")
html('<p style="color:#5a7a60;margin-top:-8px;">ارفع صورة أو التقطها من الكاميرا</p>')

model = load_classifier()
if model is None:
    # Show only the file name, never the server path.
    st.error(f"لم يتم العثور على نموذج التصنيف. يرجى التأكد من وجود ملف `{CLASSIFIER_PATH.name}` في مجلد models.")
    st.stop()
score_model = load_score_model()

tab_upload, tab_camera = st.tabs(["📁  رفع صورة", "📷  كاميرا"])
pil_img = None
with tab_upload:
    uploaded = st.file_uploader("اختر صورة", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    if uploaded:
        pil_img = read_image(uploaded, "عذراً، الملف المرفوع غير صالح كصورة. يرجى رفع ملف صحيح.")
with tab_camera:
    cam = st.camera_input("التقط صورة")
    if cam:
        pil_img = read_image(cam, "حدث خطأ أثناء قراءة الصورة من الكاميرا.")

if pil_img is None:
    html("""
    <div style='background:#162019;border:2px dashed #1e3023;border-radius:16px;
                padding:60px;text-align:center;color:#5a7a60;margin-top:16px;'>
        <div style='font-size:3rem;margin-bottom:12px;'>📤</div>
        <div style='font-size:1.1rem;color:#e8f5eb;font-weight:600;'>
            ارفع صورة او استخدم الكاميرا للبدء
        </div>
    </div>""")
    st.stop()

st.markdown("---")
with st.spinner("جاري التحليل..."):
    result = predict(model, pil_img)
    item = result["item"]
    freshness_score = predict_score(score_model, pil_img) if item == "Strawberry" else None
    try:
        gradcam_img = overlay_heatmap(pil_img, gradcam(model, result["array"], result["class_idx"]))
    except Exception as e:  # keep the technical error in the server log only
        print(f"Grad-CAM generation error: {e}")
        gradcam_img = None

col1, col2, col3 = st.columns(3)

with col1:
    html('<div class="result-card"><div class="card-header">🖼️ الصورة الاصلية</div>')
    st.image(pil_img, use_container_width=True)
    html("</div>")

with col2:
    html('<div class="result-card"><div class="card-header">نتيجة التصنيف</div>')
    if result["is_fresh"]:
        html('<div class="badge-fresh">طازج</div>')
    else:
        html('<div class="badge-rotten">فاسد</div>')
    html(f'<div style="font-size:2.5rem;margin:10px 0;">{EMOJIS.get(item, "?")}</div>')
    html(f'<div class="info-row">النوع: <span>{ARABIC_NAMES.get(item, item)} ({item})</span></div>')
    html(f'<div class="info-row">نسبة الثقة: <span>{result["confidence"] * 100:.1f}%</span></div>')
    html(f'<div class="info-row">الفئة: <span>{result["label"]}</span></div>')
    if freshness_score is not None:
        html(f'<div class="info-row">درجة النضارة: <span>{freshness_score:.2f} / 10</span></div>')
    html("</div>")

with col3:
    html('<div class="result-card"><div class="card-header">🔥 خريطة Grad-CAM</div>')
    if gradcam_img is not None:
        st.image(gradcam_img, use_container_width=True)
        html("""
        <div style='display:flex;gap:12px;flex-wrap:wrap;margin-top:10px;'>
          <span style='font-size:0.75rem;color:#5a7a60;'>🔴 تاثير عالٍ</span>
          <span style='font-size:0.75rem;color:#5a7a60;'>🟡 تاثير متوسط</span>
          <span style='font-size:0.75rem;color:#5a7a60;'>🔵 تاثير منخفض</span>
        </div>""")
    else:
        st.warning("تعذر توليد خريطة التوضيح (Grad-CAM) لهذه الصورة.")
    html("</div>")
