import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image
from streamlit_paste_button import paste_image_button

# ── Configuración ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Chihuahua vs Muffin",
    page_icon="🐶",
    layout="centered"
)

# ── CSS ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .result-box {
        padding: 1.5rem;
        border-radius: 12px;
        text-align: center;
        margin: 1rem 0;
        font-size: 2rem;
        font-weight: bold;
        letter-spacing: 0.05em;
    }
    .chihuahua {
        background: #e8f4fd;
        border: 2px solid #3498db;
        color: #1a5276;
    }
    .muffin {
        background: #fef9e7;
        border: 2px solid #f39c12;
        color: #784212;
    }
    .prob-row {
        display: flex;
        justify-content: space-between;
        font-size: 1rem;
        margin: 0.2rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ── Cargar modelo ──────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return tf.keras.models.load_model("modelo_chihuahua_muffin.keras")

model = load_model()
IMG_SIZE  = (160, 160)
CLASS_NAMES = ["chihuahua", "muffin"]

# ── Función de predicción ──────────────────────────────────────────────────
def predict(image: Image.Image):
    img = image.convert("RGB").resize(IMG_SIZE)
    arr = np.expand_dims(np.array(img, dtype=np.float32), axis=0)
    prob = float(model.predict(arr, verbose=0)[0][0])
    clase_idx = int(prob > 0.5)
    clase = CLASS_NAMES[clase_idx]
    confianza = prob if clase_idx == 1 else 1 - prob
    return clase, confianza, prob

def mostrar_resultado(image: Image.Image):
    col_img, col_res = st.columns([1, 1], gap="large")

    with col_img:
        st.image(image, caption="Imagen analizada", use_container_width=True)

    with col_res:
        with st.spinner("Analizando..."):
            clase, confianza, prob_raw = predict(image)

        emoji      = "🐶" if clase == "chihuahua" else "🧁"
        css_class  = clase

        st.markdown(f"""
        <div class="result-box {css_class}">
            {emoji} {clase.capitalize()}
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Confianza del modelo:**")
        st.progress(confianza, text=f"{confianza * 100:.1f}%")

        st.markdown("---")
        st.markdown("**Probabilidades:**")

        p_chihuahua = (1 - prob_raw) * 100
        p_muffin    = prob_raw * 100

        st.markdown(f"🐶 Chihuahua")
        st.progress(p_chihuahua / 100, text=f"{p_chihuahua:.1f}%")

        st.markdown(f"🧁 Muffin")
        st.progress(p_muffin / 100, text=f"{p_muffin:.1f}%")

# ── Cabecera ───────────────────────────────────────────────────────────────
st.title("🐶 Chihuahua vs Muffin")
st.markdown(
    "Sube una imagen o pégala desde el portapapeles y el modelo "
    "(**MobileNetV2** preentrenado en ImageNet) decidirá si es un "
    "**Chihuahua** o un **Muffin**."
)
st.markdown("---")

# ── Tabs ───────────────────────────────────────────────────────────────────
tab1, tab2 = st.tabs(["📁  Subir imagen", "📋  Pegar del portapapeles"])

with tab1:
    uploaded = st.file_uploader(
        "Selecciona una imagen (jpg, png, webp)",
        type=["jpg", "jpeg", "png", "webp"],
        label_visibility="visible"
    )
    if uploaded:
        mostrar_resultado(Image.open(uploaded))

with tab2:
    st.markdown("Copia una imagen (`Ctrl+C`) y pulsa el botón:")
    paste_result = paste_image_button(
        label="📋  Pegar imagen del portapapeles",
        key="paste_btn"
    )
    if paste_result.image_data is not None:
        mostrar_resultado(paste_result.image_data)