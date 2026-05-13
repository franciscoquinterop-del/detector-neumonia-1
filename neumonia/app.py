"""
Aplicación web para detección de Neumonía en radiografías de tórax.
Desarrollada con Streamlit + TensorFlow/Keras.
"""
import streamlit as st
from PIL import Image
import sys
import os

sys.path.insert(0, os.path.dirname(__file__))

from predictor import load_image, predict, get_result_color
from model import load_model


# ── Configuración de la página ──────────────────────────────────────────────
st.set_page_config(
    page_title="Detector de Neumonía",
    page_icon="🫁",
    layout="centered",
)

# ── Estilos personalizados ───────────────────────────────────────────────────
st.markdown(
    """
    <style>
    .result-box {
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        font-size: 1.4rem;
        font-weight: 600;
        text-align: center;
        color: white;
        margin-top: 1rem;
    }
    .confidence-text {
        text-align: center;
        font-size: 1rem;
        color: #666;
        margin-top: 0.3rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Encabezado ───────────────────────────────────────────────────────────────
st.title("🫁 Detector de Neumonía")
st.markdown(
    "Carga una radiografía de tórax y el sistema analizará si presenta signos de **neumonía**."
)
st.divider()


# ── Carga del modelo (cacheado para no recargar en cada interacción) ─────────
@st.cache_resource(show_spinner="Cargando modelo de IA...")
def get_model():
    return load_model("models/neumonia_model.h5")


model = get_model()

# ── Sección de carga de imagen ───────────────────────────────────────────────
st.subheader("📤 Cargar imagen de radiografía")
uploaded_file = st.file_uploader(
    "Selecciona una imagen (JPG, JPEG o PNG)",
    type=["jpg", "jpeg", "png"],
    help="La imagen debe ser una radiografía de tórax en vista frontal (AP o PA).",
)

if uploaded_file is not None:

    # ── Mostrar imagen cargada ───────────────────────────────────────────────
    st.subheader("🖼️ Imagen cargada")
    try:
        img = load_image(uploaded_file)
        st.image(img, caption=f"Archivo: {uploaded_file.name}", use_container_width=True)
    except ValueError as e:
        st.error(f"Error al cargar la imagen: {e}")
        st.stop()

    st.divider()

    # ── Botón de predicción ──────────────────────────────────────────────────
    st.subheader("🔬 Análisis de neumonía")
    if st.button("Analizar imagen", type="primary", use_container_width=True):
        with st.spinner("Analizando radiografía..."):
            result = predict(model, img)

        color = get_result_color(result["label"])

        st.markdown(
            f'<div class="result-box" style="background-color:{color};">'
            f'Resultado: {result["label"]}'
            f"</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<p class="confidence-text">Confianza: {result["confidence"]}%</p>',
            unsafe_allow_html=True,
        )

        # Detalles adicionales en un expander
        with st.expander("Ver detalles técnicos"):
            st.json(
                {
                    "Etiqueta": result["label"],
                    "Confianza (%)": result["confidence"],
                    "Probabilidad cruda": round(result["probability"], 4),
                    "Umbral de decisión": 0.5,
                }
            )
else:
    st.info("⬆️ Por favor, carga una imagen para comenzar el análisis.")

# ── Pie de página ────────────────────────────────────────────────────────────
st.divider()
st.markdown(
    "<small>⚠️ Este sistema es una herramienta de apoyo académico. "
    "No reemplaza el diagnóstico médico profesional.</small>",
    unsafe_allow_html=True,
)
