"""
Módulo de predicción de neumonía a partir de imágenes de radiografía.
"""
import numpy as np
from PIL import Image


IMG_SIZE = (224, 224)
LABELS = {0: "NORMAL", 1: "NEUMONÍA"}
CONFIDENCE_THRESHOLD = 0.5


def load_image(image_source) -> Image.Image:
    """
    Carga una imagen desde un archivo o path.
    
    Args:
        image_source: Path del archivo o objeto de archivo (UploadedFile de Streamlit).
    
    Returns:
        Imagen PIL en modo RGB.
    
    Raises:
        ValueError: Si la imagen no se puede cargar.
    """
    try:
        img = Image.open(image_source).convert("RGB")
        return img
    except Exception as e:
        raise ValueError(f"No se pudo cargar la imagen: {e}")


def preprocess_image(img: Image.Image) -> np.ndarray:
    """
    Preprocesa la imagen para pasarla al modelo:
    - Redimensiona a IMG_SIZE
    - Normaliza pixeles al rango [0, 1]
    - Agrega dimensión batch
    
    Args:
        img: Imagen PIL en modo RGB.
    
    Returns:
        Array numpy con forma (1, 224, 224, 3).
    """
    img_resized = img.resize(IMG_SIZE)
    img_array = np.array(img_resized, dtype=np.float32) / 255.0
    img_batch = np.expand_dims(img_array, axis=0)
    return img_batch


def predict(model, img: Image.Image) -> dict:
    """
    Ejecuta la predicción de neumonía sobre la imagen.
    
    Args:
        model: Modelo de Keras cargado.
        img: Imagen PIL preprocesada.
    
    Returns:
        Diccionario con:
            - 'label': 'NORMAL' o 'NEUMONÍA'
            - 'confidence': porcentaje de confianza (0-100)
            - 'probability': probabilidad cruda del modelo (0-1)
    """
    img_array = preprocess_image(img)
    prediction = model.predict(img_array, verbose=0)
    probability = float(prediction[0][0])

    label = LABELS[1] if probability >= CONFIDENCE_THRESHOLD else LABELS[0]
    confidence = probability if probability >= CONFIDENCE_THRESHOLD else 1 - probability

    return {
        "label": label,
        "confidence": round(confidence * 100, 2),
        "probability": probability,
    }


def get_result_color(label: str) -> str:
    """
    Retorna el color asociado al resultado para mostrarlo en la UI.
    
    Args:
        label: 'NORMAL' o 'NEUMONÍA'
    
    Returns:
        String de color en formato hex.
    """
    return "#e74c3c" if label == "NEUMONÍA" else "#27ae60"
