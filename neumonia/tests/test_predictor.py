"""
Pruebas unitarias para el sistema de detección de neumonía.
Ejecutar con: pytest tests/ -v
"""
import numpy as np
import pytest
from PIL import Image
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from predictor import (
    load_image,
    preprocess_image,
    predict,
    get_result_color,
    IMG_SIZE,
    LABELS,
)


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_rgb_image():
    """Imagen RGB de prueba (224x224 píxeles blancos)."""
    return Image.new("RGB", (300, 300), color=(200, 200, 200))


@pytest.fixture
def sample_grayscale_image():
    """Imagen en escala de grises (como una radiografía real)."""
    return Image.new("L", (400, 400), color=128)


@pytest.fixture
def mock_model_normal():
    """Modelo simulado que siempre predice NORMAL (probabilidad baja)."""
    class FakeModel:
        def predict(self, x, verbose=0):
            return np.array([[0.1]])  # probabilidad baja → NORMAL
    return FakeModel()


@pytest.fixture
def mock_model_neumonia():
    """Modelo simulado que siempre predice NEUMONÍA (probabilidad alta)."""
    class FakeModel:
        def predict(self, x, verbose=0):
            return np.array([[0.9]])  # probabilidad alta → NEUMONÍA
    return FakeModel()


# ─────────────────────────────────────────────────────────────────────────────
# Prueba 1: preprocess_image
# Verifica que la imagen se redimensiona y normaliza correctamente
# ─────────────────────────────────────────────────────────────────────────────

class TestPreprocessImage:

    def test_output_shape_is_correct(self, sample_rgb_image):
        """La salida debe tener forma (1, 224, 224, 3)."""
        result = preprocess_image(sample_rgb_image)
        assert result.shape == (1, IMG_SIZE[0], IMG_SIZE[1], 3), (
            f"Se esperaba (1, 224, 224, 3) pero se obtuvo {result.shape}"
        )

    def test_pixel_values_normalized(self, sample_rgb_image):
        """Todos los valores de píxel deben estar en el rango [0, 1]."""
        result = preprocess_image(sample_rgb_image)
        assert result.min() >= 0.0, "Hay valores negativos en la imagen preprocesada"
        assert result.max() <= 1.0, "Hay valores mayores a 1 en la imagen preprocesada"

    def test_grayscale_converted_to_rgb(self, sample_grayscale_image):
        """Una imagen en escala de grises convertida a RGB debe tener 3 canales."""
        rgb_img = sample_grayscale_image.convert("RGB")
        result = preprocess_image(rgb_img)
        assert result.shape[-1] == 3, "La imagen debe tener 3 canales después de convertir a RGB"

    def test_dtype_is_float32(self, sample_rgb_image):
        """El array resultante debe ser float32."""
        result = preprocess_image(sample_rgb_image)
        assert result.dtype == np.float32, f"Se esperaba float32 pero se obtuvo {result.dtype}"


# ─────────────────────────────────────────────────────────────────────────────
# Prueba 2: predict
# Verifica que la función retorna el formato y valores correctos
# ─────────────────────────────────────────────────────────────────────────────

class TestPredict:

    def test_returns_dict_with_required_keys(self, mock_model_normal, sample_rgb_image):
        """El resultado debe ser un diccionario con 'label', 'confidence' y 'probability'."""
        result = predict(mock_model_normal, sample_rgb_image)
        assert isinstance(result, dict), "predict() debe retornar un diccionario"
        assert "label" in result, "Falta la clave 'label' en el resultado"
        assert "confidence" in result, "Falta la clave 'confidence' en el resultado"
        assert "probability" in result, "Falta la clave 'probability' en el resultado"

    def test_normal_prediction_label(self, mock_model_normal, sample_rgb_image):
        """Un modelo con probabilidad 0.1 debe predecir NORMAL."""
        result = predict(mock_model_normal, sample_rgb_image)
        assert result["label"] == "NORMAL", (
            f"Se esperaba NORMAL pero se obtuvo {result['label']}"
        )

    def test_neumonia_prediction_label(self, mock_model_neumonia, sample_rgb_image):
        """Un modelo con probabilidad 0.9 debe predecir NEUMONÍA."""
        result = predict(mock_model_neumonia, sample_rgb_image)
        assert result["label"] == "NEUMONÍA", (
            f"Se esperaba NEUMONÍA pero se obtuvo {result['label']}"
        )

    def test_confidence_range(self, mock_model_normal, sample_rgb_image):
        """La confianza debe estar entre 0 y 100."""
        result = predict(mock_model_normal, sample_rgb_image)
        assert 0 <= result["confidence"] <= 100, (
            f"La confianza {result['confidence']} está fuera del rango [0, 100]"
        )

    def test_probability_range(self, mock_model_neumonia, sample_rgb_image):
        """La probabilidad cruda debe estar entre 0 y 1."""
        result = predict(mock_model_neumonia, sample_rgb_image)
        assert 0.0 <= result["probability"] <= 1.0, (
            f"La probabilidad {result['probability']} está fuera del rango [0, 1]"
        )

    def test_get_result_color_normal(self):
        """El color para NORMAL debe ser verde."""
        assert get_result_color("NORMAL") == "#27ae60"

    def test_get_result_color_neumonia(self):
        """El color para NEUMONÍA debe ser rojo."""
        assert get_result_color("NEUMONÍA") == "#e74c3c"
