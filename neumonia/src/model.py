"""
Script para construir el modelo de detección de neumonía.
Usa MobileNetV2 con transfer learning (preentrenado en ImageNet).
"""
import os
import numpy as np


def build_model():
    """
    Construye un modelo CNN basado en MobileNetV2 para clasificación binaria.
    
    Returns:
        Modelo Keras compilado.
    """
    import tensorflow as tf
    from tensorflow.keras import layers, Model
    from tensorflow.keras.applications import MobileNetV2

    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights="imagenet",
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = base_model(inputs, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = Model(inputs, outputs)
    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def save_model(model, path: str = "models/neumonia_model.keras"):
    """Guarda el modelo en disco usando Keras 3 format (.keras)."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    model.save(path)
    print(f"Modelo guardado en {path}")


def load_model(path: str = "models/neumonia_model.keras"):
    """
    Carga el modelo desde disco. Si no existe, lo construye y guarda.
    
    Args:
        path: Ruta al archivo .keras del modelo.
    
    Returns:
        Modelo Keras listo para inferencia.
    """
    import tensorflow as tf

    if os.path.exists(path):
        print(f"Cargando modelo desde {path}")
        return tf.keras.models.load_model(path)
    else:
        print("Modelo no encontrado. Construyendo modelo base...")
        model = build_model()
        save_model(model, path)
        return model


if __name__ == "__main__":
    model = build_model()
    save_model(model)
    print("Modelo creado exitosamente.")
    print(model.summary())
