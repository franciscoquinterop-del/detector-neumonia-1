# 🫁 Detector de Neumonía con IA

Sistema de detección de neumonía en radiografías de tórax usando Deep Learning (MobileNetV2 + Transfer Learning).

## Tecnologías
- Python 3.10
- TensorFlow / Keras
- Streamlit
- Docker
- pytest

## Estructura del proyecto
```
neumonia/
├── app.py                  # Aplicación web principal (Streamlit)
├── src/
│   ├── predictor.py        # Lógica de carga, preprocesamiento y predicción
│   └── model.py            # Construcción y carga del modelo
├── tests/
│   └── test_predictor.py   # Pruebas unitarias con pytest
├── models/                 # Modelos entrenados (.h5)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Requisitos del sistema
| Característica | Descripción |
|---|---|
| Carga de imagen | El usuario sube una radiografía JPG/PNG |
| Visualización | La imagen se muestra en pantalla tras cargarla |
| Predicción | El modelo clasifica como NORMAL o NEUMONÍA |

## Instalación local

```bash
# 1. Clonar el repositorio
git clone <URL_DEL_REPOSITORIO>
cd neumonia

# 2. Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. Ejecutar la app
streamlit run app.py
```

## Ejecución con Docker

```bash
# Construir y levantar el contenedor
docker-compose up --build

# Acceder en el navegador
# http://localhost:8501
```

## Pruebas unitarias

```bash
pytest tests/ -v
```

Las pruebas cubren:
- `test_preprocess_image`: verifica forma, normalización y dtype del preprocesamiento
- `test_predict`: verifica etiquetas, rangos de confianza y probabilidad

## Uso del sistema
1. Abrir `http://localhost:8501`
2. Cargar una imagen de radiografía de tórax (JPG o PNG)
3. Ver la imagen cargada en pantalla
4. Presionar **"Analizar imagen"**
5. El sistema mostrará: NORMAL o NEUMONÍA con porcentaje de confianza

> ⚠️ Este sistema es una herramienta académica. No reemplaza el diagnóstico médico profesional.
