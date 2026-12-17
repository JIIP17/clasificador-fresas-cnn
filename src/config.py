"""Configuración común del proyecto.

Todas las rutas son relativas a la raíz del repositorio y se pueden cambiar
por argumentos de línea de comandos o con las variables de entorno
FRESAS_DATOS y FRESAS_MODELOS.
"""
import os
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent

DIR_DATOS = Path(os.environ.get("FRESAS_DATOS", RAIZ / "data" / "dataset"))
DIR_MODELOS = Path(os.environ.get("FRESAS_MODELOS", RAIZ / "models"))
DIR_RESULTADOS = RAIZ / "results"

TAM_IMAGEN = (224, 224)
TAM_LOTE = 32
FRACCION_VALIDACION = 0.2
SEMILLA = 42

# Orden de clases usado en el entrenamiento: índice 0 = óptima, 1 = no óptima.
CLASES = ["OpS", "nOpS"]
NOMBRES_CLASES = {"OpS": "Óptima (buen estado)", "nOpS": "No óptima (mal estado)"}

# URL del extractor MobileNetV2 usado en el entrenamiento original (TF Hub).
URL_MOBILENETV2_HUB = "https://tfhub.dev/google/imagenet/mobilenet_v2_100_224/feature_vector/5"

# Hiperparámetros tal como se usaron en los experimentos originales.
ARQUITECTURAS = {
    "mobilenetv2": {
        "archivo": "modelo_fresas_mobilenetv2_100.h5",
        "salida": "softmax",
        "dropout": 0.0,
        "l2": 0.0,
        "lr": 1e-3,
        "epocas": 100,
        "aumento": "suave",
    },
    "densenet121": {
        "archivo": "modelo_fresas_densenet.h5",
        "salida": "sigmoid",
        "dropout": 0.5,
        "l2": 0.01,
        "lr": 1e-5,
        "epocas": 20,
        "aumento": "fuerte",
    },
    "efficientnetb0": {
        "archivo": "modelo_fresas_efficientnetb0.h5",
        "salida": "softmax",
        "dropout": 0.3,
        "l2": 0.05,
        "lr": 1e-5,
        "epocas": 100,
        "aumento": "fuerte",
    },
    "resnet50": {
        "archivo": "modelo_fresas_resnet50.h5",
        "salida": "softmax",
        "dropout": 0.0,
        "l2": 0.0,
        "lr": 1e-4,
        "epocas": 20,
        "aumento": "suave",
    },
}

AUMENTO = {
    "suave": dict(rotation_range=30, width_shift_range=0.25, height_shift_range=0.25,
                  shear_range=15, zoom_range=[0.5, 1.5]),
    "fuerte": dict(rotation_range=40, width_shift_range=0.3, height_shift_range=0.3,
                   shear_range=20, zoom_range=[0.4, 1.6], horizontal_flip=True,
                   fill_mode="nearest"),
}
