"""Construcción y carga de los modelos de transferencia de aprendizaje."""
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import regularizers

import config


def _extractor(arquitectura: str):
    forma = (*config.TAM_IMAGEN, 3)
    if arquitectura == "mobilenetv2":
        import tensorflow_hub as hub
        return hub.KerasLayer(config.URL_MOBILENETV2_HUB, input_shape=forma)
    apps = tf.keras.applications
    clases = {"densenet121": apps.DenseNet121,
              "efficientnetb0": apps.EfficientNetB0,
              "resnet50": apps.ResNet50}
    return clases[arquitectura](input_shape=forma, include_top=False,
                                pooling="avg", weights="imagenet")


def construir(arquitectura: str) -> tf.keras.Model:
    """Extractor preentrenado en ImageNet (congelado) + cabeza de clasificación."""
    p = config.ARQUITECTURAS[arquitectura]
    base = _extractor(arquitectura)
    base.trainable = False

    capas = [base]
    if p["dropout"]:
        capas.append(tf.keras.layers.Dropout(p["dropout"]))
    reg = regularizers.l2(p["l2"]) if p["l2"] else None
    if p["salida"] == "sigmoid":
        capas.append(tf.keras.layers.Dense(1, activation="sigmoid", kernel_regularizer=reg))
        perdida = "binary_crossentropy"
    else:
        capas.append(tf.keras.layers.Dense(len(config.CLASES), activation="softmax",
                                           kernel_regularizer=reg))
        perdida = "categorical_crossentropy"

    modelo = tf.keras.Sequential(capas)
    modelo.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=p["lr"]),
                   loss=perdida, metrics=["accuracy"])
    return modelo


def cargar(ruta: Path) -> tf.keras.Model:
    """Carga un .h5; registra KerasLayer por si el modelo usa TF Hub."""
    objetos = {}
    try:
        import tensorflow_hub as hub
        objetos["KerasLayer"] = hub.KerasLayer
    except ImportError:
        pass
    return tf.keras.models.load_model(str(ruta), custom_objects=objetos, compile=False)


def a_clase(predicciones: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Convierte la salida del modelo en (índice de clase, confianza).

    Sirve para cabezas softmax de 2 neuronas y sigmoide de 1 neurona.
    Índice 0 = óptima (OpS), 1 = no óptima (nOpS).
    """
    if predicciones.shape[-1] == 1:
        p = predicciones[:, 0]
        clase = (p > 0.5).astype(int)
        confianza = np.where(clase == 1, p, 1 - p)
    else:
        clase = np.argmax(predicciones, axis=1)
        confianza = predicciones[np.arange(len(clase)), clase]
    return clase, confianza
