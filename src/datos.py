"""Generadores de datos de entrenamiento y validación.

La partición es la de Keras `ImageDataGenerator(validation_split=0.2)`:
dentro de cada clase, los archivos se ordenan por nombre y el primer 20 %
queda para validación. Es determinista, así que todos los modelos se
entrenaron y se evalúan sobre las mismas imágenes de validación.
"""
from pathlib import Path

from tensorflow.keras.preprocessing.image import ImageDataGenerator

import config


def _modo_clase(salida: str) -> str:
    return "binary" if salida == "sigmoid" else "categorical"


def generadores_entrenamiento(dir_datos: Path, aumento: str, salida: str):
    """Devuelve (entrenamiento, validación) con aumento de datos, como en el entrenamiento original."""
    datagen = ImageDataGenerator(rescale=1.0 / 255,
                                 validation_split=config.FRACCION_VALIDACION,
                                 **config.AUMENTO[aumento])
    comunes = dict(target_size=config.TAM_IMAGEN, batch_size=config.TAM_LOTE,
                   class_mode=_modo_clase(salida), classes=config.CLASES,
                   seed=config.SEMILLA)
    entrenamiento = datagen.flow_from_directory(str(dir_datos), subset="training",
                                                shuffle=True, **comunes)
    validacion = datagen.flow_from_directory(str(dir_datos), subset="validation",
                                             shuffle=True, **comunes)
    return entrenamiento, validacion


def generador_evaluacion(dir_datos: Path, salida: str = "softmax"):
    """Subconjunto de validación sin aumento ni barajado (para métricas reproducibles)."""
    datagen = ImageDataGenerator(rescale=1.0 / 255,
                                 validation_split=config.FRACCION_VALIDACION)
    return datagen.flow_from_directory(str(dir_datos), subset="validation",
                                       target_size=config.TAM_IMAGEN,
                                       batch_size=config.TAM_LOTE,
                                       class_mode=_modo_clase(salida),
                                       classes=config.CLASES, shuffle=False)
