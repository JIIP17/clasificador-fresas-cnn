"""Clasifica imágenes sueltas de una carpeta y muestra una cuadrícula con la predicción.

Ejemplo:
    python src/clasificar_imagenes.py --carpeta fotos/ --n 16
    python src/clasificar_imagenes.py --carpeta fotos/ --guardar results/cuadricula.png
"""
import argparse
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.preprocessing.image import img_to_array, load_img

import config
import modelos

EXTENSIONES = {".jpg", ".jpeg", ".png"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carpeta", type=Path, required=True)
    ap.add_argument("--modelo", type=Path,
                    default=config.DIR_MODELOS / config.ARQUITECTURAS["mobilenetv2"]["archivo"])
    ap.add_argument("--n", type=int, default=16, help="número de imágenes (máx. 16)")
    ap.add_argument("--guardar", type=Path, default=None, help="guardar la figura en vez de mostrarla")
    args = ap.parse_args()

    imagenes = [p for p in args.carpeta.rglob("*") if p.suffix.lower() in EXTENSIONES]
    if not imagenes:
        raise SystemExit(f"No hay imágenes en {args.carpeta}")
    random.shuffle(imagenes)
    imagenes = imagenes[:min(args.n, 16)]

    modelo = modelos.cargar(args.modelo)
    lado = int(np.ceil(np.sqrt(len(imagenes))))
    fig, ejes = plt.subplots(lado, lado, figsize=(3 * lado, 3 * lado))
    ejes = np.atleast_1d(ejes).ravel()
    for eje in ejes:
        eje.axis("off")

    for eje, ruta in zip(ejes, imagenes):
        img = load_img(ruta, target_size=config.TAM_IMAGEN)
        x = np.expand_dims(img_to_array(img) / 255.0, axis=0)
        clase, confianza = modelos.a_clase(modelo.predict(x, verbose=0))
        nombre = config.NOMBRES_CLASES[config.CLASES[int(clase[0])]]
        eje.imshow(img)
        eje.set_title(f"{nombre}\n{confianza[0]:.2f}", fontsize=9)

    fig.tight_layout()
    if args.guardar:
        fig.savefig(args.guardar, dpi=120)
        print(f"Figura guardada en {args.guardar}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
