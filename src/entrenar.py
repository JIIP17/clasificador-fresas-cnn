"""Entrena un clasificador de fresas (óptima / no óptima) por transferencia de aprendizaje.

Ejemplo:
    python src/entrenar.py --arquitectura mobilenetv2
    python src/entrenar.py --arquitectura resnet50 --epocas 20 --datos ruta/al/dataset
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config
import datos
import modelos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arquitectura", required=True, choices=sorted(config.ARQUITECTURAS))
    ap.add_argument("--datos", type=Path, default=config.DIR_DATOS,
                    help="carpeta con subcarpetas OpS/ y nOpS/")
    ap.add_argument("--modelos", type=Path, default=config.DIR_MODELOS,
                    help="carpeta donde se guarda el .h5")
    ap.add_argument("--epocas", type=int, default=None,
                    help="por defecto, las del experimento original")
    args = ap.parse_args()

    p = config.ARQUITECTURAS[args.arquitectura]
    epocas = args.epocas or p["epocas"]

    entrenamiento, validacion = datos.generadores_entrenamiento(args.datos, p["aumento"], p["salida"])
    modelo = modelos.construir(args.arquitectura)
    modelo.summary()

    historia = modelo.fit(entrenamiento, epochs=epocas, validation_data=validacion)

    args.modelos.mkdir(parents=True, exist_ok=True)
    ruta_modelo = args.modelos / p["archivo"]
    modelo.save(str(ruta_modelo))
    print(f"Modelo guardado en {ruta_modelo}")

    config.DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(7, 4))
    for clave in ("accuracy", "val_accuracy", "loss", "val_loss"):
        plt.plot(historia.history[clave], label=clave)
    plt.xlabel("Época")
    plt.ylabel("Valor")
    plt.ylim([0, 1])
    plt.title(f"Curvas de entrenamiento - {args.arquitectura}")
    plt.legend(loc="lower right")
    plt.tight_layout()
    ruta_curvas = config.DIR_RESULTADOS / f"curvas_{args.arquitectura}.png"
    plt.savefig(ruta_curvas, dpi=120)
    print(f"Curvas guardadas en {ruta_curvas}")


if __name__ == "__main__":
    main()
