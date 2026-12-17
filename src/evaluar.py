"""Evalúa los modelos entrenados sobre el subconjunto de validación (sin aumento de datos).

Genera en results/:
  - metricas.json             exactitud, precisión, exhaustividad y F1 por modelo
  - matriz_confusion_<arq>.png

Ejemplo:
    python src/evaluar.py
    python src/evaluar.py --arquitecturas mobilenetv2 resnet50 --datos ruta/al/dataset
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import config
import datos
import modelos


def guardar_matriz(cm: np.ndarray, titulo: str, ruta: Path):
    etiquetas = ["Óptima", "No óptima"]
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(2), etiquetas)
    ax.set_yticks(range(2), etiquetas)
    ax.set_xlabel("Predicha")
    ax.set_ylabel("Real")
    ax.set_title(titulo)
    umbral = cm.max() / 2
    for i, j in np.ndindex(cm.shape):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > umbral else "black", fontsize=13)
    fig.tight_layout()
    fig.savefig(ruta, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arquitecturas", nargs="+", default=list(config.ARQUITECTURAS),
                    choices=list(config.ARQUITECTURAS))
    ap.add_argument("--datos", type=Path, default=config.DIR_DATOS)
    ap.add_argument("--modelos", type=Path, default=config.DIR_MODELOS)
    ap.add_argument("--salida", type=Path, default=config.DIR_RESULTADOS)
    args = ap.parse_args()

    args.salida.mkdir(parents=True, exist_ok=True)
    resultados = {}
    for arq in args.arquitecturas:
        ruta = args.modelos / config.ARQUITECTURAS[arq]["archivo"]
        if not ruta.exists():
            print(f"[{arq}] no se encontró {ruta.name}; se omite")
            continue
        print(f"[{arq}] cargando {ruta.name}")
        modelo = modelos.cargar(ruta)
        gen = datos.generador_evaluacion(args.datos)
        pred = modelo.predict(gen, verbose=0)
        y_pred, _ = modelos.a_clase(pred)
        y_true = gen.classes
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        rep = classification_report(y_true, y_pred, labels=[0, 1], target_names=config.CLASES,
                                    output_dict=True, zero_division=0)
        resultados[arq] = {
            "archivo": ruta.name,
            "tamano_mb": round(ruta.stat().st_size / 1e6, 1),
            "parametros": int(modelo.count_params()),
            "imagenes_validacion": int(len(y_true)),
            "exactitud": round(float(accuracy_score(y_true, y_pred)), 4),
            "f1_macro": round(float(rep["macro avg"]["f1-score"]), 4),
            "por_clase": {c: {k: round(float(rep[c][k]), 4) for k in ("precision", "recall", "f1-score")}
                          for c in config.CLASES},
            "matriz_confusion": cm.tolist(),
        }
        guardar_matriz(cm, arq, args.salida / f"matriz_confusion_{arq}.png")
        print(f"[{arq}] exactitud={resultados[arq]['exactitud']}  matriz={cm.tolist()}")

    with open(args.salida / "metricas.json", "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    print(f"Métricas guardadas en {args.salida / 'metricas.json'}")


if __name__ == "__main__":
    main()
