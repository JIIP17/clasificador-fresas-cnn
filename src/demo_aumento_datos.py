"""Muestra las transformaciones de aumento de datos aplicadas a una imagen.

Ejemplo:
    python src/demo_aumento_datos.py --imagen data/dataset/OpS/IMG_0001.JPG
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageEnhance, ImageOps


def recorte_central(img, fx=0.5, fy=0.9):
    w, h = img.size
    cw, ch = int(w * fx), int(h * fy)
    x, y = w // 2 - cw // 2, h // 2 - ch // 2
    return img.crop((x, y, x + cw, y + ch))


def desplazar(img, dx=0, dy=0):
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, dx, 0, 1, dy))


def cizallar(img, grados):
    return img.transform(img.size, Image.Transform.AFFINE, (1, np.tan(np.radians(grados)), 0, 0, 1, 0))


def acercar(img, factor):
    w, h = img.size
    cw, ch = int(w / factor), int(h / factor)
    x, y = w // 2 - cw // 2, h // 2 - ch // 2
    return img.crop((x, y, x + cw, y + ch)).resize((w, h), Image.Resampling.LANCZOS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--imagen", type=Path, required=True)
    ap.add_argument("--guardar", type=Path, default=None)
    args = ap.parse_args()

    base = recorte_central(ImageOps.exif_transpose(Image.open(args.imagen)).convert("RGB"))
    variantes = [
        ("Original", base),
        ("Brillo", ImageEnhance.Brightness(base).enhance(1.5)),
        ("Rotación", base.rotate(15, expand=True)),
        ("Desplazamiento horizontal", desplazar(base, dx=100)),
        ("Desplazamiento vertical", desplazar(base, dy=100)),
        ("Cizallamiento", cizallar(base, 10)),
        ("Zoom", acercar(base, 1.5)),
        ("Contraste", ImageEnhance.Contrast(base).enhance(2)),
        ("Espejo", ImageOps.mirror(base)),
    ]
    fig, ejes = plt.subplots(3, 3, figsize=(12, 10))
    for eje, (titulo, img) in zip(ejes.ravel(), variantes):
        eje.imshow(img)
        eje.set_title(titulo)
        eje.axis("off")
    fig.tight_layout()
    if args.guardar:
        fig.savefig(args.guardar, dpi=110)
    else:
        plt.show()


if __name__ == "__main__":
    main()
