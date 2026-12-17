"""Interfaz en tiempo real: cámara + modelo + Arduino.

Muestra el video de la cámara; al pulsar «Clasificar» (o en modo continuo)
clasifica el fotograma y, si hay un Arduino conectado, le envía por serie
'B' (fresa en buen estado) o 'M' (fresa en mal estado).

Ejemplos:
    python src/app_clasificador.py                          # sin Arduino
    python src/app_clasificador.py --puerto COM5            # Windows
    python src/app_clasificador.py --puerto /dev/ttyACM0 --continuo
"""
import argparse
import time
import tkinter as tk
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageTk

import config
import modelos

SENAL = {0: b"B", 1: b"M"}  # índice de clase -> byte para el Arduino


class App:
    def __init__(self, raiz, modelo, camara, arduino, continuo, cada_ms):
        self.raiz, self.modelo, self.cap, self.arduino = raiz, modelo, camara, arduino
        self.continuo, self.cada_ms = continuo, cada_ms
        self.ultimo = 0.0

        raiz.title("Clasificación de fresas")
        marco_video = tk.Frame(raiz)
        marco_video.pack(side=tk.LEFT, padx=10, pady=10)
        self.video = tk.Label(marco_video)
        self.video.pack()

        info = tk.Frame(raiz)
        info.pack(side=tk.LEFT, padx=10, pady=10)
        tk.Label(info, text="Clasificación de fresas", font=("Helvetica", 16, "bold")).pack(pady=10)
        estado = tk.Frame(info)
        estado.pack()
        self.luz_buena = tk.Canvas(estado, width=20, height=20, bg="gray")
        self.luz_mala = tk.Canvas(estado, width=20, height=20, bg="gray")
        self.luz_buena.grid(row=0, column=0, padx=5)
        self.luz_mala.grid(row=1, column=0, padx=5)
        tk.Label(estado, text="Buen estado", font=("Helvetica", 12, "bold")).grid(row=0, column=1, sticky="w")
        tk.Label(estado, text="Mal estado", font=("Helvetica", 12, "bold")).grid(row=1, column=1, sticky="w")
        self.texto = tk.Label(info, text="", font=("Helvetica", 12))
        self.texto.pack(pady=10)
        tk.Button(info, text="Clasificar", font=("Helvetica", 12, "bold"),
                  command=self.clasificar).pack(pady=10)
        self.fotograma = None

    def clasificar(self):
        if self.fotograma is None:
            return
        rgb = cv2.cvtColor(cv2.resize(self.fotograma, config.TAM_IMAGEN), cv2.COLOR_BGR2RGB)
        entrada = np.expand_dims(rgb.astype("float32") / 255.0, axis=0)
        clase, confianza = modelos.a_clase(self.modelo.predict(entrada, verbose=0))
        clase, confianza = int(clase[0]), float(confianza[0])
        self.luz_buena.configure(bg="green" if clase == 0 else "gray")
        self.luz_mala.configure(bg="red" if clase == 1 else "gray")
        self.texto.config(text=f"{config.NOMBRES_CLASES[config.CLASES[clase]]}\nConfianza: {confianza:.2f}")
        if self.arduino is not None and self.arduino.is_open:
            self.arduino.write(SENAL[clase])

    def actualizar(self):
        ok, frame = self.cap.read()
        if ok:
            self.fotograma = cv2.flip(frame, 1)
            vista = cv2.cvtColor(cv2.resize(self.fotograma, (550, 400)), cv2.COLOR_BGR2RGB)
            img = ImageTk.PhotoImage(Image.fromarray(vista))
            self.video.config(image=img)
            self.video.image = img
            if self.continuo and time.monotonic() - self.ultimo > self.cada_ms / 1000:
                self.ultimo = time.monotonic()
                self.clasificar()
        self.raiz.after(15, self.actualizar)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modelo", type=Path,
                    default=config.DIR_MODELOS / config.ARQUITECTURAS["mobilenetv2"]["archivo"])
    ap.add_argument("--camara", type=int, default=0, help="índice de la cámara para OpenCV")
    ap.add_argument("--puerto", default=None, help="puerto serie del Arduino (opcional)")
    ap.add_argument("--baudios", type=int, default=9600)
    ap.add_argument("--continuo", action="store_true", help="clasificar sin pulsar el botón")
    ap.add_argument("--cada-ms", type=int, default=1000, help="intervalo en modo continuo")
    args = ap.parse_args()

    modelo = modelos.cargar(args.modelo)
    cap = cv2.VideoCapture(args.camara)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la cámara {args.camara}")

    arduino = None
    if args.puerto:
        import serial
        arduino = serial.Serial(args.puerto, args.baudios)
        time.sleep(2)  # el Arduino se reinicia al abrir el puerto

    raiz = tk.Tk()
    app = App(raiz, modelo, cap, arduino, args.continuo, args.cada_ms)
    app.actualizar()
    try:
        raiz.mainloop()
    finally:
        cap.release()
        if arduino is not None:
            arduino.close()


if __name__ == "__main__":
    main()
