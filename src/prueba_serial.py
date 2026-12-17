"""Prueba la comunicación con el Arduino sin cámara ni modelo.

Escribe B (buen estado) o M (mal estado) y Enter; q para salir.

Ejemplo:
    python src/prueba_serial.py --puerto COM5
"""
import argparse
import time

import serial


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puerto", required=True)
    ap.add_argument("--baudios", type=int, default=9600)
    args = ap.parse_args()

    with serial.Serial(args.puerto, args.baudios) as arduino:
        time.sleep(2)
        while True:
            orden = input("B / M / q > ").strip().upper()
            if orden == "Q":
                break
            if orden in ("B", "M"):
                arduino.write(orden.encode())
                print(f"enviado {orden}")


if __name__ == "__main__":
    main()
