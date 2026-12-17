# Clasificador de fresas por calidad con CNN y Arduino

Clasificación de fresas en **óptimas** (buen estado) y **no óptimas** (golpes,
moho, pudrición) con redes convolucionales preentrenadas en ImageNet
(transferencia de aprendizaje), comparando cuatro arquitecturas, y un
actuador con Arduino que recibe la decisión por puerto serie.

> **English summary.** Binary strawberry quality classifier (good vs. defective)
> built with transfer learning on a self-collected dataset of 310 photos.
> Four frozen ImageNet backbones were compared (MobileNetV2, ResNet50,
> DenseNet121, EfficientNetB0). On the 62-image held-out split, MobileNetV2
> reached 85.5 % accuracy, with no defective strawberry passed as good. A
> Tkinter app reads a webcam, classifies the frame and sends `B`/`M` over serial
> to an Arduino that drives the reject output. Training, evaluation and the app
> take all paths as CLI arguments. MIT license.

![Muestras del dataset: arriba óptimas, abajo no óptimas](docs/img/muestras_dataset.jpg)

*Arriba: fresas óptimas. Abajo: no óptimas. Muestra reducida del dataset.*

## Problema

En la selección manual de fresas, separar las que tienen golpes, moho o
pudrición es lento y depende de quien inspecciona. El objetivo es una
inspección visual automática de bajo costo: una cámara, un PC y un Arduino que
activa una salida (LED, relé o compuerta de descarte) según la calidad.

## Dataset

- **Fuente:** fotografías propias del autor, tomadas para este proyecto
  en mayo de 2024 (fresa individual sobre fondo blanco, cámara réflex digital,
  6000 × 4000 px). No es un dataset de terceros.
- **Tamaño:** 310 imágenes, 155 por clase (`OpS` = óptima, `nOpS` = no óptima).
- **No se incluye** en el repositorio por tamaño (≈ 1,3 GB). Estructura y
  partición en [`data/README.md`](data/README.md).
- **Partición:** 80 % entrenamiento / 20 % validación, determinista
  (`validation_split=0.2` de Keras): 248 de entrenamiento y 62 de validación.
- **Aumento de datos** en el entrenamiento: rotación, desplazamientos,
  cizallamiento, zoom y, en algunos modelos, espejo horizontal
  (`src/demo_aumento_datos.py` muestra las transformaciones).

## Modelos comparados

Todos usan el extractor preentrenado **congelado** y una cabeza densa nueva,
con entrada de 224 × 224 y píxeles escalados a [0, 1]. Los hiperparámetros son
los de los experimentos originales (`src/config.py`).

| Arquitectura | Cabeza | Regularización | Tasa de aprendizaje | Épocas |
|---|---|---|---|---|
| MobileNetV2 (TF Hub) | Dense(2, softmax) | — | 1e-3 | 100 |
| ResNet50 | Dense(2, softmax) | — | 1e-4 | 20 |
| DenseNet121 | Dense(1, sigmoid) | Dropout 0,5 + L2 0,01 | 1e-5 | 20 |
| EfficientNetB0 | Dense(2, softmax) | Dropout 0,3 + L2 0,05 | 1e-5 | 100 |

## Resultados

Evaluación de los modelos entrenados sobre las **62 imágenes de validación**
(31 por clase), sin aumento de datos. Se reproducen con
`python src/evaluar.py`; el detalle está en
[`results/metricas.json`](results/metricas.json).

| Modelo | Exactitud | F1 macro | Recall «no óptima» | Parámetros | Tamaño .h5 |
|---|---|---|---|---|---|
| **MobileNetV2** | **85,5 %** | **0,852** | **100 %** | 2,26 M | 9,3 MB |
| ResNet50 | 69,4 % | 0,662 | 38,7 % | 25,6 M | 102,7 MB |
| DenseNet121 | 50,0 % | 0,360 | 96,8 % | 7,04 M | 29,0 MB |
| EfficientNetB0 | 50,0 % | 0,333 | 100 % | 4,05 M | 16,7 MB |

| MobileNetV2 | ResNet50 | DenseNet121 | EfficientNetB0 |
|---|---|---|---|
| ![](results/matriz_confusion_mobilenetv2.png) | ![](results/matriz_confusion_resnet50.png) | ![](results/matriz_confusion_densenet121.png) | ![](results/matriz_confusion_efficientnetb0.png) |

**Lectura:**

- **MobileNetV2** es el mejor y el más liviano. Ninguna fresa en mal estado
  pasó como buena (31/31); su error fue descartar 9 fresas buenas, que en una
  línea de selección es el error menos costoso.
- **ResNet50** acierta todas las buenas pero deja pasar 19 de 31 malas.
- **DenseNet121** y **EfficientNetB0** quedaron al nivel del azar: predicen
  casi todo como «no óptima». Causas probables, no verificadas:
  - DenseNet121: tasa de aprendizaje muy baja (1e-5) para solo 20 épocas.
  - EfficientNetB0: el modelo de Keras normaliza la entrada internamente y
    espera píxeles en [0, 255], pero se entrenó con [0, 1].
  
  Son los siguientes experimentos a repetir.
- **Limitación:** 62 imágenes de validación es poco; las cifras tienen
  un margen amplio y deberían confirmarse con más datos o validación cruzada.

## Hardware y flujo

```mermaid
flowchart LR
    A[Cámara USB / webcam] --> B[PC: app_clasificador.py<br/>OpenCV + Tkinter]
    B --> C[CNN MobileNetV2<br/>224x224]
    C -->|óptima| D["serie: 'B'"]
    C -->|no óptima| E["serie: 'M'"]
    D --> F[Arduino UNO<br/>9600 baudios]
    E --> F
    F --> G[Salida: LED / relé /<br/>compuerta de descarte]
```

```
 Cámara ──USB──> PC (modelo CNN) ──USB serie──> Arduino ──pin──> LED / relé
                                    'B' = buena (ALTO)
                                    'M' = mala  (BAJO)
```

- **Arduino** (`arduino/clasificador_fresas/clasificador_fresas.ino`): lee un
  carácter por serie a 9600 baudios; `B` pone la salida en ALTO y `M` en BAJO.
  Por defecto usa el LED integrado (pin 13 en el UNO); `PIN_SALIDA` se cambia
  para manejar un relé o un servo de descarte.
- **Cámara:** cualquier cámara que abra OpenCV (índice con `--camara`).

## Cómo correrlo

Requisitos: Python 3.11 (TensorFlow 2.14/2.15 con Keras 2; la capa de
TF Hub del MobileNetV2 no funciona con Keras 3).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

Clasificar con cámara (el modelo MobileNetV2 viene en `models/`):

```bash
python src/app_clasificador.py                      # solo interfaz
python src/app_clasificador.py --puerto COM5        # con Arduino (Windows)
python src/app_clasificador.py --puerto /dev/ttyACM0 --continuo
```

Probar solo el Arduino (sube antes el `.ino` con el IDE de Arduino):

```bash
python src/prueba_serial.py --puerto COM5
```

Con el dataset en `data/dataset/` (u otra ruta con `--datos`):

```bash
python src/entrenar.py --arquitectura mobilenetv2   # o resnet50, densenet121, efficientnetb0
python src/evaluar.py                               # métricas y matrices en results/
python src/clasificar_imagenes.py --carpeta data/dataset/nOpS --n 16
python src/demo_aumento_datos.py --imagen data/dataset/OpS/<foto>.JPG
```

La primera vez, el MobileNetV2 descarga el extractor desde TF Hub y los demás
modelos descargan los pesos de ImageNet desde Keras.

## Estructura

```
├── arduino/clasificador_fresas/clasificador_fresas.ino   # actuador por serie
├── data/README.md            # descripción del dataset (imágenes no incluidas)
├── docs/img/                 # muestra del dataset
├── models/                   # MobileNetV2 entrenado + cómo regenerar el resto
├── results/                  # métricas y matrices de confusión
└── src/
    ├── config.py             # rutas, clases e hiperparámetros
    ├── datos.py              # generadores y partición
    ├── modelos.py            # construcción y carga de modelos
    ├── entrenar.py           # entrenamiento por arquitectura
    ├── evaluar.py            # evaluación y matrices de confusión
    ├── app_clasificador.py   # interfaz con cámara + Arduino
    ├── clasificar_imagenes.py
    ├── demo_aumento_datos.py
    └── prueba_serial.py
```

## Autor y licencia

Jose Luis Lipa Cerna, Ingeniero Mecatrónico. Proyecto de 2024.
Código bajo licencia [MIT](LICENSE).
