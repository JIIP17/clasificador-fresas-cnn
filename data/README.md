# Dataset

Fotografías propias tomadas para este proyecto (no es un dataset de terceros):
fresas individuales sobre fondo blanco, cámara réflex digital (mayo de 2024),
JPG de 6000 × 4000 px y unos 4 MB cada una.

| Carpeta | Clase | Imágenes |
|---|---|---|
| `dataset/OpS/` | Óptima (buen estado) | 155 |
| `dataset/nOpS/` | No óptima (mal estado: golpes, moho, pudrición) | 155 |

Total: 310 imágenes, unos 1,3 GB. Por tamaño no se incluyen en el
repositorio; en `docs/img/muestras_dataset.jpg` hay una muestra reducida.

Para entrenar o evaluar, coloca las imágenes así:

```
data/dataset/
├── OpS/
│   └── *.JPG
└── nOpS/
    └── *.JPG
```

o pasa otra ruta con `--datos` (o la variable de entorno `FRESAS_DATOS`).

**Partición:** la de Keras `validation_split=0.2`. En cada clase los archivos
se ordenan por nombre y el primer 20 % (31 por clase, 62 en total) es
validación; el resto (124 por clase) es entrenamiento.
