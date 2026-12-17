# Modelos

| Archivo | Arquitectura | Tamaño | En el repo |
|---|---|---|---|
| `modelo_fresas_mobilenetv2_100.h5` | MobileNetV2 (TF Hub) | 9,3 MB | Sí |
| `modelo_fresas_efficientnetb0.h5` | EfficientNetB0 | 16,7 MB | No |
| `modelo_fresas_densenet.h5` | DenseNet121 | 29,0 MB | No |
| `modelo_fresas_resnet50.h5` | ResNet50 | 102,7 MB | No (supera el límite de 100 MB de GitHub) |

Solo se versiona el MobileNetV2, que es el que mejor resultado dio y el que
usa la interfaz por defecto. Los demás se regeneran con:

```bash
python src/entrenar.py --arquitectura efficientnetb0
python src/entrenar.py --arquitectura densenet121
python src/entrenar.py --arquitectura resnet50
```

Opciones a futuro para publicar los pesos: adjuntarlos en un *Release* de
GitHub o versionarlos con Git LFS (`git lfs track "models/*.h5"`).
