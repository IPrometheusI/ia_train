<div align="center">

# Detección local de drones

Pipeline de visión por computadora para capturar muestras, entrenar clasificadores clásicos y detectar drones en tiempo real desde una cámara.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab?logo=python&logoColor=white)
![OpenCV](https://img.shields.io/badge/visi%C3%B3n-OpenCV-5c3ee8?logo=opencv&logoColor=white)
![scikit-learn](https://img.shields.io/badge/ML-scikit--learn-f7931e?logo=scikitlearn&logoColor=white)
![Local](https://img.shields.io/badge/procesamiento-100%25%20local-2ea44f)
![Tests](https://img.shields.io/badge/tests-5%20passed-2ea44f)

[Teoría histórica](docs/theory.md) · [Changelog](CHANGELOG.md)

</div>

## Flujo del proyecto

```mermaid
flowchart LR
    A[Webcam] --> B[ia-capture]
    B -->|features.npy + labels.npy| C[ia-train]
    C -->|model.joblib| D[ia-demo]
    D -->|Predicción y recuadro| E[Usuario]
```

## Descripción

El proyecto utiliza descriptores visuales extraídos con OpenCV y modelos de scikit-learn. Todo el procesamiento ocurre localmente: no necesita APIs, servicios en la nube ni conexión a Internet.

El flujo tiene tres etapas:

1. `ia-capture` captura frames y guarda características con sus etiquetas.
2. `ia-train` entrena y evalúa un modelo SVM, Random Forest o Ensemble.
3. `ia-demo` realiza inferencia en vivo, suaviza las predicciones y localiza el objeto en movimiento más grande.

## Instalación

En macOS con Apple Silicon se recomienda Miniforge, aunque el paquete funciona en cualquier entorno compatible con Python y OpenCV:

```bash
brew install --cask miniforge
conda create -n dronedet python=3.11 -y
conda activate dronedet
python -m pip install -e ".[dev]"
```

La instalación crea los comandos `ia-capture`, `ia-train` e `ia-demo`.

## Uso

### 1. Capturar muestras

```bash
ia-capture --device 0 --sample-ms 100 --feature-set extended
```

Durante la captura:

| Tecla | Acción |
|:---:|---|
| `1` | Etiquetar como `hay_drone` |
| `2` | Etiquetar como `no_drone` |
| `0` | Pausar el muestreo |
| `Q` | Finalizar y guardar |

### 2. Entrenar

```bash
ia-train --model svm --class-weight balanced --log-run
```

Modelos disponibles:

| Opción | Modelo |
|:---:|---|
| `svm` | SVM con kernel RBF |
| `rf` | Random Forest |
| `ensemble` | Votación suave SVM + Random Forest |

Las opciones `--grid`, `--pca` y `--power-tx` permiten explorar hiperparámetros y transformaciones adicionales.

### 3. Ejecutar la demo

```bash
ia-demo --model model.joblib --device 0 --smooth 7 --feature-set extended
```

La demo muestra la clase estimada, su confianza cuando está disponible y un recuadro aproximado alrededor del objeto en movimiento. El `feature-set` debe coincidir con el utilizado al capturar los datos.

## Características visuales

- `basic`: HOG, histogramas HSV, momentos de Hu, estadísticas ORB, densidad de bordes y medida de enfoque.
- `extended`: agrega LBP, respuestas Gabor y estadísticas geométricas del contorno principal.

## Archivos generados

| Archivo | Contenido |
|---|---|
| `features.npy` / `labels.npy` | Dataset numérico y etiquetas |
| `metadata.json` | Configuración y conteo de la captura |
| `model.joblib` | Pipeline entrenado |
| `report.txt` | Métricas de clasificación |
| `confusion_matrix.csv` | Matriz de confusión |
| `logs/training_*` | Bitácora opcional de entrenamiento |

Estos artefactos están excluidos de Git porque pueden contener información privada o ser regenerables.

## Desarrollo

Los atajos equivalentes están disponibles mediante Make:

```bash
make capture
make train EXTRA="--model ensemble --power-tx"
make demo SMOOTH=9
make check
```

`make check` valida formato con Black, ejecuta Ruff y corre las pruebas con pytest. La suite actual contiene **5 pruebas**.

La rama `GPU` conserva un flujo alternativo basado en una CNN y Metal Performance Shaders; puedes consultarla con `git switch GPU`.

## Privacidad

La cámara y los datos permanecen en el equipo. No subas imágenes personales, datasets, modelos ni bitácoras de entrenamiento al repositorio.
