# 🚁 Proyecto de Detección de Dron (Local en Mac)

Este proyecto implementa un flujo completo para **capturar datos de cámara** con 3 estados (hay dron / no hay dron / pausa), entrenar un modelo clásico con **scikit-learn (joblib)** y ejecutar una **demo en vivo** que muestra un **recuadro verde** sobre el dron y las **coordenadas de cámara**.

---

## ⚙️ Requisitos de instalación

### 1. Instalar Miniforge (Python para Apple Silicon)
```bash
brew install --cask miniforge
```

### 2. Crear y activar un entorno
```bash
conda create -n expface python=3.11 -y
conda activate expface
```

⚠️ Si `conda activate` no funciona:
- Ejecuta `conda init zsh`
- Reinicia la terminal o corre `exec zsh`
- Vuelve a intentar `conda activate expface`

### 3. Instalar dependencias
```bash
pip install opencv-python mediapipe numpy scikit-learn matplotlib joblib
```

---

## 📂 Estructura del proyecto

```
ia_train/
│── capture_data.py   # Captura frames etiquetados (hay_drone/no_drone)
│── train_model.py    # Entrena un clasificador SVM (joblib)
│── live_demo.py      # Demo en vivo con recuadro y coordenadas
│── train_cnn.py      # (GPU) Entrena CNN pequeña en PyTorch (MPS si disponible)
│── live_demo_cnn.py  # (GPU) Demo en vivo con el modelo CNN
│── utils/
│   ├── frame_features.py  # Vectorización robusta (HOG + HSV + Hu + ORB + edges + LBP + Gabor)
│   └── face_features.py   # (Legado) utilidades de landmarks
│── features.npy      # (Se genera) Datos de features
│── labels.npy        # (Se genera) Etiquetas de emociones
│── model.joblib      # (Se genera) Modelo entrenado
│── report.txt        # (Se genera) Reporte de clasificación
│── confusion_matrix.csv  # (Se genera) Matriz de confusión
│── metadata.json     # (Se genera) Metadatos de la sesión de captura
│── logs/             # (Se genera) Bitácoras de entrenamiento (si --log-run)
│── dataset/          # (GPU) Dataset de imágenes por clase (si capturas con --save-frames)
│── README.md         # Manual y documentación
```

---

## 🎥 1. Capturar tus datos (3 estados)

Ejecuta:
```bash
python capture_data.py
# Opcional: parámetros
# --device 0            # Cámara
# --sample-ms 100       # Intervalo de muestreo (ms)
# --out-prefix sesion1  # Prefijo de archivos generados
# --labels "1=hay_drone,2=no_drone"  # Mapa de teclas
# --feature-set extended|basic        # Conjunto de features (extended = por defecto, más robusto)
# --save-frames                       # (GPU) Guarda imágenes 64x64 por etiqueta en --dataset-dir
# --dataset-dir dataset               # (GPU) Directorio raíz del dataset
```

### Instrucciones
- La cámara se abrirá y podrás etiquetar el estado:
  - `1`: hay_drone  
  - `2`: no_drone  
  - `0`: pausa (no está capturando datos)  
- Mientras una etiqueta está activa (1 o 2), se guardan muestras automáticamente cada `--sample-ms`.
- Presiona `q` para salir y guardar los datos.

📌 Archivos generados:
- `features.npy`/`labels.npy` (o con prefijo `sesion1_...`)
- `metadata.json`: mapa de etiquetas, conteo por clase, rutas
 - (GPU opcional) Imágenes 64x64 en `dataset/<etiqueta>/...png` si usas `--save-frames`

---

## 🧠 2. Entrenar el modelo (joblib)

Ejecuta:
```bash
python train_model.py
# Opcional: parámetros
# --features features.npy --labels labels.npy
# --model-out model.joblib --test-size 0.25 --seed 42
# --class-weight balanced|none
# --model svm|rf|ensemble            # Modelo (SVM, RandomForest o Ensemble SVM+RF)
# --grid                             # Búsqueda pequeña de hiperparámetros
# --pca 256                          # PCA para reducir dimensión
# --power-tx                         # PowerTransformer (Yeo-Johnson) para estabilizar varianzas
# --log-run                          # Guarda bitácora en ./logs/ con configuración y métricas
```

### ¿Qué hace?
- Carga los datos de `features.npy` y `labels.npy`
- Divide en entrenamiento y prueba
- Entrena un modelo seleccionable (SVM / RandomForest / Ensemble) en un pipeline con normalización, PowerTransformer opcional y PCA opcional.
- Muestra:
  - Matriz de confusión
  - Reporte de clasificación (precisión, recall, F1)
- `class_weight='balanced'` por defecto para manejar desbalance.
- Guarda el modelo en `model.joblib` y además:
  - `report.txt` (reporte de clasificación)
  - `confusion_matrix.csv` (matriz de confusión)
  - Si activas `--log-run`, también se guarda `logs/training_YYYYMMDD_HHMMSS.{md,json}` con parámetros, git commit y métricas

📌 Archivo generado:
- `model.joblib`

---

## 🚀 3. Demo en vivo con recuadro y coordenadas

Ejecuta:
```bash
python live_demo.py
# Opcional: parámetros
# --model model.joblib --device 0 --smooth 7
# --feature-set extended|basic
```

### ¿Qué hace?
- Carga el modelo entrenado (`model.joblib`)
- Usa la webcam en tiempo real
- Predice si hay dron o no en cada frame
- Muestra etiqueta y (si disponible) probabilidad top‑1
- Si detecta dron, dibuja un recuadro verde alrededor del objeto en movimiento más grande y muestra:
  - Resolución de la cámara (ancho x alto)
  - Centro del recuadro (x, y)
- Suavizado por voto mayoritario configurable con `--smooth`

📌 Salida:
- Ventana con video + texto de la emoción detectada

---

## ⚡️ CNN con MPS (GPU, PyTorch)

Para datasets más grandes o si quieres aprovechar la GPU de Apple (MPS):

1) Instala dependencias de PyTorch
```bash
pip install torch torchvision
```

2) Captura un dataset de imágenes por clase (64x64)
```bash
python capture_data.py --save-frames --dataset-dir dataset
# Usa 1/2 para etiquetar. Se guardan imágenes en dataset/<clase>/
```

3) Entrena la CNN (usa MPS automáticamente si está disponible)
```bash
python train_cnn.py --dataset dataset --epochs 10 --out cnn_model.pt
```

4) Demo en vivo con la CNN
```bash
python live_demo_cnn.py --model cnn_model.pt --meta cnn_model_meta.json
```

Notas:
- MPS en Mac: PyTorch lo usa si `torch.backends.mps.is_available()` es True.
- Si no hay MPS/GPU, se usa CPU.

---

## 📊 Flujo del proyecto

```mermaid
flowchart LR
    A[Webcam] --> B[capture_data.py]
    B --> |features.npy + labels.npy| C[train_model.py]
    C --> |model.joblib| D[live_demo.py]
    D --> |Predicción y recuadro| E[Usuario]
```

---

## 🔮 Mejoras futuras

- Agregar más clases (p. ej., tipos de dron) y negativos duros.
- Entrenar con datasets públicos o videos etiquetados propios.
- Usar PyTorch con **MPS (Metal Performance Shaders)** para aprovechar la GPU cuando el dataset sea suficientemente grande (por ahora, los descriptores clásicos son más eficientes con pocos datos).
- Crear un **GUI interactivo** para capturar y etiquetar datos.

---

## 📌 Créditos
Proyecto educativo para aprender conceptos básicos de:
- **Visión por computadora** con [MediaPipe](https://developers.google.com/mediapipe)
- **Aprendizaje automático** con [Scikit-learn](https://scikit-learn.org)
- **Procesamiento en tiempo real** con [OpenCV](https://opencv.org)

---

## 🧹 Notas de desarrollo

- Formato y lint opcional:
  - `pip install black ruff pytest`
  - `black . && ruff check .`
  - Pruebas: `pytest -q` (si se agregan tests en `tests/`)
- Evita commitear artefactos generados (`*.npy`, `*.joblib`, reportes). Ya están en `.gitignore`.

### 📦 CI/CD en GitLab (sugerido)

Puedes añadir un pipeline mínimo para lint + tests y publicar artefactos de reportes:

1) Crea un archivo `.gitlab-ci.yml` en la raíz del repo con:

```yaml
stages: [check, test]

image: python:3.11-slim

before_script:
  - pip install --no-cache-dir black ruff pytest opencv-python numpy scikit-learn joblib

check: 
  stage: check
  script:
    - black --check .
    - ruff check .

tests:
  stage: test
  script:
    - pytest -q
  artifacts:
    when: always
    paths:
      - report.txt
      - confusion_matrix.csv
      - logs/
    expire_in: 7 days
```

2) Versionado/bitácora:
- Usa `--log-run` al entrenar para generar entradas en `logs/` (se adjuntan como artifact).
- Mantén un `CHANGELOG.md` con entradas tipo `detect: mejora features (LBP+Gabor)`.

### 🛠️ Atajos con Makefile

Si tienes `make` disponible, puedes usar los siguientes atajos:

- `make format` — Formatea con Black
- `make lint` — Lint con Ruff
- `make check` — Formato + Lint + Tests
- `make capture OUT_PREFIX=sesion1 SAMPLE_MS=80` — Captura con parámetros
- `make train EXTRA=--grid` — Entrena (ejecuta GridSearch si añades `EXTRA=--grid`)
- `make demo SMOOTH=9` — Demo con ventana de suavizado personalizada
