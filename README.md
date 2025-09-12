# 🚁 Proyecto de Detección de Dron (Local en Mac)

Este proyecto implementa un flujo completo para **capturar datos de cámara** con 3 estados (hay dron / no hay dron / pausa), entrenar un modelo clásico con **scikit-learn (joblib)** y ejecutar una **demo en vivo** que muestra un **recuadro verde** sobre el dron y las **coordenadas de cámara**.

---

## ⚙️ Requisitos de instalación

### 1A. macOS (Apple Silicon)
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

### 1B. Raspberry Pi 5 (Raspberry Pi OS 64‑bit)
- Recomendado: entorno virtual estándar de Python
```bash
sudo apt update
sudo apt install -y python3-venv python3-pip v4l-utils
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip

# Dependencias (sin mediapipe)
pip install opencv-python numpy scikit-learn joblib matplotlib
```
- Habilita la cámara: `sudo raspi-config` → Interface Options → Camera → Enable
- Comprueba el dispositivo: `v4l2-ctl --list-devices` y que `/dev/video0` exista
- Si tu OpenCV de pip falla con la cámara, instala soporte del sistema: `sudo apt install -y libopencv-dev python3-opencv` y usa ese Python del sistema o un virtualenv compatible.

---

## 📂 Estructura del proyecto

```
ia_train/
│── capture_data.py   # Captura frames etiquetados (hay_drone/no_drone)
│── train_model.py    # Entrena un clasificador SVM (joblib)
│── live_demo.py      # Demo en vivo con recuadro y coordenadas
│── utils/
│   ├── frame_features.py  # Vectorización de frames (grayscale reescalado)
│   └── face_features.py   # (Legado) utilidades de landmarks
│── features.npy      # (Se genera) Datos de features
│── labels.npy        # (Se genera) Etiquetas de emociones
│── model.joblib      # (Se genera) Modelo entrenado
│── report.txt        # (Se genera) Reporte de clasificación
│── confusion_matrix.csv  # (Se genera) Matriz de confusión
│── metadata.json     # (Se genera) Metadatos de la sesión de captura
│── README.md         # Manual y documentación
```

---

## 🎥 1. Capturar tus datos (3 estados)

Ejecuta:
```bash
python capture_data.py
# Opcional: parámetros
# --device 0            # Cámara
# --backend v4l2        # En Raspberry Pi
# --width 640 --height 480  # Resolución sugerida en Pi
# --sample-ms 100       # Intervalo de muestreo (ms)
# --out-prefix sesion1  # Prefijo de archivos generados
# --labels "1=hay_drone,2=no_drone"  # Mapa de teclas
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

---

## 🧠 2. Entrenar el modelo (joblib)

Ejecuta:
```bash
python train_model.py
# Opcional: parámetros
# --features features.npy --labels labels.npy
# --model-out model.joblib --test-size 0.25 --seed 42
# --class-weight balanced|none --grid  # búsqueda pequeña de C,gamma
```

### ¿Qué hace?
- Carga los datos de `features.npy` y `labels.npy`
- Divide en entrenamiento y prueba
- Entrena un **SVM (Support Vector Machine)** con pipeline de normalización
- Muestra:
  - Matriz de confusión
  - Reporte de clasificación (precisión, recall, F1)
- `class_weight='balanced'` por defecto para manejar desbalance.
- Guarda el modelo en `model.joblib` y además:
  - `report.txt` (reporte de clasificación)
  - `confusion_matrix.csv` (matriz de confusión)

📌 Archivo generado:
- `model.joblib`

---

## 🚀 3. Demo en vivo con recuadro y coordenadas

Ejecuta:
```bash
python live_demo.py
# Opcional: parámetros
# --model model.joblib --device 0 --smooth 7
# --backend v4l2 --width 640 --height 480   # Recomendado en Raspberry Pi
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

- Agregar más emociones (ej: tristeza, miedo, asco).
- Entrenar con datasets públicos (FER2013, AffectNet).
- Usar PyTorch con **MPS (Metal Performance Shaders)** para aprovechar la GPU del M4.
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

### 🛠️ Atajos con Makefile

Si tienes `make` disponible, puedes usar los siguientes atajos:

- `make format` — Formatea con Black
- `make lint` — Lint con Ruff
- `make check` — Formato + Lint + Tests
- `make capture OUT_PREFIX=sesion1 SAMPLE_MS=80` — Captura con parámetros
- `make train EXTRA=--grid` — Entrena (ejecuta GridSearch si añades `EXTRA=--grid`)
- `make demo SMOOTH=9` — Demo con ventana de suavizado personalizada
