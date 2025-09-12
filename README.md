# 🚁 Proyecto de Detección de Dron (Raspberry Pi)

Este proyecto corre localmente en Raspberry Pi (probado en Pi 5 con Raspberry Pi OS 64‑bit). Permite **capturar datos de cámara** con 3 estados (hay dron / no hay dron / pausa), **entrenar** un modelo clásico con **scikit‑learn** y ejecutar una **demo en vivo** que muestra un **recuadro verde** sobre movimiento y **coordenadas** útiles para control.

---

## ⚙️ Requisitos e instalación (Raspberry Pi)

Recomendado: Raspberry Pi OS 64‑bit (Bookworm), cámara habilitada y Python 3.11.

### 1. Paquetes del sistema
```bash
sudo apt update
sudo apt install -y python3-venv python3-pip v4l-utils
```

Habilita la cámara: `sudo raspi-config` → Interface Options → Camera → Enable. Reinicia. Verifica con `v4l2-ctl --list-devices` que exista `/dev/video0`.

### 2. Crear y activar entorno
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Instalar dependencias de Python
```bash
pip install opencv-python numpy scikit-learn matplotlib joblib
```

Notas:
- Si la rueda de `opencv-python` no accede a la cámara, instala el OpenCV del sistema: `sudo apt install -y libopencv-dev python3-opencv` y usa ese intérprete o un venv compatible.
- No se requiere MediaPipe para el flujo actual.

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
│── README.md         # Manual y documentación (enfoque Raspberry Pi)
```

---

## 🎥 1. Capturar tus datos (3 estados)

Ejecuta:
```bash
python capture_data.py
# Opcional: parámetros
# --device 0                 # Cámara (normalmente /dev/video0)
# --backend v4l2             # En Raspberry Pi (recomendado)
# --width 640 --height 480   # Resolución sugerida en Pi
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

## 🔮 Consejos y mejoras en Raspberry Pi

- Rendimiento: usa 640×480 o menor y `--smooth 7–11` para estabilidad.
- Si hay tearing o latencia en X11, prueba `sudo raspi-config` → Advanced → Compositor.
- Podrías migrar a aceleración con NPU (si disponible) o a modelos ligeros (e.g., TensorFlow Lite) si pasas a deep learning.

---

## 🧩 Solución de problemas (Raspberry Pi)

- La cámara no abre (`/dev/video0` no existe o `cap.isOpened()==False`):
  - Habilita cámara en `raspi-config` y reinicia.
  - Verifica el dispositivo: `v4l2-ctl --list-devices` y `ls -l /dev/video*`.
  - Permisos: agrega tu usuario al grupo `video` y cierra sesión/inicia de nuevo:
    - `sudo usermod -aG video $USER`
  - Para cámaras CSI, valida con `libcamera-hello` (instala `sudo apt install -y libcamera-apps`). Para uso directo con OpenCV, una webcam USB suele ser más simple.
- Ventanas de OpenCV fallan (errores de Qt/GLX/xcb o no aparece la ventana):
  - Asegúrate de tener `opencv-python` (no la variante headless):
    - `pip uninstall -y opencv-python-headless && pip install opencv-python`
  - Ejecuta desde una sesión gráfica local. Por SSH, usa `ssh -X` y verifica `echo $DISPLAY` o exporta `DISPLAY=:0` si está en el escritorio.
  - Instala librerías de GUI si faltan: `sudo apt install -y libgtk-3-0`.
  - Si usas Wayland y hay problemas, inicia sesión en X11 clásico desde el login o desactiva el compositor en `raspi-config`.
- OpenCV de pip no accede a cámara:
  - Usa el OpenCV del sistema: `sudo apt install -y libopencv-dev python3-opencv` y ejecuta con el Python del sistema o crea el venv con `--system-site-packages`.
  - Desinstala la rueda de pip si interfiere: `pip uninstall -y opencv-python opencv-contrib-python`.
- FPS bajos o latencia alta:
  - Usa `--backend v4l2` y fija resolución a `--width 640 --height 480`.
  - Evita múltiple software scaling; fija la resolución antes de leer frames.
  - Cierra otras apps que usen la cámara.

---

## 📌 Créditos
Proyecto educativo para aprender conceptos básicos de:
- **Aprendizaje automático** con [Scikit-learn](https://scikit-learn.org)
- **Procesamiento en tiempo real** con [OpenCV](https://opencv.org)

---

## 🧹 Notas de desarrollo

- Formato y lint opcional (en el venv):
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
