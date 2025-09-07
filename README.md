# 🤖 Proyecto de Reconocimiento de Expresiones Faciales (Local en Mac)

Este proyecto implementa un flujo completo para **capturar datos faciales con la cámara**, entrenar un modelo de **clasificación de emociones** y ejecutar una **demo en vivo** en tu MacBook Air M4, todo de forma **local y gratuita**.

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
│── capture_data.py   # Captura imágenes y landmarks etiquetados desde la cámara
│── train_model.py    # Entrena un clasificador de expresiones
│── live_demo.py      # Ejecuta la demo en vivo
│── features.npy      # (Se genera) Datos de landmarks faciales
│── labels.npy        # (Se genera) Etiquetas de emociones
│── model.joblib      # (Se genera) Modelo entrenado
│── README.md         # Manual y documentación
```

---

## 🎥 1. Capturar tus datos

Ejecuta:
```bash
python capture_data.py
```

### Instrucciones
- La cámara se abrirá y podrás etiquetar tus expresiones.
- Usa las teclas para seleccionar la emoción actual:
  - `1`: Neutral  
  - `2`: Feliz  
  - `3`: Sorpresa  
  - `4`: Enojado  
- Mientras una etiqueta está activa, cada frame se guarda.
- Presiona `q` para salir y guardar los datos.

📌 Archivos generados:
- `features.npy`: landmarks de rostros
- `labels.npy`: etiquetas asociadas

---

## 🧠 2. Entrenar el modelo

Ejecuta:
```bash
python train_model.py
```

### ¿Qué hace?
- Carga los datos de `features.npy` y `labels.npy`
- Divide en entrenamiento y prueba
- Entrena un **SVM (Support Vector Machine)** con pipeline de normalización
- Muestra:
  - Matriz de confusión
  - Reporte de clasificación (precisión, recall, F1)
- Guarda el modelo en `model.joblib`

📌 Archivo generado:
- `model.joblib`

---

## 🚀 3. Demo en vivo

Ejecuta:
```bash
python live_demo.py
```

### ¿Qué hace?
- Carga el modelo entrenado (`model.joblib`)
- Usa la webcam en tiempo real
- Predice la expresión facial en cada frame
- Muestra la etiqueta en pantalla con suavizado temporal para evitar saltos

📌 Salida:
- Ventana con video + texto de la emoción detectada

---

## 📊 Flujo del proyecto

```mermaid
flowchart LR
    A[Webcam] --> B[capture_data.py]
    B --> |features.npy + labels.npy| C[train_model.py]
    C --> |model.joblib| D[live_demo.py]
    D --> |Predicción en tiempo real| E[Usuario]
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
