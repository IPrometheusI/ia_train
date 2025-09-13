# Repository Guidelines (Drone Detection)

## Project Structure & Module Organization

```
ia_train/
├─ capture_data.py   # Captura frames (webcam/video) + etiquetas (drone / no-drone / tipo)
├─ train_model.py    # Entrena SVM u otro clasificador sobre features guardadas
├─ live_demo.py      # Predicción en tiempo real: presencia/tipo de dron
├─ README.md         # Setup + uso
└─ (generados) features.npy, labels.npy, model.joblib
```
- Código fuente en la raíz como scripts Python simples.
- No versionar artefactos generados; mantenerlos locales.

## Build, Test, and Development Commands

- Entorno (Apple Silicon recomendado):
  - `conda create -n dronedet python=3.11 -y`
  - `conda activate dronedet`
  - `pip install opencv-python numpy scikit-learn matplotlib joblib`
    - Opcional: `mediapipe` o `onnxruntime` si se usan modelos/landmarks externos.

- Entorno (Raspberry Pi OS 64‑bit recomendado):
  - Paquetes del sistema: `sudo apt update && sudo apt install -y python3-venv python3-pip v4l-utils`
  - Habilitar cámara: `sudo raspi-config` → Interface Options → Camera → Enable (reiniciar)
  - Crear venv: `python3 -m venv .venv && source .venv/bin/activate && python -m pip install --upgrade pip`
  - Dependencias Python: `pip install opencv-python numpy scikit-learn matplotlib joblib`
  - Si la cámara falla con OpenCV de pip: `sudo apt install -y libopencv-dev python3-opencv` y usar ese OpenCV

- Captura de datos: `python capture_data.py` (en Raspberry Pi usar `--backend v4l2` si es necesario)
- Entrenamiento: `python train_model.py`
- Demo en vivo: `python live_demo.py` (en Raspberry Pi se recomienda `--backend v4l2 --width 640 --height 480`)

- Tooling opcional:
  - Formato/linter/tests: `python -m pip install black ruff pytest`; luego `black .`, `ruff check .` y `pytest -q`

## Coding Style & Naming Conventions

- Python, PEP 8, indentación de 4 espacios, 88 columnas (Black por defecto).
- `snake_case` para archivos/funciones, `CapWords` para clases, UPPER_CASE para constantes.
- Añadir type hints en funciones públicas y mantener módulos cortos y enfocados.
- Puntos de entrada bajo `if __name__ == "__main__":`.

## Testing Guidelines

- Framework: `pytest` (instalar con `pip install pytest`).
- Ubicación: `tests/` en la raíz; reflejar funcionalidad de scripts con tests pequeños y rápidos.
- Nombres: archivos `test_*.py`, funciones `test_*`.
- Ejecución: `pytest -q`. Cubrir carga de datos, extracción de features y E/S de modelos.

## Commit & Pull Request Guidelines

- Commits en modo imperativo y alcance conciso, p. ej., `detect: tune HOG params`.
- Agrupar cambios relacionados; evitar mezclar refactors y features en un solo commit.
- PRs deben incluir:
  - Resumen, motivación y notas de antes/después.
  - Instrucciones de reproducción (entorno, comandos) y salidas/figuras de métricas.
  - Checklist: ejecuta `black`/`ruff`, `pytest` (si hay tests) y actualiza README cuando cambia el comportamiento.

## Security & Data Notes

- El acceso a cámara/video es local; no se espera I/O de red.
- No subir datos personales ni artefactos grandes (`features.npy`, `labels.npy`, `model.joblib`). Añádelos a `.gitignore`.
- Validar entradas y manejar archivos faltantes con mensajes claros.
- Si se usan videos de terceros, respeta licencias y privacidad.
