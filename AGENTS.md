# Repository Guidelines (Drone Detection)

## Project Structure

```text
src/ia_train/             # Paquete Python y puntos de entrada
├── capture_data.py       # Captura y etiquetado desde cámara
├── train_model.py        # Entrenamiento y evaluación
├── live_demo.py          # Inferencia en tiempo real
└── features/             # Descriptores visuales y utilidades legadas
tests/                    # Pruebas rápidas con pytest
docs/                     # Teoría e imágenes de documentación
```

Los datasets, modelos, reportes y bitácoras se generan localmente y no deben
versionarse.

## Development Commands

- Instalar: `python -m pip install -e ".[dev]"`
- Pruebas: `make test`
- Lint: `make lint`
- Validación completa: `make check`
- Captura: `make capture`
- Entrenamiento: `make train`
- Demo: `make demo`

## Style and Testing

- Python 3.10+, PEP 8, Black a 88 columnas y Ruff para reglas `E`/`F`.
- Usar `snake_case`, type hints en funciones públicas y puntos de entrada bajo
  `if __name__ == "__main__":`.
- Las pruebas viven en `tests/` y deben ser pequeñas, deterministas y no requerir
  cámara, red ni archivos personales.

## Security and Data

- El procesamiento de cámara es local; el proyecto no necesita I/O de red.
- No subir imágenes personales, datasets, `*.npy`, `*.joblib`, `*.pt`, reportes
  ni bitácoras de entrenamiento.
- Respetar privacidad y licencias al usar videos o datasets de terceros.
