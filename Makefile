SHELL := /bin/bash

PY ?= python
MODULE := PYTHONPATH=src $(PY) -m

DEVICE ?= 0
SAMPLE_MS ?= 100
OUT_PREFIX ?=
LABELS_MAP ?= 1=hay_drone,2=no_drone
OUT_PREFIX_ARG = $(if $(strip $(OUT_PREFIX)),--out-prefix $(OUT_PREFIX),)

FEATURES ?= features.npy
LABELS ?= labels.npy
MODEL ?= model.joblib
SMOOTH ?= 7
EXTRA ?=

.PHONY: help format lint test check capture train demo

define HELP
Comandos disponibles:
  help       Muestra esta ayuda.
  format     Formatea el código con Black.
  lint       Ejecuta Ruff.
  test       Ejecuta pytest.
  check      Valida formato, lint y pruebas sin modificar archivos.
  capture    Captura y etiqueta muestras desde la cámara.
  train      Entrena y evalúa el modelo.
  demo       Ejecuta la detección en tiempo real.

Variables:
  DEVICE, SAMPLE_MS, OUT_PREFIX, LABELS_MAP
  FEATURES, LABELS, MODEL, SMOOTH, EXTRA
endef
export HELP

help:
	@echo "$$HELP"

format:
	$(PY) -m black src tests

lint:
	$(PY) -m ruff check .

test:
	$(PY) -m pytest -q

check:
	$(PY) -m black --check src tests
	$(PY) -m ruff check .
	$(PY) -m pytest -q

capture:
	$(MODULE) ia_train.capture_data --device $(DEVICE) --sample-ms $(SAMPLE_MS) $(OUT_PREFIX_ARG) --labels "$(LABELS_MAP)" $(EXTRA)

train:
	$(MODULE) ia_train.train_model --features $(FEATURES) --labels $(LABELS) --model-out $(MODEL) $(EXTRA)

demo:
	$(MODULE) ia_train.live_demo --model $(MODEL) --device $(DEVICE) --smooth $(SMOOTH) $(EXTRA)
