SHELL := /bin/bash

PY ?= python

DEVICE ?= 0
SAMPLE_MS ?= 100
OUT_PREFIX ?=
LABELS_MAP ?= 1=neutral,2=happy,3=surprise,4=angry

FEATURES ?= features.npy
LABELS ?= labels.npy
MODEL ?= model.joblib
SMOOTH ?= 7
EXTRA ?=

.PHONY: help format lint test check capture train demo

define HELP
Available targets:
  help           Show this help.
  format         Run black over the repo.
  lint           Run ruff checks.
  test           Run pytest (if tests/ exists).
  check          Format + lint + tests.
  capture        Run capture_data.py (configurable).
  train          Train model (configurable).
  demo           Run live demo (configurable).

Variables:
  DEVICE, SAMPLE_MS, OUT_PREFIX, LABELS_MAP
  FEATURES, LABELS, MODEL, SMOOTH, EXTRA
endef
export HELP

help:
	@echo "$$HELP"

format:
	$(PY) -m black .

lint:
	ruff check .

test:
	@if [ -d tests ]; then pytest -q; else echo "No tests/ directory"; fi

check: format lint test

capture:
	$(PY) capture_data.py --device $(DEVICE) --sample-ms $(SAMPLE_MS) --out-prefix $(OUT_PREFIX) --labels "$(LABELS_MAP)" $(EXTRA)

train:
	$(PY) train_model.py --features $(FEATURES) --labels $(LABELS) --model-out $(MODEL) $(EXTRA)

demo:
	$(PY) live_demo.py --model $(MODEL) --device $(DEVICE) --smooth $(SMOOTH) $(EXTRA)

