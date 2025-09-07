# Repository Guidelines

## Project Structure & Module Organization

```
ia_train/
├─ capture_data.py   # Captures webcam frames + labels
├─ train_model.py    # Trains SVM on saved features
├─ live_demo.py      # Runs real‑time prediction
├─ README.md         # Setup + usage
└─ (generated) features.npy, labels.npy, model.joblib
```
- Source lives at repo root in simple Python scripts.
- Generated artifacts should not be committed; keep them local.

## Build, Test, and Development Commands

- Environment (Apple Silicon recommended):
  - `conda create -n expface python=3.11 -y`
  - `conda activate expface`
  - `pip install opencv-python mediapipe numpy scikit-learn matplotlib joblib`
- Run data capture: `python capture_data.py`
- Train model: `python train_model.py`
- Live demo: `python live_demo.py`
- Optional tooling:
  - Format: `python -m pip install black ruff` then `black .` and `ruff check .`

## Coding Style & Naming Conventions

- Python, PEP 8, 4‑space indentation, 88‑char lines (Black default).
- Use `snake_case` for files/functions, `CapWords` for classes, UPPER_CASE for constants.
- Prefer type hints on public functions and short, focused modules.
- Keep script entry points under `if __name__ == "__main__":`.

## Testing Guidelines

- Framework: `pytest` (add `pip install pytest`).
- Location: `tests/` at repo root; mirror script functionality with small, fast tests.
- Naming: files `test_*.py`, tests `test_*` functions.
- Run: `pytest -q`. Aim for covering data loading, preprocessing, and model I/O.

## Commit & Pull Request Guidelines

- Commits: imperative mood, concise scope, e.g., `train: add class weighting`.
- Group related changes; avoid mixing refactors and features in one commit.
- PRs must include:
  - Summary, motivation, and before/after notes.
  - Repro instructions (env, commands) and sample outputs/screenshots of metrics.
  - Checklist: runs `black`/`ruff`, `pytest` (if tests present), and updates README when behavior changes.

## Security & Data Notes

- Webcam access is local; no network I/O expected.
- Do not commit personal data or large artifacts (`features.npy`, `labels.npy`, `model.joblib`). Add them to `.gitignore` if needed.
- Validate inputs and handle missing files gracefully in scripts.

