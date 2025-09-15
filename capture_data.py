"""Captura datos desde webcam y guarda features/labels (detección de dron).

Estados:
  - 1 = hay_drone
  - 2 = no_drone
  - 0 = no está capturando datos (pausa)

Usa un descriptor simple del frame (grayscale reescalado) para extraer features.
"""

import argparse
import json
import time
from collections import Counter

import cv2
import numpy as np
from utils.frame_features import frame_to_vec


def parse_label_map(spec: str) -> dict:
    mapping = {}
    if not spec:
        return mapping
    for part in spec.split(","):
        k, v = part.split("=", 1)
        mapping[k.strip()] = v.strip()
    return mapping


def main():
    p = argparse.ArgumentParser(description="Captura de datos para dron (3 estados)")
    p.add_argument(
        "--device", type=int, default=0, help="Índice de cámara (default: 0)"
    )
    p.add_argument(
        "--sample-ms",
        type=int,
        default=100,
        help="Intervalo de muestreo en ms (default: 100)",
    )
    p.add_argument(
        "--labels",
        type=str,
        default="1=hay_drone,2=no_drone",
        help="Mapa de teclas a etiquetas, p.ej. '1=hay_drone,2=no_drone'",
    )
    p.add_argument(
        "--out-prefix",
        type=str,
        default="",
        help="Prefijo para archivos (features/labels/metadata)",
    )
    p.add_argument(
        "--feature-set",
        type=str,
        choices=["basic", "extended"],
        default="extended",
        help="Conjunto de features a usar (extended = más robusto)",
    )
    p.add_argument(
        "--save-frames",
        action="store_true",
        help="Guardar imágenes 64x64 en un dataset por etiqueta (para CNN)",
    )
    p.add_argument(
        "--dataset-dir",
        type=str,
        default="dataset",
        help="Directorio raíz para guardar imágenes si --save-frames",
    )
    args = p.parse_args()

    label_keys = parse_label_map(args.labels)
    if not label_keys:
        print("Error: mapa de etiquetas vacío.")
        return

    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir la cámara {args.device}.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    X, y = [], []
    current_label = None
    last_save = 0.0

    print(
        "Listo. Teclas -> "
        + ", ".join([f"{k}={v}" for k, v in label_keys.items()])
        + "; '0' pausa; 'q' para salir."
    )
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Advertencia: frame no válido.")
            break
        frame = cv2.flip(frame, 1)

        vec = frame_to_vec(frame, feature_set=args.feature_set)

        # overlay estado
        status = (
            current_label if current_label is not None else "no está capturando datos"
        )
        txt = f"Estado: {status}"
        cv2.putText(
            frame,
            txt,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2,
        )

        now = time.monotonic() * 1000
        if current_label is not None and (now - last_save) >= args.sample_ms:
            X.append(vec)
            y.append(current_label)
            last_save = now
            cv2.circle(frame, (20, 60), 8, (0, 255, 0), -1)
            # Guardar imagen para dataset de CNN si se indicó
            if getattr(args, "save_frames", False):
                try:
                    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    gray64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
                    import os

                    label_dir = os.path.join(args.dataset_dir, str(current_label))
                    os.makedirs(label_dir, exist_ok=True)
                    fname = f"{int(now)}_{len(X)}.png"
                    fpath_img = os.path.join(label_dir, fname)
                    cv2.imwrite(fpath_img, gray64)
                except Exception as e:
                    # No interrumpir captura por error de E/S
                    print(f"Aviso: no se pudo guardar imagen: {e}")

        cv2.imshow(
            "Captura (q para salir; 1=hay_drone, 2=no_drone, 0=pausa)", frame
        )
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        if key == ord("0"):
            current_label = None
            print("Pausa: no está capturando datos")
            continue
        try:
            kchr = chr(key)
            if kchr in label_keys:
                current_label = label_keys[kchr]
                print("Etiqueta ->", current_label)
        except Exception:
            pass

    cap.release()
    cv2.destroyAllWindows()

    if not X:
        print("No se capturaron muestras. Nada que guardar.")
        return

    X_arr = np.array(X, dtype=np.float32)
    y_arr = np.array(y, dtype=object)

    prefix = (args.out_prefix + "_") if args.out_prefix else ""
    fpath = f"{prefix}features.npy"
    lpath = f"{prefix}labels.npy"
    mpath = f"{prefix}metadata.json"

    np.save(fpath, X_arr)
    np.save(lpath, y_arr)

    counts = Counter(y_arr.tolist())
    meta = {
        "labels_map": label_keys,
        "counts": counts,
        "features_path": fpath,
        "labels_path": lpath,
        "sample_ms": args.sample_ms,
        "device": args.device,
        "feature_set": args.feature_set,
    }
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2, default=int)

    print(f"Guardado: {fpath} {X_arr.shape}, {lpath} {y_arr.shape}, metadata: {mpath}")


if __name__ == "__main__":
    main()
