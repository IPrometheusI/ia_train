"""Captura datos desde webcam y guarda features/labels.

Atajos: 1=neutral, 2=happy, 3=surprise, 4=angry, q=salir.
"""

import argparse
import json
import time
from collections import Counter

import cv2
import numpy as np
import mediapipe as mp

from utils.face_features import landmarks_to_vec


mp_face = mp.solutions.face_mesh


def parse_label_map(spec: str) -> dict:
    mapping = {}
    if not spec:
        return mapping
    for part in spec.split(","):
        k, v = part.split("=", 1)
        mapping[k.strip()] = v.strip()
    return mapping


def main():
    p = argparse.ArgumentParser(description="Captura landmarks faciales etiquetados")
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
        default="1=neutral,2=happy,3=surprise,4=angry",
        help="Mapa de teclas a etiquetas, p.ej. '1=neutral,2=happy'",
    )
    p.add_argument(
        "--out-prefix",
        type=str,
        default="",
        help="Prefijo para archivos (features/labels/metadata)",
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

    with mp_face.FaceMesh(
        static_image_mode=False, max_num_faces=1, refine_landmarks=False
    ) as mesh:
        print(
            "Listo. Teclas -> "
            + ", ".join([f"{k}={v}" for k, v in label_keys.items()])
            + "; 'q' para salir."
        )
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Advertencia: frame no válido.")
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = mesh.process(rgb)

            if res.multi_face_landmarks:
                lms = res.multi_face_landmarks[0]
                vec = landmarks_to_vec(lms)

                # overlay
                txt = f"Etiqueta actual: {current_label if current_label else '-'}"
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

            cv2.imshow("Captura (q para salir; teclas cambian etiqueta)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break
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
    }
    with open(mpath, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2, default=int)

    print(f"Guardado: {fpath} {X_arr.shape}, {lpath} {y_arr.shape}, metadata: {mpath}")


if __name__ == "__main__":
    main()
