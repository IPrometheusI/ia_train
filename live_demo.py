"""Demo en vivo de predicción de expresión facial."""

import argparse
import collections

import cv2
import joblib
import mediapipe as mp
import numpy as np

from utils.face_features import landmarks_to_vec


mp_face = mp.solutions.face_mesh


def main():
    p = argparse.ArgumentParser(description="Demo en vivo usando modelo entrenado")
    p.add_argument("--model", default="model.joblib", help="Ruta al modelo .joblib")
    p.add_argument(
        "--device", type=int, default=0, help="Índice de cámara (default: 0)"
    )
    p.add_argument(
        "--smooth", type=int, default=7, help="Tamaño de suavizado por voto mayoritario"
    )
    args = p.parse_args()

    try:
        clf = joblib.load(args.model)
    except Exception as e:
        print(f"Error al cargar el modelo {args.model}: {e}")
        return

    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir la cámara {args.device}.")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    history = collections.deque(maxlen=max(1, args.smooth))  # suavizado

    with mp_face.FaceMesh(static_image_mode=False, max_num_faces=1) as mesh:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Advertencia: frame no válido.")
                break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = mesh.process(rgb)

            label = "-"
            conf = None
            if res.multi_face_landmarks:
                vec = landmarks_to_vec(res.multi_face_landmarks[0])
                x = vec[None, :]
                try:
                    proba = clf.predict_proba(x)[0]
                    idx = int(np.argmax(proba))
                    pred = clf.classes_[idx]
                    conf = float(proba[idx])
                except Exception:
                    pred = clf.predict(x)[0]
                history.append(pred)
                # voto mayoritario
                label = max(set(history), key=history.count)

            text = f"Expresión: {label}"
            if conf is not None:
                text += f" ({conf*100:.0f}%)"
            cv2.putText(
                frame,
                text,
                (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.2,
                (0, 255, 0),
                2,
            )
            cv2.imshow("Demo (q para salir)", frame)
            if (cv2.waitKey(1) & 0xFF) == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
