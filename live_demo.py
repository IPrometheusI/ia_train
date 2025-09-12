"""Demo en vivo de detección de dron.

Predice dos estados con el modelo entrenado: 'hay_drone' o 'no_drone'.
Además, intenta localizar el objeto en movimiento más grande (como proxy del dron)
para dibujar un recuadro verde y mostrar coordenadas.
"""

import argparse
import collections

import cv2
import joblib
import numpy as np
from utils.frame_features import frame_to_vec


def main():
    p = argparse.ArgumentParser(description="Demo en vivo usando modelo entrenado")
    p.add_argument("--model", default="model.joblib", help="Ruta al modelo .joblib")
    p.add_argument(
        "--device", type=int, default=0, help="Índice de cámara (default: 0)"
    )
    p.add_argument(
        "--backend",
        choices=["any", "v4l2"],
        default="any",
        help="Backend de captura (en Raspberry Pi usar 'v4l2')",
    )
    p.add_argument("--width", type=int, default=0, help="Ancho de captura (0=auto)")
    p.add_argument("--height", type=int, default=0, help="Alto de captura (0=auto)")
    p.add_argument(
        "--smooth", type=int, default=7, help="Tamaño de suavizado por voto mayoritario"
    )
    args = p.parse_args()

    try:
        clf = joblib.load(args.model)
    except Exception as e:
        print(f"Error al cargar el modelo {args.model}: {e}")
        return

    # Selección de backend (útil en Raspberry Pi con V4L2)
    if args.backend == "v4l2":
        cap = cv2.VideoCapture(args.device, cv2.CAP_V4L2)
    else:
        cap = cv2.VideoCapture(args.device, cv2.CAP_ANY)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir la cámara {args.device}.")
        return
    if args.width > 0 and args.height > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    history = collections.deque(maxlen=max(1, args.smooth))  # suavizado

    # Sustractor de fondo para localizar objetos en movimiento (aprox dron)
    bg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=True)

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Advertencia: frame no válido.")
            break
        frame = cv2.flip(frame, 1)

        # Predicción de estado usando features del frame completo
        vec = frame_to_vec(frame)[None, :]
        label = "-"
        conf = None
        try:
            proba = clf.predict_proba(vec)[0]
            idx = int(np.argmax(proba))
            pred = clf.classes_[idx]
            conf = float(proba[idx])
        except Exception:
            pred = clf.predict(vec)[0]
        history.append(pred)
        # voto mayoritario
        label = max(set(history), key=history.count)

        # Localización aproximada del dron vía movimiento
        mask = bg.apply(frame)
        mask = cv2.threshold(mask, 200, 255, cv2.THRESH_BINARY)[1]
        mask = cv2.medianBlur(mask, 5)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bbox = None
        if contours:
            # filtrar pequeñas áreas
            contours = [c for c in contours if cv2.contourArea(c) > 800]
            if contours:
                c = max(contours, key=cv2.contourArea)
                x, y, w, h = cv2.boundingRect(c)
                bbox = (x, y, w, h)

        # Dibujar overlay
        text = f"Detección: {label}"
        if conf is not None:
            text += f" ({conf*100:.0f}%)"
        cv2.putText(
            frame,
            text,
            (10, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.1,
            (0, 255, 0),
            2,
        )

        # Si hay dron y bbox estimado, dibujar recuadro verde
        if label == "hay_drone" and bbox is not None:
            x, y, w, h = bbox
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cx, cy = x + w // 2, y + h // 2
            cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)
            # Coordenadas de la cámara (resolución) y centro de bbox
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            coord_text = f"Cam: {W}x{H}  Centro: ({cx}, {cy})"
            cv2.putText(
                frame,
                coord_text,
                (10, 75),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (0, 255, 0),
                2,
            )

        cv2.imshow("Demo dron (q para salir)", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
