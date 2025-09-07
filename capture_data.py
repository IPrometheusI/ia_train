# capture_data.py
import cv2, numpy as np, time
import mediapipe as mp

mp_face = mp.solutions.face_mesh
draw = mp.solutions.drawing_utils

LABEL_KEYS = {'1':'neutral', '2':'happy', '3':'surprise', '4':'angry'}

def landmarks_to_vec(landmarks, w, h):
    # vectoriza (x,y) normalizados y centra/escala para robustez
    pts = np.array([(lm.x, lm.y) for lm in landmarks.landmark], dtype=np.float32)
    # centrado respecto al promedio, escala por desviación
    mean = pts.mean(axis=0)
    std = pts.std(axis=0) + 1e-6
    norm = (pts - mean) / std
    return norm.flatten()

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    X, y = [], []
    current_label = None

    with mp_face.FaceMesh(static_image_mode=False, max_num_faces=1, refine_landmarks=False) as mesh:
        print("Listo. Presioná 1=neutral, 2=happy, 3=surprise, 4=angry. 'q' para salir.")
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = mesh.process(rgb)

            h, w = frame.shape[:2]
            if res.multi_face_landmarks:
                lms = res.multi_face_landmarks[0]
                vec = landmarks_to_vec(lms, w, h)

                # overlay
                txt = f"Label actual: {current_label if current_label else '-'}"
                cv2.putText(frame, txt, (10,30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2)

                if current_label is not None:
                    X.append(vec)
                    y.append(current_label)
                    cv2.circle(frame, (20,60), 8, (0,255,0), -1)

            cv2.imshow("Captura (q para salir; 1-4 cambian etiqueta)", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord('q'):
                break
            elif chr(key) in LABEL_KEYS:
                current_label = LABEL_KEYS[chr(key)]
                print("Etiqueta ->", current_label)

    cap.release()
    cv2.destroyAllWindows()
    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=object)
    np.save("features.npy", X)
    np.save("labels.npy", y)
    print("Guardado: features.npy", X.shape, "labels.npy", y.shape)

if __name__ == "__main__":
    main()
