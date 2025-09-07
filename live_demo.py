# live_demo.py
import cv2, numpy as np, joblib, collections
import mediapipe as mp

mp_face = mp.solutions.face_mesh

def landmarks_to_vec(landmarks):
    pts = np.array([(lm.x, lm.y) for lm in landmarks.landmark], dtype=np.float32)
    mean = pts.mean(axis=0); std = pts.std(axis=0) + 1e-6
    return ((pts - mean) / std).flatten()

def main():
    clf = joblib.load("model.joblib")
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    history = collections.deque(maxlen=7)  # suavizado

    with mp_face.FaceMesh(static_image_mode=False, max_num_faces=1) as mesh:
        while True:
            ok, frame = cap.read()
            if not ok: break
            frame = cv2.flip(frame, 1)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = mesh.process(rgb)

            label = "-"
            if res.multi_face_landmarks:
                vec = landmarks_to_vec(res.multi_face_landmarks[0])
                pred = clf.predict(vec[None, :])[0]
                history.append(pred)
                # voto mayoritario
                label = max(set(history), key=history.count)

            cv2.putText(frame, f"Expresion: {label}", (10,40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0,255,0), 2)
            cv2.imshow("Demo (q para salir)", frame)
            if (cv2.waitKey(1) & 0xFF) == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
