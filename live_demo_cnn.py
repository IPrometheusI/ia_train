"""Demo en vivo con CNN (PyTorch) usando MPS si está disponible.

Requiere un modelo entrenado con `train_cnn.py` (archivo .pt y clases).
"""

import argparse
import json

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as T


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(128, n_classes),
        )

    def forward(self, x):
        x = self.net(x)
        return self.head(x)


def get_device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser(description="Demo CNN en vivo")
    ap.add_argument("--model", default="cnn_model.pt")
    ap.add_argument("--meta", default="cnn_model_meta.json")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--smooth", type=int, default=7)
    args = ap.parse_args()

    try:
        meta = json.load(open(args.meta, "r", encoding="utf-8"))
        classes = meta.get("classes")
    except Exception as e:
        print(f"Error al leer meta {args.meta}: {e}")
        return

    device = get_device()
    model = SmallCNN(n_classes=len(classes))
    ckpt = torch.load(args.model, map_location="cpu")
    (
        model.load_state_dict(ckpt["state_dict"])
        if isinstance(ckpt, dict) and "state_dict" in ckpt
        else model.load_state_dict(ckpt)
    )
    model.eval().to(device)

    tfm = T.Compose(
        [
            T.ToTensor(),
            T.Normalize(mean=[0.5], std=[0.5]),
        ]
    )

    cap = cv2.VideoCapture(args.device)
    if not cap.isOpened():
        print(f"Error: no se pudo abrir la cámara {args.device}")
        return

    import collections

    history = collections.deque(maxlen=max(1, args.smooth))

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        inp = tfm(gray64).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = model(inp)
            prob = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        idx = int(np.argmax(prob))
        pred = classes[idx]
        conf = float(prob[idx])
        history.append(pred)
        label = max(set(history), key=history.count)

        text = f"CNN: {label} ({conf*100:.0f}%)"
        cv2.putText(
            frame, text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 200, 255), 2
        )

        cv2.imshow("Demo CNN (q para salir)", frame)
        if (cv2.waitKey(1) & 0xFF) == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
