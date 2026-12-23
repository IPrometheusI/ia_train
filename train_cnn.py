"""Entrena una CNN liviana con PyTorch usando MPS (GPU Apple) si está disponible.

Estructura esperada del dataset (ImageFolder):
dataset/
  hay_drone/
    img1.png
    ...
  no_drone/
    img2.png
    ...

Las imágenes pueden ser en escala de grises (64x64) o RGB; se convierten a 1 canal.
"""

import argparse
import json
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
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


def get_device(prefer_mps: bool = True):
    if prefer_mps and torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main():
    ap = argparse.ArgumentParser(description="Entrenamiento CNN con MPS (Apple GPU)")
    ap.add_argument("--dataset", default="dataset", help="Directorio raíz del dataset")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--val-split", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="cnn_model.pt", help="Ruta de salida del modelo")
    args = ap.parse_args()

    torch.manual_seed(args.seed)

    tfm = transforms.Compose(
        [
            transforms.Grayscale(num_output_channels=1),
            transforms.Resize((64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5], std=[0.5]),
        ]
    )
    full = datasets.ImageFolder(args.dataset, transform=tfm)
    if len(full) == 0:
        print(f"Error: dataset vacío en {args.dataset}")
        return

    # Split train/val
    n_val = int(len(full) * args.val_split)
    n_train = len(full) - n_val
    train_set, val_set = torch.utils.data.random_split(
        full, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed)
    )
    train_loader = DataLoader(
        train_set, batch_size=args.batch_size, shuffle=True, num_workers=0
    )
    val_loader = DataLoader(
        val_set, batch_size=args.batch_size, shuffle=False, num_workers=0
    )

    n_classes = len(full.classes)
    device = get_device(prefer_mps=True)
    print(f"Dispositivo: {device}")

    model = SmallCNN(n_classes).to(device)

    # Class weights to mitigate imbalance
    # NOTE: train_set.indices is a list of integer indices from the original dataset.
    # Do not attempt to unpack (i, _) here.
    y_train = [full.targets[i] for i in train_set.indices]
    counts = Counter(y_train)
    weights = torch.tensor(
        [1.0 / counts[c] for c in range(n_classes)], dtype=torch.float32, device=device
    )

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total, correct, loss_sum = 0, 0, 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * y.size(0)
            pred = logits.argmax(dim=1)
            correct += int((pred == y).sum().item())
            total += y.size(0)
        train_acc = correct / max(1, total)
        train_loss = loss_sum / max(1, total)

        # Eval
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for x, y in val_loader:
                x = x.to(device)
                logits = model(x)
                pred = logits.argmax(dim=1).cpu().numpy().tolist()
                y_pred.extend(pred)
                y_true.extend(y.numpy().tolist())
        acc = (np.array(y_true) == np.array(y_pred)).mean()
        print(
            f"Epoch {epoch:02d}  train_loss={train_loss:.4f}  "
            f"train_acc={train_acc:.3f}  val_acc={acc:.3f}"
        )
        if acc > best_acc:
            best_acc = acc
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": full.classes,
                    "input_size": (1, 64, 64),
                },
                args.out,
            )
            print(f"  ↳ Modelo guardado: {args.out}")

    # Reporte final en el split de validación
    report = classification_report(y_true, y_pred, target_names=full.classes)
    cm = confusion_matrix(y_true, y_pred)
    print("\nReporte validación:\n", report)
    print("Matriz de confusión:\n", cm)
    with open("report.txt", "w", encoding="utf-8") as fh:
        fh.write(report)
    np.savetxt("confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    with open("cnn_model_meta.json", "w", encoding="utf-8") as fh:
        json.dump(
            {"classes": full.classes, "model_path": args.out},
            fh,
            ensure_ascii=False,
            indent=2,
        )


if __name__ == "__main__":
    main()
