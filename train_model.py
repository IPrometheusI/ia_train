"""Entrena un clasificador SVM sobre features/labels guardados."""

import argparse
import os
from collections import Counter

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def main():
    p = argparse.ArgumentParser(description="Entrenamiento SVM para expresiones")
    p.add_argument("--features", default="features.npy", help="Ruta a features.npy")
    p.add_argument("--labels", default="labels.npy", help="Ruta a labels.npy")
    p.add_argument(
        "--model-out", default="model.joblib", help="Ruta de salida del modelo"
    )
    p.add_argument("--test-size", type=float, default=0.25, help="Proporción de test")
    p.add_argument("--seed", type=int, default=42, help="Semilla aleatoria")
    p.add_argument(
        "--class-weight",
        choices=["none", "balanced"],
        default="balanced",
        help="Ponderación de clases",
    )
    p.add_argument(
        "--grid",
        action="store_true",
        help="Realizar GridSearchCV pequeño para C y gamma",
    )
    args = p.parse_args()

    if not os.path.exists(args.features) or not os.path.exists(args.labels):
        print(f"Error: no se encuentran archivos: {args.features} / {args.labels}")
        return

    X = np.load(args.features)
    y = np.load(args.labels, allow_pickle=True)

    if X.ndim != 2:
        print(
            f"Error: features debe ser 2D (n_samples, n_features). Obtenido: {X.shape}"
        )
        return
    if len(y.shape) != 1 or X.shape[0] != y.shape[0]:
        print("Error: tamaño de labels no coincide con features.")
        return

    print("Clases y recuentos:", Counter(y.tolist()))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, stratify=y, random_state=args.seed
    )

    class_weight = None if args.class_weight == "none" else "balanced"
    base_svc = SVC(
        kernel="rbf", C=10, gamma="scale", probability=True, class_weight=class_weight
    )

    pipe = Pipeline(
        [
            ("scaler", StandardScaler(with_mean=False)),
            ("clf", base_svc),
        ]
    )

    if args.grid:
        param_grid = {
            "clf__C": [1, 10, 30],
            "clf__gamma": ["scale", 0.01, 0.001],
        }
        search = GridSearchCV(pipe, param_grid=param_grid, n_jobs=-1, cv=3, verbose=1)
        search.fit(X_train, y_train)
        model = search.best_estimator_
        print("Mejores parámetros:", search.best_params_)
    else:
        model = pipe.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print("Matriz de confusión:\n", cm)
    print("\nReporte:\n", report)

    # Guardados
    joblib.dump(model, args.model_out)
    with open("report.txt", "w", encoding="utf-8") as fh:
        fh.write(report)
    np.savetxt("confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    print(
        f"Modelo guardado en {args.model_out}; reporte en report.txt; CM en confusion_matrix.csv"
    )


if __name__ == "__main__":
    main()
