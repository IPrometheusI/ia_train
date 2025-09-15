"""Entrena un clasificador SVM sobre features/labels guardados.

Incluye normalización, opción de PCA y GridSearch pequeño.
"""

import argparse
import os
from collections import Counter
import json
import datetime
import subprocess

import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PowerTransformer
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, VotingClassifier


def main():
    p = argparse.ArgumentParser(description="Entrenamiento de clasificador para dron")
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
    p.add_argument(
        "--pca",
        type=int,
        default=0,
        help="Si >0, aplica PCA a ese número de componentes",
    )
    p.add_argument(
        "--power-tx",
        action="store_true",
        help="Aplicar PowerTransformer (Yeo-Johnson) para estabilizar varianzas",
    )
    p.add_argument(
        "--model",
        choices=["svm", "rf", "ensemble"],
        default="svm",
        help="Tipo de modelo: svm, random forest o ensemble",
    )
    p.add_argument(
        "--log-run",
        action="store_true",
        help="Guardar bitácora de entrenamiento en ./logs/",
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

    steps = [("scaler", StandardScaler(with_mean=True))]
    if args.power_tx:
        steps.append(
            ("power", PowerTransformer(method="yeo-johnson", standardize=True))
        )
    if args.pca and args.pca > 0:
        steps.append(
            ("pca", PCA(n_components=args.pca, whiten=True, random_state=args.seed))
        )
    # Clasificador
    if args.model == "svm":
        clf = SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            class_weight=class_weight,
            random_state=args.seed,
        )
        steps.append(("clf", clf))
        pipe = Pipeline(steps)
        if args.grid:
            param_grid = {
                "clf__C": [1, 10, 30, 100],
                "clf__gamma": ["scale", 0.1, 0.01, 0.001],
            }
            search = GridSearchCV(
                pipe, param_grid=param_grid, n_jobs=-1, cv=3, verbose=1
            )
            search.fit(X_train, y_train)
            model = search.best_estimator_
            print("Mejores parámetros:", search.best_params_)
        else:
            model = pipe.fit(X_train, y_train)
    elif args.model == "rf":
        clf = RandomForestClassifier(
            n_estimators=200,
            max_depth=None,
            class_weight=class_weight,
            random_state=args.seed,
            n_jobs=-1,
        )
        steps.append(("clf", clf))
        pipe = Pipeline(steps)
        if args.grid:
            param_grid = {
                "clf__n_estimators": [200, 400],
                "clf__max_depth": [None, 10, 20],
                "clf__max_features": ["sqrt", 0.5, 1.0],
            }
            search = GridSearchCV(
                pipe, param_grid=param_grid, n_jobs=-1, cv=3, verbose=1
            )
            search.fit(X_train, y_train)
            model = search.best_estimator_
            print("Mejores parámetros:", search.best_params_)
        else:
            model = pipe.fit(X_train, y_train)
    else:  # ensemble
        svm = SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            class_weight=class_weight,
            random_state=args.seed,
        )
        rf = RandomForestClassifier(
            n_estimators=300,
            class_weight=class_weight,
            random_state=args.seed,
            n_jobs=-1,
        )
        ens = VotingClassifier(
            estimators=[("svm", svm), ("rf", rf)], voting="soft", weights=[2, 1]
        )
        steps.append(("clf", ens))
        pipe = Pipeline(steps)
        if args.grid:
            param_grid = {
                "clf__svm__C": [1, 10, 30],
                "clf__svm__gamma": ["scale", 0.01],
                "clf__rf__n_estimators": [200, 400],
            }
            search = GridSearchCV(
                pipe, param_grid=param_grid, n_jobs=-1, cv=3, verbose=1
            )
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
        "Modelo guardado en {p}; reporte en report.txt; "
        "CM en confusion_matrix.csv".format(p=args.model_out)
    )

    if args.log_run:
        os.makedirs("logs", exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        # Try to infer feature_set from metadata.json if present
        meta_feature_set = None
        meta_sidecar = "metadata.json"
        try:
            if os.path.exists(meta_sidecar):
                with open(meta_sidecar, "r", encoding="utf-8") as mfh:
                    m = json.load(mfh)
                    meta_feature_set = m.get("feature_set")
        except Exception:
            pass
        # Git info
        try:
            rev = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True
            ).stdout.strip()
        except Exception:
            rev = "unknown"
        summary = {
            "timestamp": ts,
            "git_rev": rev,
            "features_path": args.features,
            "labels_path": args.labels,
            "n_samples": int(X.shape[0]),
            "n_features": int(X.shape[1]),
            "feature_set": meta_feature_set or "unknown",
            "model_type": args.model,
            "class_weight": args.class_weight,
            "pca": int(args.pca),
            "power_tx": bool(args.power_tx),
            "grid": bool(args.grid),
            "test_size": float(args.test_size),
            "classes": [str(c) for c in np.unique(y)],
            "confusion_matrix": cm.tolist(),
            "report": report,
            "model_out": args.model_out,
        }
        jpath = os.path.join("logs", f"training_{ts}.json")
        mpath = os.path.join("logs", f"training_{ts}.md")
        with open(jpath, "w", encoding="utf-8") as jfh:
            json.dump(summary, jfh, ensure_ascii=False, indent=2)
        with open(mpath, "w", encoding="utf-8") as mfh:
            mfh.write(f"# Entrenamiento {ts}\n\n")
            mfh.write(f"- Git: `{rev}`\n")
            mfh.write(
                f"- Modelo: `{args.model}`  PCA: `{args.pca}`  "
                f"PowerTX: `{args.power_tx}`  Grid: `{args.grid}`\n"
            )
            mfh.write(
                f"- Samples: {X.shape[0]}  Features: {X.shape[1]}  "
                f"Feature set: `{summary['feature_set']}`\n"
            )
            mfh.write(f"- Clases: {', '.join(summary['classes'])}\n\n")
            mfh.write("## Matriz de confusión\n\n")
            for row in cm:
                mfh.write("" + ", ".join(str(int(x)) for x in row) + "\n")
            mfh.write("\n## Reporte\n\n")
            mfh.write("```\n" + report + "\n`````\n")
        print(f"Bitácora guardada en {mpath} y {jpath}")


if __name__ == "__main__":
    main()
