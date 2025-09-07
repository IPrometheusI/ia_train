# train_model.py
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import joblib

X = np.load("features.npy")
y = np.load("labels.npy", allow_pickle=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, stratify=y, random_state=42
)

pipe = Pipeline([
    ("scaler", StandardScaler(with_mean=False)),  # datos ya están centrados por landmark, pero ayuda
    ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=True))
])

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

print("Matriz de confusión:\n", confusion_matrix(y_test, y_pred))
print("\nReporte:\n", classification_report(y_test, y_pred))

joblib.dump(pipe, "model.joblib")
print("Modelo guardado en model.joblib")
