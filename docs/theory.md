# Teoría del Proyecto: Captura, Entrenamiento y Demo en Tiempo Real

> [!NOTE]
> Este documento corresponde a la etapa histórica de clasificación facial y se
> conserva como referencia conceptual. El flujo activo detecta drones mediante
> descriptores del frame completo; consulta el [README](../README.md) para el uso
> actual.

> Guía conceptual y matemática (sin asumir conocimientos previos) sobre cómo
> este proyecto captura datos del rostro, entrena un clasificador SVM y hace
> predicciones en vivo.

## Visión general (de 0 a resultado)

El proyecto sigue una cadena simple:

1) `capture_data.py`: recoge datos de tu webcam y te pide etiquetas
   (por ejemplo, "feliz", "neutral", "triste"). Convierte cada rostro en un
   vector numérico de características y guarda dos archivos: `features.npy`
   (X) y `labels.npy` (y).
2) `train_model.py`: carga esos datos, entrena una máquina de vectores de
   soporte (SVM), evalúa su desempeño y guarda el modelo entrenado en
   `model.joblib`.
3) `live_demo.py`: vuelve a abrir la webcam, extrae las mismas características
   y usa el modelo para predecir tu expresión en tiempo real.

Diagrama mental (simplificado):

Webcam -> (Detección rostro + puntos) -> Vector de características ->
            |                                                    |
         Captura (X, y)                                   Modelo SVM
            |                                                    |
           Archivos .npy                           Predicción en tiempo real

---

## Conceptos básicos (antes de entrar a cada script)

- Dato / muestra: un ejemplo individual. Aquí, una foto (frame) de tu rostro.
- Etiqueta: el "nombre" de la clase de una muestra (p. ej., feliz).
- Característica (feature): un número que describe algo del rostro (una
  distancia entre puntos, un ángulo, una coordenada normalizada, etc.).
- Vector de características: una lista ordenada de características, escrita
  como x = [x1, x2, ..., xd]. Es lo que la IA realmente "ve".
- Conjunto de datos (dataset): muchas muestras con sus etiquetas.
- Entrenamiento: proceso por el que el modelo aprende a mapear x -> etiqueta.
- Generalización: que el modelo acierte con datos nuevos que no vio al
  entrenar.

---

## 1) `capture_data.py`: de imágenes a números

Objetivo: transformar cada frame de la webcam en un vector numérico x y
asociarlo a una etiqueta y que tú eliges.

Cómo se logra:

- OpenCV abre la webcam y lee frames (imágenes).
- MediaPipe detecta el rostro y localiza puntos clave (landmarks) como ojos,
  nariz, boca, cejas. Estos puntos vienen en coordenadas (x, y) relativas a la
  imagen.
- A partir de esos puntos se arma un vector de características. Hay opciones:
  - Coordenadas normalizadas (para reducir efecto de escala/posición).
  - Distancias entre pares de puntos (invariantes a traslación).
  - Ángulos formados por tríos de puntos (capturan postura/gesto).
- El vector x se guarda junto a su etiqueta y (por ejemplo, y = "feliz").
- Al final, se guardan todos los x en `features.npy` y todos los y en
  `labels.npy`.

Idea matemática clave: representación

- Una imagen cruda es muy grande (miles o millones de números). En vez de
  usar todos los píxeles, usamos puntos clave del rostro que resumen la
  información relevante para expresiones.
- Un vector x en R^d (d = número de características). Por ejemplo, si
  guardamos 100 distancias, entonces x ∈ R^100.

Normalización (por qué y cómo)

- Si alguien está más cerca de la cámara, todas las distancias aumentan.
  Para reducir esa variación, se normalizan las características. Dos formas:
  1) Por escala del rostro: dividir todas las distancias por una distancia de
     referencia (p. ej., entre centros de ojos). Si d_ij es la distancia entre
     puntos i y j, y s es la distancia de referencia, entonces
     d'_ij = d_ij / s.
  2) Estandarización estadística: si luego, en entrenamiento, calculamos
     media μ y desviación σ por característica, podemos transformar
     x' = (x − μ) / σ.

Ejemplo simple (ficticio)

- Supón que usamos solo dos características: apertura de boca (A) y elevación
  de cejas (E). Entonces x = [A, E].
- Para algunos frames etiquetados como "feliz":
  - x1 = [0.62, 0.30]
  - x2 = [0.58, 0.25]
- Para "triste":
  - x3 = [0.20, 0.05]
  - x4 = [0.18, 0.10]
- Guardamos X = [x1, x2, x3, x4] y y = ["feliz", "feliz", "triste",
  "triste"].

Buenas prácticas al capturar

- Iluminación estable, cara centrada, distintas variaciones (ligera rotación,
  con/ sin gafas).
- Recolecta ejemplos balanceados por clase (similar cantidad de cada etiqueta).
- No te muevas demasiado rápido: facilitará que MediaPipe identifique bien.
- Si no hay rostro, no se guarda muestra (evitar "datos basura").

---

## 2) `train_model.py`: aprender con SVM

Objetivo: aprender una función f(x) que prediga la etiqueta a partir del vector
x.

Qué hace el script:

- Carga `features.npy` (matriz X de tamaño N × d) y `labels.npy` (vector y de
  tamaño N).
- Divide en entrenamiento y validación (p. ej., 80%/20%).
- (Opcional recomendado) Ajusta y aplica un escalador (StandardScaler) para que
  cada característica tenga media ≈ 0 y desviación ≈ 1.
- Entrena un clasificador de Máquinas de Vectores de Soporte (SVM).
- Evalúa con métricas (accuracy, matriz de confusión) y guarda `model.joblib`.

SVM en pocas ideas y con un poco de matemática

- Caso binario (dos clases) con etiquetas y_i ∈ {−1, +1}:
  - Buscamos un hiperplano w · x + b = 0 que separe las clases con el mayor
    margen posible (distancia a los puntos más cercanos).
  - Problema de optimización (soft-margin con parámetro C > 0):
    Minimizar  (1/2) ||w||^2 + C Σ ξ_i
    sujeto a   y_i (w · x_i + b) ≥ 1 − ξ_i,   ξ_i ≥ 0
  - Intuición: ||w|| pequeño = margen grande; ξ_i son "penalizaciones" por
    errores o puntos difíciles. C equilibra margen vs. errores.
- Multiclase: scikit-learn usa estrategias como "uno contra el resto": entrena
  un clasificador binario por clase y elige la clase con mayor puntuación.
- Kernels: si la separación no es lineal, se puede usar un "kernel" (p. ej.,
  RBF) para curvar la frontera de decisión en un espacio transformado. Para
  empezar, un SVM lineal suele funcionar bien con pocas características.

Por qué SVM para expresiones faciales sencillas

- Con pocos datos y características bien diseñadas, un SVM lineal puede ser
  robusto y rápido.
- Tolera dimensiones moderadas y es menos propenso a sobreajustar que modelos
  muy complejos.

Evaluación

- Accuracy: proporción de aciertos sobre el total.
- Matriz de confusión: tabla que muestra en qué clases se confunde el modelo.
- Validación cruzada (opcional): promedia resultados sobre varias particiones.

Guardado del modelo

- Se usa `joblib` para serializar el modelo entrenado (y, si se usa, el
  escalador). Esto permite cargarlo luego sin reentrenar.

Ejemplo mínimo (ilustrativo)

```python
import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# X: N x d, y: N
X = np.array([[0.62, 0.30], [0.58, 0.25], [0.20, 0.05], [0.18, 0.10]])
y = np.array(["feliz", "feliz", "triste", "triste"])  # etiquetas string

# Pipeline: escalado + SVM lineal
clf = make_pipeline(StandardScaler(with_mean=True, with_std=True),
                    LinearSVC(C=1.0))

clf.fit(X, y)
print("Predicción de [0.50, 0.22]:", clf.predict([[0.50, 0.22]])[0])
```

Interpretación de C

- C grande: intenta clasificar todo perfecto (menos margen, más riesgo de
  sobreajuste).
- C pequeño: permite más errores a cambio de un margen mayor (mejor
  generalización).

---

## 3) `live_demo.py`: predicción en tiempo real

Objetivo: repetir el preprocesamiento de `capture_data.py` (mismas
características) y aplicar el modelo entrenado para predecir la clase del frame
actual.

Qué hace el script:

- Abre webcam y detecta rostro + landmarks con MediaPipe.
- Convierte a vector de características exactamente como en la captura
  (misma definición y orden; esto es crucial).
- Carga `model.joblib` (y el escalador si el modelo lo incluye en un pipeline).
- Calcula la predicción y la dibuja en pantalla con OpenCV (texto, color,
  probabilidad aproximada si se dispone de ella).

Notas de rendimiento y robustez

- Consistencia: si las características durante la demo no coinciden con las
  del entrenamiento (orden, normalización), las predicciones fallarán.
- Latencia: cuanto menos características y más simple el modelo, más FPS.
- Control de errores: si no se detecta rostro en un frame, mostrar "sin rostro"
  en vez de una predicción.

Ejemplo de ciclo (conceptual)

```text
mientras la cámara esté abierta:
  - leer frame
  - detectar rostro y landmarks
  - construir vector x
  - y_pred = modelo.predecir(x)
  - mostrar y_pred sobre el frame
```

---

## Diseño de características (features) para expresiones

Ejemplos de rasgos útiles y fáciles:

- Apertura de boca: distancia entre labio superior e inferior
  normalizada por ancho de la boca.
- Sonrisa: relación entre ancho de la boca y distancia nariz–boca.
- Elevación de cejas: distancia cejas–ojos normalizada por el ancho ocular.
- Simetría: diferencias izquierda–derecha de ciertas medidas.

Cómo calcular distancias y ángulos

- Distancia euclídea entre dos puntos p_i = (x_i, y_i) y p_j = (x_j, y_j):
  d(i, j) = sqrt((x_i − x_j)^2 + (y_i − y_j)^2)
- Ángulo (opcional) entre vectores a y b desde un punto:
  cos(θ) = (a · b) / (||a|| · ||b||)

Normalizar por escala y posición

- Centrar las coordenadas (restar el centro del rostro) y dividir por una
  escala (p. ej., distancia entre centros de ojos) hace que rasgos sean más
  comparables entre personas y posiciones.

Importante: orden y definición fijos

- Una vez definida la lista de características (y su orden), hay que mantenerla
  igual en captura y en demo. Cambiar el orden rompe la coherencia de X.

---

## Buenas prácticas de datos y evaluación

- Balanceo: intenta tener cantidades similares de ejemplos por clase.
- Variabilidad: captura ejemplos en distintas condiciones (ligera rotación,
  con/sin gafas, diferentes expresiones sutiles) para mejorar generalización.
- Separación de conjuntos: no evalúes sobre lo mismo que usas para entrenar.
- Métricas: usa accuracy y mira la matriz de confusión para entender errores.
- Semillas aleatorias: fija `random_state` para resultados reproducibles.

Matriz de confusión (mini-ejemplo)

```text
                 Predicho
              feliz  neutro  triste
Real  feliz     18      2       0
      neutro     3     15       2
      triste     1      2      17
```

- Aquí el modelo confunde a veces "neutro" con "feliz" (quizá la boca se
  abre un poco en neutro en los datos). Esto da pistas para mejorar rasgos.

---

## Preguntas frecuentes (FAQ)

- No detecta rostro: asegúrate de buena iluminación y rostro visible. Maneja
  en el código el caso sin detección para no guardar basura.
- ¿Puedo añadir más clases?: sí. Captura datos para la nueva etiqueta y vuelve
  a entrenar. Asegúrate de tener suficientes ejemplos.
- ¿Puedo usar probabilidades?: SVM lineal no da probabilidades directamente,
  pero scikit-learn puede calibrarlas (Platt scaling) con `probability=True`
  en `SVC` o usando calibración posterior (`CalibratedClassifierCV`).
- ¿Por qué no una red neuronal?: con pocos datos, SVM + buenas features suele
  rendir mejor y es más simple/fácil de depurar. Con muchos datos, CNNs pueden
  superar, pero requieren más cómputo y cuidado.

---

## Privacidad y seguridad

- Todo ocurre localmente: la webcam no envía nada a internet.
- No subas a repositorio archivos personales ni los artefactos generados
  (`features.npy`, `labels.npy`, `model.joblib`). Añádelos a `.gitignore`.

---

## Mini guía operativa

- Capturar datos: `python capture_data.py`
  - Sigue las instrucciones del script para etiquetar.
- Entrenar: `python train_model.py`
  - Revisa el reporte de métricas y el archivo `model.joblib` generado.
- Demo en vivo: `python live_demo.py`
  - Deberías ver la etiqueta sobre tu rostro en tiempo real.

Si quieres repetir mejor:

1) Borra o guarda aparte `features.npy`/`labels.npy`/`model.joblib`.
2) Vuelve a capturar con mejor balance y variedad.
3) Reentrena y compara resultados.

---

## Apéndice: checklist conceptual por script

`capture_data.py`

- [ ] Detecta rostro y landmarks de forma estable
- [ ] Extrae características definidas y en orden fijo
- [ ] Normaliza (por escala y/o con estadística en entrenamiento)
- [ ] Guarda X (N × d) y y (N)

`train_model.py`

- [ ] Carga X, y y divide train/valid
- [ ] Aplica `StandardScaler` en pipeline con el SVM
- [ ] Ajusta hiperparámetros básicos (p. ej., C)
- [ ] Evalúa y guarda `model.joblib`

`live_demo.py`

- [ ] Repite exactamente las mismas características
- [ ] Carga el pipeline (escalador + SVM)
- [ ] Maneja frames sin rostro
- [ ] Muestra predicción y FPS de forma legible

---

## Glosario rápido

- Landmark: punto anatómico detectado automáticamente (ojo, ceja, comisura).
- Feature (característica): número que cuantifica algo del rostro.
- Vector de características: lista de características para un frame.
- Etiqueta: clase a predecir (feliz, neutro, triste, ...).
- SVM: modelo que separa clases buscando un margen máximo.
- Margen: distancia entre el hiperplano y los puntos más cercanos.
- Hiperparámetro: valor que eliges antes de entrenar (p. ej., C del SVM).
- Overfitting (sobreajuste): aprende demasiado el entrenamiento y falla en
  nuevos datos.

---

## Conclusión

El éxito del sistema depende de dos pilares: (1) que las características
representen bien las expresiones y (2) que el entrenamiento esté bien
validado. Con una captura cuidadosa, un diseño de rasgos consistente y un SVM
bien escalado, puedes lograr predicciones en vivo útiles y estables sin
necesitar grandes cantidades de datos ni modelos complejos.
