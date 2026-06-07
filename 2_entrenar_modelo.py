import json
import numpy as np
import os

# ============================================================
#  PASO 2 — ENTRENAR EL MODELO
#  Usa los datos grabados para entrenar una red neuronal
#  Requiere: pip install tensorflow scikit-learn numpy
#
#  USO:
#    py -3.10 2_entrenar_modelo.py
#    Genera: modelo_senas.h5  y  clases.json
# ============================================================

DATOS_PATH = os.path.join("datos_senas", "dataset.json")

# ── Verificar datos ───────────────────────────────────────
if not os.path.exists(DATOS_PATH):
    print("ERROR: No se encontró datos_senas/dataset.json")
    print("Primero ejecuta: py -3.10 1_recolectar_datos.py")
    exit(1)

with open(DATOS_PATH, "r") as f:
    dataset = json.load(f)

letras_disponibles = sorted(dataset.keys())
print(f"\n=== DATOS ENCONTRADOS ===")
total_muestras = 0
for l in letras_disponibles:
    n = len(dataset[l])
    barra = "█" * (n // 5)
    print(f"  {l}: {barra} ({n} muestras)")
    total_muestras += n

print(f"\nTotal: {total_muestras} muestras, {len(letras_disponibles)} letras")

if total_muestras < 50:
    print("\nERROR: Muy pocas muestras. Recolecta al menos 20 por letra.")
    exit(1)

# ── Preparar datos ────────────────────────────────────────
print("\nPreparando datos...")
X, y = [], []

for idx, letra in enumerate(letras_disponibles):
    for muestra in dataset[letra]:
        X.append(muestra)
        y.append(idx)

X = np.array(X, dtype=np.float32)
y = np.array(y, dtype=np.int32)

print(f"Shape X: {X.shape}")
print(f"Shape y: {y.shape}")
print(f"Clases: {letras_disponibles}")

# ── Guardar clases ────────────────────────────────────────
with open("clases.json", "w") as f:
    json.dump(letras_disponibles, f)
print("Clases guardadas en clases.json")

# ── Split train/test ──────────────────────────────────────
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelBinarizer

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

lb = LabelBinarizer()
y_train_oh = lb.fit_transform(y_train)
y_test_oh  = lb.transform(y_test)

n_clases = len(letras_disponibles)

# ── Modelo ────────────────────────────────────────────────
print("\nConstruyendo modelo...")

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

n_features = X.shape[1]  # 63 (21 landmarks × 3 coordenadas)

model = Sequential([
    Dense(256, activation="relu", input_shape=(n_features,)),
    BatchNormalization(),
    Dropout(0.3),

    Dense(128, activation="relu"),
    BatchNormalization(),
    Dropout(0.3),

    Dense(64, activation="relu"),
    Dropout(0.2),

    Dense(n_clases, activation="softmax"),
])

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# ── Entrenamiento ─────────────────────────────────────────
print("\nEntrenando...")

callbacks = [
    EarlyStopping(patience=15, restore_best_weights=True, verbose=1),
    ReduceLROnPlateau(factor=0.5, patience=8, verbose=1),
]

history = model.fit(
    X_train, y_train_oh,
    epochs=150,
    batch_size=32,
    validation_data=(X_test, y_test_oh),
    callbacks=callbacks,
    verbose=1,
)

# ── Evaluación ────────────────────────────────────────────
loss, acc = model.evaluate(X_test, y_test_oh, verbose=0)
print(f"\n=== RESULTADO ===")
print(f"  Precisión en test: {acc*100:.1f}%")
print(f"  Loss:              {loss:.4f}")

# ── Guardar modelo ────────────────────────────────────────
model.save("modelo_senas.h5")
print(f"\nModelo guardado: modelo_senas.h5")

# ── Reporte por clase ─────────────────────────────────────
from sklearn.metrics import classification_report

y_pred = model.predict(X_test, verbose=0)
y_pred_idx = np.argmax(y_pred, axis=1)

print("\n=== PRECISIÓN POR LETRA ===")
report = classification_report(
    y_test, y_pred_idx,
    target_names=letras_disponibles,
    zero_division=0
)
print(report)

print("\nListo. Ahora ejecuta: py -3.10 3_reconocer.py")
