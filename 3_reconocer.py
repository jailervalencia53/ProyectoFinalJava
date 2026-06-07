import cv2
import mediapipe as mp
import numpy as np
import json
import os
import time
import collections

# ============================================================
#  PASO 3 — RECONOCEDOR EN TIEMPO REAL
#  Usa la cámara para reconocer letras A-Z en tiempo real
#  Requiere: modelo_senas.h5  y  clases.json
#
#  USO:
#    py -3.10 3_reconocer.py
#    Muestra la letra que estás haciendo con la mano
#    Presiona Q para salir
# ============================================================

# ── Verificar archivos ────────────────────────────────────
for archivo in ["modelo_senas.h5", "clases.json"]:
    if not os.path.exists(archivo):
        print(f"ERROR: No se encontró {archivo}")
        print("Primero ejecuta: py -3.10 2_entrenar_modelo.py")
        exit(1)

# ── Cargar modelo y clases ────────────────────────────────
print("Cargando modelo...")
import tensorflow as tf
from tensorflow.keras.models import load_model

model  = load_model("modelo_senas.h5")
with open("clases.json", "r") as f:
    clases = json.load(f)

print(f"Modelo cargado. Letras: {', '.join(clases)}")

# ── MediaPipe ─────────────────────────────────────────────
mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands      = mp_hands.Hands(max_num_hands=1,
                             min_detection_confidence=0.75,
                             min_tracking_confidence=0.75)

def extraer_landmarks(hand_landmarks):
    puntos = []
    for lm in hand_landmarks.landmark:
        puntos.extend([lm.x, lm.y, lm.z])
    base_x, base_y, base_z = puntos[0], puntos[1], puntos[2]
    norm = []
    for i in range(0, len(puntos), 3):
        norm.extend([
            puntos[i]   - base_x,
            puntos[i+1] - base_y,
            puntos[i+2] - base_z,
        ])
    return norm

# ── Suavizado de predicciones ─────────────────────────────
SUAVIZADO     = 10          # frames para suavizar
UMBRAL_CONF   = 0.75        # confianza mínima para mostrar letra
predicciones  = collections.deque(maxlen=SUAVIZADO)

# ── Cámara ────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
fps_contador = 0
fps_tiempo   = time.time()
fps_actual   = 0

letra_actual    = "?"
confianza_actual = 0.0
colores_letra   = {}

# Asignar color por letra para hacerlo visual
import random
random.seed(42)
for l in clases:
    h = random.randint(60, 200)
    colores_letra[l] = (h, min(255, h+80), 180)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h_f, w_f = frame.shape[:2]
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res   = hands.process(rgb)

    # ── FPS ───────────────────────────────────────────────
    fps_contador += 1
    if time.time() - fps_tiempo >= 1.0:
        fps_actual   = fps_contador
        fps_contador = 0
        fps_tiempo   = time.time()

    mano_detectada = False
    top3 = []

    if res.multi_hand_landmarks:
        mano_detectada = True
        hl = res.multi_hand_landmarks[0]

        # Dibujar landmarks
        mp_drawing.draw_landmarks(
            frame, hl, mp_hands.HAND_CONNECTIONS,
            mp_drawing.DrawingSpec(color=(99,102,241), thickness=2, circle_radius=3),
            mp_drawing.DrawingSpec(color=(52,211,153), thickness=2),
        )

        # Predecir
        lm_data = extraer_landmarks(hl)
        X_input = np.array([lm_data], dtype=np.float32)
        probs   = model.predict(X_input, verbose=0)[0]

        idx_top  = np.argsort(probs)[::-1]
        top3     = [(clases[i], float(probs[i])) for i in idx_top[:3]]

        pred_idx  = idx_top[0]
        confianza = float(probs[pred_idx])
        predicciones.append(pred_idx)

        # Suavizar: letra más frecuente en el buffer
        from collections import Counter
        mas_comun = Counter(predicciones).most_common(1)[0][0]

        if confianza >= UMBRAL_CONF:
            letra_actual     = clases[mas_comun]
            confianza_actual = confianza
        else:
            letra_actual     = "?"
            confianza_actual = confianza
    else:
        predicciones.clear()
        letra_actual     = "?"
        confianza_actual = 0.0

    # ── Fondo superior ────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w_f, 120), (12, 14, 20), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)

    # ── Letra grande ──────────────────────────────────────
    if letra_actual != "?" and mano_detectada:
        col = colores_letra.get(letra_actual, (255, 255, 255))
    else:
        col = (100, 108, 140)

    cv2.putText(frame, letra_actual,
                (30, 100), cv2.FONT_HERSHEY_SIMPLEX, 3.2, col, 6)

    # ── Barra de confianza ────────────────────────────────
    bar_x, bar_y, bar_w, bar_h = 160, 30, 300, 22
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (30,35,52), -1)
    fill = int(bar_w * confianza_actual)
    bar_col = (52,211,153) if confianza_actual>=UMBRAL_CONF else (251,191,36)
    if fill > 0:
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x+fill, bar_y+bar_h), bar_col, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x+bar_w, bar_y+bar_h), (60,66,90), 1)
    cv2.putText(frame, f"Confianza: {confianza_actual*100:.0f}%",
                (bar_x, bar_y-6), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (155,162,195), 1)

    # ── Top 3 predicciones ────────────────────────────────
    if top3:
        cv2.putText(frame, "Top 3:", (bar_x, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100,108,140), 1)
        for j, (letra, prob) in enumerate(top3):
            t_col = (255,255,255) if j==0 else (130,138,170)
            cv2.putText(frame, f"{letra}: {prob*100:.0f}%",
                        (bar_x + j*95, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, t_col, 1 if j>0 else 2)

    # ── FPS + estado ──────────────────────────────────────
    cv2.putText(frame, f"FPS: {fps_actual}",
                (w_f-110, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100,108,140), 1)

    estado_txt = "MANO DETECTADA" if mano_detectada else "Muestra tu mano"
    estado_col = (52,211,153) if mano_detectada else (248,99,80)
    cv2.putText(frame, estado_txt,
                (w_f-220, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, estado_col, 2)

    # ── Instrucción ───────────────────────────────────────
    cv2.putText(frame, "Q = salir",
                (w_f-110, h_f-12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100,108,140), 1)

    # ── Zona de detección (guía visual) ───────────────────
    cx, cy = w_f//2 + 180, h_f//2
    r = 130
    cv2.circle(frame, (cx, cy), r, (40, 46, 70), 2)
    cv2.putText(frame, "zona ideal",
                (cx-45, cy+r+18), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (60,66,90), 1)

    cv2.imshow("Reconocedor de Senas A-Z", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
