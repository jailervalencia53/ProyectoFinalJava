import cv2
import mediapipe as mp
import numpy as np
import os
import json

# ============================================================
#  PASO 1 — RECOLECTAR DATOS
#  Graba los landmarks de tu mano para cada letra A-Z
#  Requiere: pip install opencv-python mediapipe numpy
#
#  USO:
#    py -3.10 1_recolectar_datos.py
#    - Presiona la letra que quieres grabar (ej: A)
#    - Mantén la seña y presiona ESPACIO para capturar
#    - Captura al menos 50 muestras por letra
#    - Presiona Q para salir
# ============================================================

mp_hands   = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands      = mp_hands.Hands(max_num_hands=1,
                             min_detection_confidence=0.7,
                             min_tracking_confidence=0.7)

LETRAS     = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
DATOS_DIR  = "datos_senas"
os.makedirs(DATOS_DIR, exist_ok=True)

# Cargar datos existentes
dataset = {}
dataset_path = os.path.join(DATOS_DIR, "dataset.json")
if os.path.exists(dataset_path):
    with open(dataset_path, "r") as f:
        dataset = json.load(f)

cap          = cv2.VideoCapture(0)
letra_actual = "A"
capturando   = False
conteo       = {l: len(dataset.get(l, [])) for l in LETRAS}

def extraer_landmarks(hand_landmarks):
    puntos = []
    for lm in hand_landmarks.landmark:
        puntos.extend([lm.x, lm.y, lm.z])
    # Normalizar respecto a la muñeca
    base_x, base_y, base_z = puntos[0], puntos[1], puntos[2]
    norm = []
    for i in range(0, len(puntos), 3):
        norm.extend([
            puntos[i]   - base_x,
            puntos[i+1] - base_y,
            puntos[i+2] - base_z,
        ])
    return norm

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w  = frame.shape[:2]
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res   = hands.process(rgb)

    mano_detectada = False

    if res.multi_hand_landmarks:
        mano_detectada = True
        hl = res.multi_hand_landmarks[0]
        mp_drawing.draw_landmarks(frame, hl, mp_hands.HAND_CONNECTIONS)

        if capturando:
            lm_data = extraer_landmarks(hl)
            if letra_actual not in dataset:
                dataset[letra_actual] = []
            dataset[letra_actual].append(lm_data)
            conteo[letra_actual] = len(dataset[letra_actual])

            # Guardar cada captura
            with open(dataset_path, "w") as f:
                json.dump(dataset, f)

    capturando = False  # solo captura 1 frame por ESPACIO

    # ── UI ────────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 110), (15, 17, 28), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Letra actual
    color_det = (52, 211, 153) if mano_detectada else (100, 108, 140)
    cv2.putText(frame, f"Letra: {letra_actual}",
                (20, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color_det, 3)

    # Conteo
    c = conteo.get(letra_actual, 0)
    bar_color = (52, 211, 153) if c >= 50 else (251, 191, 36)
    cv2.putText(frame, f"Muestras: {c}/50",
                (240, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.0, bar_color, 2)

    # Instrucciones
    cv2.putText(frame, "Letra: A-Z  |  ESPACIO=capturar  |  ESC=salir",
                (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (155, 162, 195), 1)

    # Barra de progreso letras (abajo)
    bw = w // 26
    for i, l in enumerate(LETRAS):
        c_l = conteo.get(l, 0)
        pct = min(c_l / 50, 1.0)
        bx  = i * bw
        by  = h - 30
        # fondo
        cv2.rectangle(frame, (bx+1, by), (bx+bw-1, h-4), (30,35,52), -1)
        # relleno
        fill_h = int(26 * pct)
        if fill_h > 0:
            col = (52,211,153) if pct >= 1.0 else (251,191,36)
            cv2.rectangle(frame, (bx+1, h-4-fill_h), (bx+bw-1, h-4), col, -1)
        # letra
        font_col = (255,255,255) if l == letra_actual else (100,108,140)
        cv2.putText(frame, l, (bx+2, h-6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, font_col, 1)

    # Estado mano
    estado = "MANO DETECTADA" if mano_detectada else "Sin mano"
    col_e  = (52,211,153) if mano_detectada else (248,99,80)
    cv2.putText(frame, estado, (w-220, 48),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, col_e, 2)

    cv2.imshow("Recolector de Senas — Paso 1", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == 27:  # ESC para salir
        break
    elif key == ord(' ') and mano_detectada:
        capturando = True
    elif 0 < key < 256 and chr(key).upper() in LETRAS:
        letra_actual = chr(key).upper()

cap.release()
cv2.destroyAllWindows()

# Resumen final
print("\n=== RESUMEN DE DATOS ===")
total = 0
for l in LETRAS:
    c = conteo.get(l, 0)
    barra = "█" * (c // 5) + "░" * ((50 - c) // 5)
    print(f"  {l}: {barra} {c}/50")
    total += c
print(f"\nTotal de muestras: {total}")
print(f"Archivo guardado en: {dataset_path}")
print("\nCuando tengas al menos 20 muestras por letra,")
print("ejecuta: py -3.10 2_entrenar_modelo.py")
