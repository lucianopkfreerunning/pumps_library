

## -----------------------      5#      ------------------------- ##


## -----------------------     Uso de Gemini     ---------------- ##



"""En este código se generaliza la extracción de los valores de los ejes X e Y para todos los gráficos,
fijando el origen (0,0) en el vértice inferior izquierdo y guardando el resultado en ejes_graficos.pkl"""

import pickle
import re
import cv2
import easyocr
import numpy as np

# 1. Cargar las imágenes originales y el archivo de esquinas/rectángulos
with open("Bombas/Bell_and_Gossett/datos/graficos_codificados.pkl", "rb") as f:
    graficos_originales = pickle.load(f)

with open("Bombas/Bell_and_Gossett/datos/esquinas_graficos.pkl", "rb") as f:
    esquinas = pickle.load(f)

# 2. Inicializar EasyOCR
print("Cargando modelo EasyOCR...")
reader = easyocr.Reader(["en"], gpu=False)

# Usamos solo dígitos y puntos/comas para no confundir al modelo de EasyOCR
allowlist_ejes = "0123456789.,-"
patron_numero = re.compile(r"^\d+(\.\d+)?$")

todos_los_ejes = []

print(f"Procesando ejes X e Y en {len(graficos_originales)} imágenes...")

# 3. Recorrer cada gráfico de la lista
for idx, imagen_bgr in enumerate(graficos_originales):
    eq = esquinas[idx]
    x, y, w, h = eq["bbox"][0], eq["bbox"][1], eq["bbox"][2], eq["bbox"][3]

    # --- DEFINICIÓN DE ROIs PARA EJES ---
    # ROI Eje X (Abajo de la cuadrícula)
    x1_roi_x = x + 5
    x2_roi_x = x + int(w * 1.01)
    y1_roi_x = y + h + 3
    y2_roi_x = y + h + int(h * 0.05)

    # ROI Eje Y (A la izquierda de la cuadrícula)
    # x - 4 asegura no incluir la línea vertical del borde (que causa que lea "1005")
    x1_roi_y = x - int(w * 0.05)
    x2_roi_y = x - 3
    y1_roi_y = y - int(h * 0.02)
    y2_roi_y = y + h - 20

    roi_x = imagen_bgr[y1_roi_x:y2_roi_x, x1_roi_x:x2_roi_x]
    roi_y = imagen_bgr[y1_roi_y:y2_roi_y, x1_roi_y:x2_roi_y]

    # --- LECTURA OCR ---
    res_x = reader.readtext(
        roi_x, allowlist=allowlist_ejes, mag_ratio=2.0, text_threshold=0.20
    )
    res_y = reader.readtext(
        roi_y, allowlist=allowlist_ejes, mag_ratio=2.0, text_threshold=0.20
    )

    # Imprimir depuración para el Gráfico 11 (índice 10 en Python)
    if idx == 47:
        print(f"\n--- DETECCIONES RAW EJE Y (Gráfico 11) ---")
        for _, txt, conf in res_x:
            print(f"  • Detectado: '{txt}' | Confianza: {conf:.2f}")

    # --- EXTRAER EJE X ---
    eje_x_puntos = []
    for bbox, texto, confianza in res_x:
        # Limpiar cualquier caracter no numérico (comas, guiones o espacios)
        texto_limpio = re.sub(r"[^\d.]", "", texto.replace(",", "")).strip()

        if patron_numero.match(texto_limpio) and confianza > 0.15:
            valor_num = (
                float(texto_limpio)
                if "." in texto_limpio
                else int(texto_limpio)
            )

            xs_roi = [pt[0] for pt in bbox]
            pixel_x_medio = x1_roi_x + int(np.mean(xs_roi))

            # Descartar 0 detectado cerca del origen para evitar duplicados
            if valor_num == 0 and abs(pixel_x_medio - x) < int(w * 0.05):
                continue

            eje_x_puntos.append((pixel_x_medio, valor_num))

    # --- EXTRAER EJE Y ---
    eje_y_puntos = []
    for bbox, texto, confianza in res_y:
        # Limpiar cualquier caracter no numérico
        texto_limpio = (
    re.sub(r"[^\d.]", "", texto.replace(",", ".")).strip().rstrip(".")
)
        texto_limpio = texto_limpio.rstrip("-")

        if patron_numero.match(texto_limpio) and confianza > 0.15:
            valor_num = (
                float(texto_limpio)
                if "." in texto_limpio
                else int(texto_limpio)
            )

            ys_roi = [pt[1] for pt in bbox]
            pixel_y_medio = y1_roi_y + int(np.mean(ys_roi))

            # Descartar 0 detectado cerca del origen para evitar duplicados
            if valor_num == 0 and abs(pixel_y_medio - (y + h)) < int(h * 0.05):
                continue

            eje_y_puntos.append((pixel_y_medio, valor_num))

    # --- AGREGAR ANCLAS DE ORIGEN (0,0) Y ORDENAR ---
    lista_eje_x = [(x, 0)] + eje_x_puntos
    lista_eje_x.sort(key=lambda item: item[0])

    lista_eje_y = [(y + h, 0)] + eje_y_puntos
    lista_eje_y.sort(key=lambda item: item[0], reverse=True)

    registro_ejes = {
        "indice": idx,
        "eje_x": lista_eje_x,
        "eje_y": lista_eje_y,
    }

    todos_los_ejes.append(registro_ejes)

    print(
        f"  ✓ Imagen {idx + 1}/{len(graficos_originales)}: "
        f"Eje X ({len(lista_eje_x)} valores), Eje Y ({len(lista_eje_y)} valores)"
    )

# 4. Exportar el resultado general a .pkl
archivo_salida = "Bombas/Bell_and_Gossett/datos/ejes_graficos.pkl"
with open(archivo_salida, "wb") as f_out:
    pickle.dump(todos_los_ejes, f_out)

print(
    f"\n¡Proceso finalizado! Se guardaron los ejes en '{archivo_salida}' con éxito."
)