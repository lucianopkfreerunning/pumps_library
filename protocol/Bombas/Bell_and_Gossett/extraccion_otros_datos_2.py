import pickle
import cv2
import easyocr
import numpy as np


## --------------- 7# ---------------- ##

"""En estre archivo se sacarán los RPM y los modelos de las bombas"""

# 1. Inicializar el lector de EasyOCR (idioma inglés)
reader = easyocr.Reader(["en"], gpu=False)

# 2. Cargar archivos desde la carpeta 'datos/'
print("Cargando imágenes y esquinas...")
with open("Bombas/Bell_and_Gossett/datos/graficos_codificados_2.pkl", "rb") as archivo:
    graficos_originales = pickle.load(archivo)

with open("Bombas/Bell_and_Gossett/datos/esquinas_graficos_2.pkl", "rb") as archivo:
    esquinas_de_graficos = pickle.load(archivo)

total_graficos = len(graficos_originales)
resultados_cabeceras = []

# Porcentajes de ROI confirmados
pct_x_min = 0.70
pct_x_max = 1.00
pct_y_min = 0.00
pct_y_max = 0.15

print(f"Procesando {total_graficos} gráficos en lote...\n")

# 3. Recorrer todos los gráficos
for idx in range(total_graficos):
    imagen_original = graficos_originales[idx]
    esq_anal = esquinas_de_graficos[idx]

    x, y, w, h = esq_anal["bbox"]

    # Definir ROI usando las proporciones validadas
    roi_x1 = max(0, x + int(pct_x_min * w))
    roi_x2 = min(imagen_original.shape[1], x + int(pct_x_max * w))
    roi_y1 = max(0, y + int(pct_y_min * h))
    roi_y2 = min(imagen_original.shape[0], y + int(pct_y_max * h))

    # Recortar la región superior derecha
    recorte_roi = imagen_original[roi_y1:roi_y2, roi_x1:roi_x2]

    # Ejecutar EasyOCR
    resultados_ocr = reader.readtext(recorte_roi)

    textos_detectados = []
    detalles_ocr = []

    for bbox_txt, texto, confianza in resultados_ocr:
        if confianza > 0.2:  # Umbral de confianza
            textos_detectados.append(texto)
            detalles_ocr.append(
                {
                    "texto": texto,
                    "confianza": float(confianza),
                }
            )

    resultados_cabeceras.append(
        {
            "indice": idx,
            "textos": textos_detectados,
            "detalles": detalles_ocr,
        }
    )

    print(
        f"  ✓ Gráfico {idx + 1}/{total_graficos}: {textos_detectados if textos_detectados else 'Sin detecciones'}"
    )

# 4. Guardar archivo final pickle
archivo_salida = "Bombas/Bell_and_Gossett/datos/cabeceras_graficos_2.pkl"
with open(archivo_salida, "wb") as f_out:
    pickle.dump(resultados_cabeceras, f_out)

print(
    f"\n¡Extracción finalizada con éxito! Todos los textos se guardaron en '{archivo_salida}'."
)