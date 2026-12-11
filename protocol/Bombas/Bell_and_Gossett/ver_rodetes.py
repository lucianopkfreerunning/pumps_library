import pickle
import re
import cv2
import easyocr
import matplotlib.pyplot as plt
import numpy as np


"""Este código se usa para ver cómo se toma el ROI para sacar los rodetes."""

INDEX_GRAFICO = 11  # Gráfico 6 (índice 5)

# 1. Cargar datos
with open("Bombas/Bell_and_Gossett/datos/graficos_codificados.pkl", "rb") as f:
    graficos_originales = pickle.load(f)

with open("Bombas/Bell_and_Gossett/datos/esquinas_graficos.pkl", "rb") as f:
    esquinas = pickle.load(f)

# 2. Inicializar EasyOCR
print("Cargando modelo EasyOCR...")
reader = easyocr.Reader(["en"], gpu=False)

imagen_bgr = graficos_originales[INDEX_GRAFICO].copy()
eq = esquinas[INDEX_GRAFICO]

x, y, w, h = eq["bbox"][0], eq["bbox"][1], eq["bbox"][2], eq["bbox"][3]

# Delimitación del ROI
x1_roi = max(0, x - int(w * 0))
x2_roi = x + int(w * 0.1)
y1_roi = y + int(0.02 * h)
y2_roi = y + int(h * 0.8)

roi = imagen_bgr[y1_roi:y2_roi, x1_roi:x2_roi]

# 3. OCR con '*' INCLUIDO en el allowlist
resultados = reader.readtext(
    roi,
    allowlist='0123456789."\'*',  # <--- Agregamos el asterisco aquí
    mag_ratio=2.0,
    text_threshold=0.20,
    low_text=0.20,
)

patron_rodete = re.compile(r'^\d+(\.\d+)?["\']?$')
rodetes = []

print(f"\nProcesando Gráfico {INDEX_GRAFICO + 1}...")

for bbox, texto, confianza in resultados:
    # Eliminar el asterisco y espacios antes de validar
    texto_sin_asterisco = texto.replace("*", "").strip()

    # Validar la cadena limpia (ej. "6"* " se convierte en "6"")
    if patron_rodete.match(texto_sin_asterisco) and confianza > 0.15:
        ys_roi = [pt[1] for pt in bbox]
        xs_roi = [pt[0] for pt in bbox]

        y_global = y1_roi + int(np.mean(ys_roi))
        x_global = x1_roi + int(np.mean(xs_roi))

        rodetes.append(
            {
                "texto": texto_sin_asterisco,  # Guardado ya sin el asterisco
                "confianza": confianza,
                "x_global": x_global,
                "y_global": y_global,
                "bbox_global": [
                    (x1_roi + int(pt[0]), y1_roi + int(pt[1])) for pt in bbox
                ],
            }
        )

# Ordenar de arriba a abajo por su posición Y
rodetes.sort(key=lambda r: r["y_global"])

print(f"✓ Rodetes validados ({len(rodetes)} encontrados):")
for r in rodetes:
    print(
        f"   • Rodete: {r['texto']:<8} | Posición Y: {r['y_global']} px | Confianza: {r['confianza']:.2f}"
    )

# 4. Visualización de debug
imagen_debug = imagen_bgr.copy()
cv2.rectangle(imagen_debug, (x1_roi, y1_roi), (x2_roi, y2_roi), (255, 0, 0), 2)

for r in rodetes:
    pts = np.array(r["bbox_global"], np.int32).reshape((-1, 1, 2))
    cv2.polylines(
        imagen_debug, [pts], isClosed=True, color=(0, 255, 0), thickness=2
    )
    cv2.circle(imagen_debug, (r["x_global"], r["y_global"]), 4, (0, 0, 255), -1)
    cv2.putText(
        imagen_debug,
        r["texto"],
        (r["x_global"] + 12, r["y_global"] + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 255),
        2,
    )

plt.figure(figsize=(10, 10))
plt.imshow(cv2.cvtColor(imagen_debug, cv2.COLOR_BGR2RGB))
plt.title(
    f"Debug Gráfico {INDEX_GRAFICO + 1} - Rodetes Detectados: {len(rodetes)}"
)
plt.axis("off")
plt.show()