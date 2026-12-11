import pickle
import re
import cv2
import easyocr
import matplotlib.pyplot as plt
import numpy as np

# 1. Cargar archivos
with open("Bombas/Bell_and_Gossett/datos/graficos_codificados_2.pkl", "rb") as f:
    graficos_originales = pickle.load(f)

with open("Bombas/Bell_and_Gossett/datos/esquinas_graficos_2.pkl", "rb") as f:
    esquinas = pickle.load(f)

# 2. Seleccionar el Gráfico 11 (índice 10)
analizado = 20  # Cambiar aquí si deseas inspeccionar otro gráfico

imagen_bgr = graficos_originales[analizado].copy()
eq = esquinas[analizado]
x, y, w, h = eq["bbox"][0], eq["bbox"][1], eq["bbox"][2], eq["bbox"][3]

# 3. Inicializar EasyOCR
reader = easyocr.Reader(["en"], gpu=False)
allowlist_ejes = "0123456789.,-"

# --- DEFINICIÓN DE ROIs PARA EJES ---
x1_roi_x = x + 5
x2_roi_x = x + int(w * 1.01)
y1_roi_x = y + h + 3
y2_roi_x = y + h + int(h * 0.05)

x1_roi_y = x - int(w * 0.05)
x2_roi_y = x - 3
y1_roi_y = y - int(h * 0.02)
y2_roi_y = y + h - 20

roi_x = imagen_bgr[y1_roi_x:y2_roi_x, x1_roi_x:x2_roi_x].copy()
roi_y = imagen_bgr[y1_roi_y:y2_roi_y, x1_roi_y:x2_roi_y].copy()

# --- EJECUTAR OCR ---
res_x = reader.readtext(
    roi_x, allowlist=allowlist_ejes, mag_ratio=2.0, text_threshold=0.20
)
res_y = reader.readtext(
    roi_y, allowlist=allowlist_ejes, mag_ratio=2.0, text_threshold=0.20
)

# Imprimir lecturas crudas en consola
print(f"=== DETECCIONES RAW EJE X (Gráfico {analizado + 1}) ===")
for bbox, texto, conf in res_x:
    print(f"• Texto: '{texto}' | Confianza: {conf:.2f}")

print(f"\n=== DETECCIONES RAW EJE Y (Gráfico {analizado + 1}) ===")
for bbox, texto, conf in res_y:
    print(f"• Texto: '{texto}' | Confianza: {conf:.2f}")

# --- DIBUJAR DETECCIONES EN LAS ROIs ---
# Eje X
roi_x_vis = roi_x.copy()
for bbox, texto, _ in res_x:
    pt1 = tuple(map(int, bbox[0]))
    pt2 = tuple(map(int, bbox[2]))
    cv2.rectangle(roi_x_vis, pt1, pt2, (0, 255, 0), 1)
    cv2.putText(
        roi_x_vis,
        texto,
        (pt1[0], max(10, pt1[1] - 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 0, 0),
        1,
    )

# Eje Y
roi_y_vis = roi_y.copy()
for bbox, texto, _ in res_y:
    pt1 = tuple(map(int, bbox[0]))
    pt2 = tuple(map(int, bbox[2]))
    cv2.rectangle(roi_y_vis, pt1, pt2, (0, 255, 0), 1)
    cv2.putText(
        roi_y_vis,
        texto,
        (pt1[0], max(10, pt1[1] - 2)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.4,
        (255, 0, 0),
        1,
    )

# --- VISUALIZACIÓN MULTIPANEL ---
fig = plt.figure(figsize=(14, 8))

# Panel 1: Imagen completa con las ROIs marcadas en rojo
img_completa = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)
cv2.rectangle(
    img_completa, (x1_roi_x, y1_roi_x), (x2_roi_x, y2_roi_x), (255, 0, 0), 2
)
cv2.rectangle(
    img_completa, (x1_roi_y, y1_roi_y), (x2_roi_y, y2_roi_y), (0, 0, 255), 2
)

ax1 = plt.subplot2grid((3, 2), (0, 0), colspan=2, rowspan=2)
ax1.imshow(img_completa)
ax1.set_title(
    f"Gráfico {analizado + 1} - Marcado de ROIs (Rojo: Eje X, Azul: Eje Y)"
)
ax1.axis("off")

# Panel 2: Recorte Zoom Eje X
ax2 = plt.subplot2grid((3, 2), (2, 0))
ax2.imshow(cv2.cvtColor(roi_x_vis, cv2.COLOR_BGR2RGB))
ax2.set_title("ROI Eje X (Detecciones OCR)")
ax2.axis("off")

# Panel 3: Recorte Zoom Eje Y
ax3 = plt.subplot2grid((3, 2), (2, 1))
ax3.imshow(cv2.cvtColor(roi_y_vis, cv2.COLOR_BGR2RGB))
ax3.set_title("ROI Eje Y (Detecciones OCR)")
ax3.axis("off")

plt.tight_layout()
plt.show()