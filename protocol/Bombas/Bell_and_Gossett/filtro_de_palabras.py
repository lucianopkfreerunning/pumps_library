import pickle
import cv2
import easyocr
import matplotlib.pyplot as plt
import numpy as np


## -------------------- 2# ----------------------- ##
"""En este código se limpia las imágenes de texto y números y se guardan en el archivo graficos_limpios.pkl"""

# 1. Cargar la lista de matrices NumPy directamente [img1, img2, ...]
with open("Bombas/Bell_and_Gossett/datos/graficos_codificados.pkl", "rb") as f:
    graficos = pickle.load(f)

# 2. Inicializar EasyOCR
print("Cargando modelo EasyOCR...")
reader = easyocr.Reader(["en"], gpu=False)

graficos_limpios = []

print(
    f"Limpiando textos y números en {len(graficos)} imágenes (Preservando curvas de rodetes)..."
)

for idx, imagen_bgr in enumerate(graficos):
    imagen_limpia = imagen_bgr.copy()
    alto, ancho = imagen_bgr.shape[:2]

    # --- A) CREAR MÁSCARA DE PROTECCIÓN DE CURVAS Y EJES ---
    gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY)
    # Binarizar píxeles oscuros (curvas, líneas y texto)
    _, binaria = cv2.threshold(gris, 140, 255, cv2.THRESH_BINARY_INV)

    # Identificar componentes conectados en la imagen completa
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binaria)
    mascara_proteccion = np.zeros((alto, ancho), dtype=np.uint8)

    for i in range(1, num_labels):
        w = stats[i, cv2.CC_STAT_WIDTH]
        h = stats[i, cv2.CC_STAT_HEIGHT]
        area = stats[i, cv2.CC_STAT_AREA]

        # Las curvas de los rodetes son trazos largos (ancho o alto > 50px o área > 280px)
        if w > 50 or h > 50 or area > 280:
            mascara_proteccion[labels == i] = 255

    # --- B) DETECCIÓN DE TEXTO CON EASYOCR ---
    resultados = reader.readtext(
        imagen_bgr,
        mag_ratio=2.0,
        text_threshold=0.25,
        low_text=0.25,
    )

    # --- C) BORRADO ULTRA-FINO DE CARACTERES ---
    for bbox, texto, confianza in resultados:
        if confianza > 0.15:
            xs = [pt[0] for pt in bbox]
            ys = [pt[1] for pt in bbox]

            # Ajuste apretado (sin paddings/márgenes excesivos que invadan las curvas)
            x_min, x_max = int(min(xs)), int(max(xs))
            y_min, y_max = int(min(ys)), int(max(ys))

            x1, y1 = max(0, x_min), max(0, y_min)
            x2, y2 = min(ancho, x_max + 1), min(alto, y_max + 1)

            if x2 <= x1 or y2 <= y1:
                continue

            roi = imagen_limpia[y1:y2, x1:x2]
            roi_prot = mascara_proteccion[y1:y2, x1:x2]

            if roi.size == 0:
                continue

            # Identificar caracteres oscuros dentro del cuadro de texto
            roi_gris = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            mascara_texto = (roi_gris < 150).astype(np.uint8)

            # REGLE DE BORRADO SEGURO:
            # Borrar SOLO si es texto (mascara_texto == 1) Y NO es parte de una curva protegida (roi_prot == 0)
            mascara_borrado = (mascara_texto == 1) & (roi_prot == 0)

            # Pintar de blanco de forma quirúrgica
            roi[mascara_borrado] = [255, 255, 255]
    
    graficos_limpios.append(imagen_limpia)
    print(f"  ✓ Imagen {idx + 1}/{len(graficos)} procesada.")

# 3. Mostrar vista previa de la primera imagen limpiada
print("\nDesplegando vista previa del gráfico limpiado...")
primera_imagen_rgb = cv2.cvtColor(graficos_limpios[0], cv2.COLOR_BGR2RGB)

plt.figure(figsize=(9, 9))
plt.imshow(primera_imagen_rgb)
plt.title("Imagen 1 Limpia (Curvas de Rodetes Preservadas)")
plt.axis("off")
plt.show()

# 4. Guardar las imágenes actualizadas en el archivo .pkl
archivo_salida = "Bombas/Bell_and_Gossett/datos/graficos_limpios.pkl"
with open(archivo_salida, "wb") as f_out:
    pickle.dump(graficos_limpios, f_out)

print(
    f"\n¡Proceso finalizado! Se guardaron {len(graficos_limpios)} imágenes en '{archivo_salida}'."
)