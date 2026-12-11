#import pickle
#import matplotlib.pyplot as plt

### ----------------------------- 3# ------------------------------------ ###






"""En este archivo se usan los gráficos limpios para poder encontrar el marco de los gráficos"""
################## ----------------------------- ###########################


#Se guardaorn las posiciones de las esquinas de lso gráficos en una lista de diccionarios con la siguiente estructura.

#esquinas = {
#        "indice": idx,
#        "bbox": (x, y, w, h),  # (X_inicio, Y_inicio, Ancho, Alto)
#        "superior_izquierda": (x, y),
#        "superior_derecha": (x + w, y),
#        "inferior_izquierda": (x, y + h),
#        "inferior_derecha": (x + w, y + h),
#        "ancho": w,
#        "alto": h,
#    }

#Los demás archivos tienen los gráficos en orden en una lista, así que los puntos de del primer diccionario
#le corresponderá al primer gráfico. 


################# --------------------------------- #####################

#with open("graficos_limpios.pkl", "rb") as f:
#    graficos = pickle.load(f)

#img = graficos[50]

#plt.figure(figsize=(9, 9))
#plt.imshow(img)
#plt.title("Imagen 1 Limpia")
#plt.axis("off")
#plt.show()

## ---- Uso de gemini para encontrar los rectángulos ----------------- ##
## ----  Revisión de funcionamiento ------------------------------ ##

#import pickle
#import cv2
#import matplotlib.pyplot as plt
#import numpy as np

# 1. Cargar gráficos limpios
#with open("graficos_limpios.pkl", "rb") as f:
#    graficos_limpios = pickle.load(f)

# Seleccionamos únicamente la primera imagen para la prueba
#imagen_bgr = graficos_limpios[20].copy()

# La imagen BGR tiene información sobre si misma
#alto, ancho = imagen_bgr.shape[:2]

# 2. Escala de grises y binarización inversa (líneas oscuras = 255)
#gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY)
#_, binaria = cv2.threshold(gris, 180, 255, cv2.THRESH_BINARY_INV)

# 3. Extracción de líneas continuas largas (mínimo 20% del ancho/alto)
#largo_h = ancho // 5
#largo_v = alto // 5

#kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (largo_h, 1))
#kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, largo_v))

# Aislar líneas puramente horizontales y verticales
#lineas_h = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel_h)
#lineas_v = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel_v)

# cv2 Tiene la capacidad de encontrar morfologías simples como líneas rectas

# Unir ambas máscaras para reconstruir la retícula
#marco_cuadracula = cv2.add(lineas_h, lineas_v)

# 4. Encontrar contornos externos y seleccionar el marco principal (mayor área)
#contornos, _ = cv2.findContours(
#    marco_cuadracula, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
#)

#if not contornos:
#    raise ValueError(
#        "No se pudo detectar la estructura de la cuadrícula en la imagen."
#    )

#contorno_principal = max(contornos, key=cv2.contourArea)
#x, y, w, h = cv2.boundingRect(contorno_principal)

# 5. Definir coordenadas de las 4 esquinas (X, Y)
#esquinas = {
#    "superior_izquierda": (x, y),
#    "superior_derecha": (x + w, y),
#    "inferior_izquierda": (x, y + h),
#    "inferior_derecha": (x + w, y + h),
#    "bbox": (x, y, w, h),
#}

#print("✓ Esquinas detectadas en el primer gráfico:")
#print(f"   • Superior Izquierda : {esquinas['superior_izquierda']}")
#print(f"   • Superior Derecha   : {esquinas['superior_derecha']}")
#print(f"   • Inferior Izquierda : {esquinas['inferior_izquierda']}")
#print(f"   • Inferior Derecha   : {esquinas['inferior_derecha']}")
#print(f"   • Ancho total (w)    : {w} px")
#print(f"   • Alto total (h)     : {h} px")

# 6. Visualización de verificación
#imagen_vis = imagen_bgr.copy()

# Dibujar rectángulo en rojo
#cv2.rectangle(imagen_vis, (x, y), (x + w, y + h), (0, 0, 255), 3)

# Dibujar los puntos de las esquinas en verde
#puntos = [
#    esquinas["superior_izquierda"],
#    esquinas["superior_derecha"],
#    esquinas["inferior_izquierda"],
#    esquinas["inferior_derecha"],
#]

#for pt in puntos:
#    cv2.circle(imagen_vis, pt, 8, (0, 255, 0), -1)

#plt.figure(figsize=(9, 9))
#plt.imshow(cv2.cvtColor(imagen_vis, cv2.COLOR_BGR2RGB))
#plt.title(
#    f"Detección del Marco Exterior (Gráfico 1)\nOrigen de coordenadas (0,0): {esquinas['inferior_izquierda']}"
#)
#plt.axis("off")
#plt.show()

##  ------------ Generalización para todos --------------- ##



import pickle
import cv2
import numpy as np

# 1. Cargar la lista completa de gráficos limpios
with open("Bombas/Bell_and_Gossett/datos/graficos_limpios_2.pkl", "rb") as f:
    graficos_limpios = pickle.load(f)

esquinas_todas = []

print(
    f"Procesando {len(graficos_limpios)} imágenes para extraer rectángulos y esquinas..."
)

for idx, imagen_bgr in enumerate(graficos_limpios):
    alto, ancho = imagen_bgr.shape[:2]

    # 2. Escala de grises y binarización
    gris = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2GRAY)
    _, binaria = cv2.threshold(gris, 180, 255, cv2.THRESH_BINARY_INV)

    # 3. Extracción morfológica de líneas continuas (mínimo 20% del ancho/alto)
    largo_h = ancho // 5
    largo_v = alto // 5

    kernel_h = cv2.getStructuringElement(cv2.MORPH_RECT, (largo_h, 1))
    kernel_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, largo_v))

    lineas_h = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel_h)
    lineas_v = cv2.morphologyEx(binaria, cv2.MORPH_OPEN, kernel_v)

    marco_cuadracula = cv2.add(lineas_h, lineas_v)

    # 4. Encontrar contorno exterior de mayor área
    contornos, _ = cv2.findContours(
        marco_cuadracula, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if contornos:
        contorno_principal = max(contornos, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(contorno_principal)
    else:
        # Respaldo de seguridad en caso de fallo de detección
        x, y, w, h = 0, 0, ancho, alto

    # 5. Estructurar coordenadas de las 4 esquinas
    esquinas = {
        "indice": idx,
        "bbox": (x, y, w, h),  # (X_inicio, Y_inicio, Ancho, Alto)
        "superior_izquierda": (x, y),
        "superior_derecha": (x + w, y),
        "inferior_izquierda": (x, y + h),
        "inferior_derecha": (x + w, y + h),
        "ancho": w,
        "alto": h,
    }

    esquinas_todas.append(esquinas)
    print(
        f"  ✓ Imagen {idx + 1}/{len(graficos_limpios)}: Rectángulo {w}x{h} px en (X:{x}, Y:{y})"
    )

# 6. Guardar el resultado general en .pkl
archivo_salida = "Bombas/Bell_and_Gossett/datos/esquinas_graficos_2.pkl"
with open(archivo_salida, "wb") as f_out:
    pickle.dump(esquinas_todas, f_out)

print(
    f"\n¡Proceso finalizado! Se guardaron las coordenadas de las {len(esquinas_todas)} imágenes en '{archivo_salida}'."
)