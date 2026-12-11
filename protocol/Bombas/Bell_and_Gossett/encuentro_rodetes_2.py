

## -----------------------      4#      -------------------- ##



"""En este archivo se buscarán los números de los rodetes a lo largo de las curvas para así saber cuantas líneas hay"""




import pickle
import re
import cv2
import easyocr
import numpy as np

# 1. Cargar las imágenes originales y el archivo de esquinas/rectángulos
with open("Bombas/Bell_and_Gossett/datos/graficos_codificados_2.pkl", "rb") as f:
    graficos_originales = pickle.load(f)

with open("Bombas/Bell_and_Gossett/datos/esquinas_graficos_2.pkl", "rb") as f:
    esquinas = pickle.load(f)

# 2. Inicializar EasyOCR (una sola vez para toda la iteración)
print("Cargando modelo EasyOCR...")
reader = easyocr.Reader(["en"], gpu=False)

patron_rodete = re.compile(r'^\d+(\.\d+)?["\']?$')
todos_los_rodetes = []

print(
    f"Procesando ROI en {len(graficos_originales)} imágenes para detectar rodetes..."
)

# 3. Recorrer cada gráfico de la lista
for idx, imagen_bgr in enumerate(graficos_originales):
    eq = esquinas[idx]
    x, y, w, h = eq["bbox"][0], eq["bbox"][1], eq["bbox"][2], eq["bbox"][3]

    # Delimitación del ROI manteniendo tus porcentajes exactos
    x1_roi = x
    x2_roi = x + int(w * 0.1)
    y1_roi = y + int(0.02 * h)
    y2_roi = y + int(h * 0.8)

    roi = imagen_bgr[y1_roi:y2_roi, x1_roi:x2_roi]

    # Lectura OCR restringida (se incluye el asterisco '*')
    resultados = reader.readtext(
        roi,
        allowlist='0123456789."\'*',
        mag_ratio=2.0,
        text_threshold=0.20,
        low_text=0.20,
    )

    rodetes_imagen = []

    for bbox, texto, confianza in resultados:
        # Remoción activa de asterisco y espacios innecesarios
        texto_limpio = texto.replace("*", "").strip()

        if patron_rodete.match(texto_limpio) and confianza > 0.15:
            ys_roi = [pt[1] for pt in bbox]
            xs_roi = [pt[0] for pt in bbox]

            # Conversión a coordenadas globales de la imagen completa
            y_global = y1_roi + int(np.mean(ys_roi))
            x_global = x1_roi + int(np.mean(xs_roi))

            rodetes_imagen.append(
                {
                    "texto": texto_limpio,
                    "confianza": confianza,
                    "x_global": x_global,
                    "y_global": y_global,
                    "bbox_global": [
                        (x1_roi + int(pt[0]), y1_roi + int(pt[1]))
                        for pt in bbox
                    ],
                }
            )

    # Ordenar rodetes de arriba a abajo por su posición Y global
    rodetes_imagen.sort(key=lambda r: r["y_global"])

    # Guardar estructurado por gráfico
    registro_grafico = {
        "indice": idx,
        "cantidad_rodetes": len(rodetes_imagen),
        "rodetes": rodetes_imagen,
        "roi_usado": (x1_roi, y1_roi, x2_roi, y2_roi),
    }

    todos_los_rodetes.append(registro_grafico)

    lista_textos = ", ".join([r["texto"] for r in rodetes_imagen])
    print(
        f"  ✓ Imagen {idx + 1}/{len(graficos_originales)}: {len(rodetes_imagen)} rodetes -> [{lista_textos}]"
    )

# 4. Exportar el resultado general a .pkl
archivo_salida = "Bombas/Bell_and_Gossett/datos/rodetes_graficos_2.pkl"
with open(archivo_salida, "wb") as f_out:
    pickle.dump(todos_los_rodetes, f_out)

print(
    f"\n¡Proceso finalizado! Se guardó la información de rodetes de las {len(todos_los_rodetes)} imágenes en '{archivo_salida}'."
)