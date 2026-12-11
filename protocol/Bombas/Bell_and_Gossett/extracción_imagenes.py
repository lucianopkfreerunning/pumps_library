import pickle
import cv2
import pymupdf as fitz  # PyMuPDF
import numpy as np
import matplotlib.pyplot as plt


##----------------  1# ------------------##
"""En este documento se extrajeron las imágenes y se guardaron en el archivo graficos_codificados.pkl para su posterior uso"""

pdf_path = "Pump_20Curves_20-_20Penoncello-1-1.pdf"
output_pkl = "graficos_codificados.pkl"


 # Tutorial
# leo el pdf con pymupdf

doc = fitz.open(pdf_path)
graficos_extraidos = []

# aviso donde estan las cosas que quiero
inicio = 4
final = 32

# le saco las imágenes a la página que quiero
imagen_pag = doc[inicio].get_images(full = True)

# extraigo el id de la página que quiero (114, 0, 988, 708, 8, 'Indexed', '', 'Im114', 'FlateDecode', 0)
x_ref = imagen_pag[0][0]
# la extraigo desde los datos del documento
imagen_base = doc.extract_image(x_ref)
# Saco los bytes desde los datos extraidos del documento 
imagen_en_bytes = imagen_base["image"]
# Se convierte a imágen de open cv
cvimage = np.frombuffer(imagen_en_bytes, np.uint8)
# convierte la imagen a BGR
imagen_bgr = cv2.imdecode(cvimage, cv2.IMREAD_COLOR)
# La convierte en BGR
imagen_rgb = cv2.cvtColor(imagen_bgr, cv2.COLOR_BGR2RGB)

# Se visualiza
#plt.figure(figsize=(8, 8))
#plt.imshow(imagen_rgb)
#plt.axis("off")
#plt.show()

#   Intento sacar las imagenes y unirlas todas para luego guardarlas #

# Se identificó que las imagenes estan partiddas en 7

# Este for recorre todas las paginas indicadas
for i in range(inicio, final):
    # se obtienen las imagenes en la pagina
    page = doc[i]
    pg_images = doc[i].get_images(full = True)
    # Se filtra si hay 1 gráfico o 2
    # Si hay solo 1 gráfico
    largo_pg_img = len(pg_images)
    if largo_pg_img == 7:
        # Se recorren todas las imagenes y se les saca su xref
        xref_todos = [pg_images[l][0] for l in range(largo_pg_img)]
        # se crea un canvas 
        canvas = fitz.Rect()
        # se usan los xref para extraer las imagenes y unirlas con |
        for xref in xref_todos:
            # se les sacan las posiciones
            rects = page.get_image_rects(xref)
            # se usan las posiciones
            for r in rects:
                # si esta vacío el primero da la posición completa
                if canvas.is_empty:
                    canvas = r
                # si ya hay uno se va expandiendo el lienzo
                else:
                    canvas = canvas | r
        pix = page.get_pixmap(clip = canvas, dpi = 300)
        graficos_extraidos.append(pix)

    # si hay dos imagemnes
    elif largo_pg_img == 14:
        # Se hace un recorrido para tomar las 2 imagenes
        for j in range(2):
            # Se toma la primero luego la segunda
            utile_images = pg_images[7*j:7*(j + 1)]
            # Se repite lo de arriba
            xref_todos = [pg_images[l][0] for l in range(7*j, 7*(j + 1))]
            canvas = fitz.Rect()
            for xref in xref_todos:
                rects = page.get_image_rects(xref)
                for r in rects:
                    if canvas.is_empty:
                        canvas = r
                    else:
                        canvas = canvas | r
            pix = page.get_pixmap(clip = canvas, dpi = 300)
            graficos_extraidos.append(pix)

# -------- Revisión con gemini ----------- # 

# Esta función convierte los pix a arrays 
def pixmap_a_cv2(pix):
    """Convierte un objeto fitz.Pixmap a una matriz NumPy en formato BGR (OpenCV)."""
    # 1. Decodificar bytes y dar forma (alto, ancho, canales)
    img_np = np.frombuffer(pix.samples, dtype=np.uint8).reshape(
        pix.height, pix.width, pix.n
    )

    return img_np

# Para poder ver las imagenes se necesitará de convertir a cv2 mediante cv2.cvtColor(image, cv2.COLOR_RGB)

# Se convierten a array para guardarlos

graficos_extraidos_array = [pixmap_a_cv2(i) for i in graficos_extraidos]

# Se guardan los gráficos sin nada


with open("Bombas/Bell_and_Gossett/datos/graficos_codificados.pkl", "wb") as f:
    pickle.dump(graficos_extraidos_array, f)

