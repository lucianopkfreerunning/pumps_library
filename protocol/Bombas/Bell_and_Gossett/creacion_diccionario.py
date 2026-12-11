import pickle
import numpy as np

## ---------------- 8# ------------------ ##

# Es necesatia una buena estructura para poder acceder de buena manera a los datos
# es por ello que aquí se creará un diccionario que recopile todo el trabajo realiado

## Habría que hacerlo con todas las series que se presenten en el catálogo, en este caso son 2 pero en otros casos habría que cambiar
## El protocolo añadiendo un ocr que tambien lea la serie y la guarde de alguna manera.


def pixeles_a_magnitudes(puntos_px, x_ticks_px, q_vals, y_ticks_px, h_vals):
    """Convierte un arreglo de puntos [[x1, y1], [x2, y2], ...] en píxeles

    a un arreglo [[Q1, H1], [Q2, H2], ...] en unidades físicas reales.

    Parámetros:
    -----------
    puntos_px : array-like (N, 2)
        Puntos [x, y] extraídos de la curva.
    x_ticks_px : list / array
        Posiciones X en píxeles de las marcas del eje horizontal.
    q_vals : list / array
        Valores reales de Caudal Q en esas mismas marcas.
    y_ticks_px : list / array
        Posiciones Y en píxeles de las marcas del eje vertical.
    h_vals : list / array
        Valores reales de Altura H en esas mismas marcas.
    """
    pts = np.array(puntos_px, dtype=float)
    x_px = pts[:, 0]
    y_px = pts[:, 1]

    # 1. Mapeo X -> Caudal Q
    # Ordenar referencias por coordenada X creciente
    sort_x = np.argsort(x_ticks_px)
    x_ref = np.array(x_ticks_px)[sort_x]
    q_ref = np.array(q_vals)[sort_x]

    q_fisico = np.interp(x_px, x_ref, q_ref)

    # 2. Mapeo Y -> Altura H
    # Ordenar referencias por coordenada Y creciente (np.interp lo requiere)
    sort_y = np.argsort(y_ticks_px)
    y_ref = np.array(y_ticks_px)[sort_y]
    h_ref = np.array(h_vals)[sort_y]

    h_fisico = np.interp(y_px, y_ref, h_ref)

    return np.column_stack((q_fisico, h_fisico))

def limpiar_texto_ocr(texto: str) -> str:
    """Corrige errores comunes de lectura OCR en nombres de modelos y RPM."""
    if not texto:
        return ""
    texto = texto.upper().strip()
    # Reemplazar confusiones comunes de OCR
    texto = texto.replace("*", "X").replace("S", "5").replace("I", "1")
    return texto


def buscador_int(frase: str):
    aceptables = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "."]
    if frase == "Curva NPSHr":
        return "NPSHr"
    numero = "".join([c for c in frase if c in aceptables])
    return numero if numero else None


dict_Bell_and_Gossett = {}

# Carga de archivos
with open("Bombas/Bell_and_Gossett/datos/curvas_extraidas.pkl", "rb") as f:
    curvas = pickle.load(f)

with open("Bombas/Bell_and_Gossett/datos/cabeceras_graficos.pkl", "rb") as f_2:
    cabeceras = pickle.load(f_2)

with open("Bombas/Bell_and_Gossett/datos/ejes_graficos.pkl", "rb") as f_3:
    ejes = pickle.load(f_3)
largo_serie = len(curvas)

dict_e_80 = {}

for i in range(largo_serie):
    info_curva = curvas[i]
    info_cabecera = cabeceras[i]

    # Clean OCR text
    modelo_grafico = limpiar_texto_ocr(info_cabecera["textos"][0])
    rpm_grafico = limpiar_texto_ocr(info_cabecera["textos"][1])

    # Extraer curvas y rodetes
    dict_rpm = {}
    for j in info_curva["curvas"]:
        rodete = buscador_int(j["etiqueta"])
        if rodete:
            px_x = [t[0] for t in ejes[i]["eje_x"]]
            Q =  [t[1] for t in ejes[i]["eje_x"]]
            px_y = [t[0] for t in ejes[i]["eje_y"]]
            H = [t[1] for t in ejes[i]["eje_y"]]
            dict_rpm[rodete] = pixeles_a_magnitudes(j["puntos"], px_x, Q, px_y, H)

    # Si el modelo no existe en dict_e_80, se crea su propio diccionario interno
    if modelo_grafico not in dict_e_80:
        dict_e_80[modelo_grafico] = {}

    # Asignar RPM al modelo correspondiente
    dict_e_80[modelo_grafico][rpm_grafico] = dict_rpm


dict_Bell_and_Gossett["e-80"] = dict_e_80
# Ahora las claves estarán consolidadas y sin duplicados aparentes
print(dict_Bell_and_Gossett["e-80"]["3X3X9.5C"].keys())


## ---------------- otra serie, la e-1531 ------------- ##


# Carga de archivos
with open("Bombas/Bell_and_Gossett/datos/curvas_extraidas_2.pkl", "rb") as f:
    curvas = pickle.load(f)

with open("Bombas/Bell_and_Gossett/datos/cabeceras_graficos_2.pkl", "rb") as f_2:
    cabeceras = pickle.load(f_2)

with open("Bombas/Bell_and_Gossett/datos/ejes_graficos_2.pkl", "rb") as f_3:
    ejes = pickle.load(f_3)
largo_serie = len(curvas)

dict_e_1531 = {}

for i in range(largo_serie):
    info_curva = curvas[i]
    info_cabecera = cabeceras[i]

    # Clean OCR text
    modelo_grafico = limpiar_texto_ocr(info_cabecera["textos"][0])
    rpm_grafico = limpiar_texto_ocr(info_cabecera["textos"][1])

    # Extraer curvas y rodetes
    dict_rpm = {}
    for j in info_curva["curvas"]:
        rodete = buscador_int(j["etiqueta"])
        if rodete:
            px_x = [t[0] for t in ejes[i]["eje_x"]]
            Q =  [t[1] for t in ejes[i]["eje_x"]]
            px_y = [t[0] for t in ejes[i]["eje_y"]]
            H = [t[1] for t in ejes[i]["eje_y"]]
            dict_rpm[rodete] = pixeles_a_magnitudes(j["puntos"], px_x, Q, px_y, H)

    # Si el modelo no existe en dict_e_80, se crea su propio diccionario interno
    if modelo_grafico not in dict_e_1531:
        dict_e_1531[modelo_grafico] = {}

    # Asignar RPM al modelo correspondiente
    dict_e_1531[modelo_grafico][rpm_grafico] = dict_rpm

dict_Bell_and_Gossett["e-1531"] = dict_e_1531

print(dict_Bell_and_Gossett.keys())

# Ahora las claves estarán consolidadas y sin duplicados aparentes
#print(dict_Bell_and_Gossett["e-1531"]["3X3X9.5C"].keys())



## Se escribe el diccionario, si se actualiza con otra serie se debe volver a correr este 

with open("Bombas/Bell_and_Gossett/datos/diccionario_Bell_and_Gossett.pkl", "wb") as file:
    pickle.dump(dict_Bell_and_Gossett, file)




