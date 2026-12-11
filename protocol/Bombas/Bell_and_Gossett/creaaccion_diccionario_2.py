import pickle
import numpy as np


def pixeles_a_magnitudes(puntos_px, x_ticks_px, q_vals, y_ticks_px, h_vals):
    """Convierte un arreglo de puntos [[x1, y1], [x2, y2], ...] en píxeles

    a un arreglo [[Q1, H1], [Q2, H2], ...] en unidades físicas reales.
    """
    pts = np.array(puntos_px, dtype=float)
    x_px = pts[:, 0]
    y_px = pts[:, 1]

    # 1. Mapeo X -> Caudal Q
    sort_x = np.argsort(x_ticks_px)
    x_ref = np.array(x_ticks_px)[sort_x]
    q_ref = np.array(q_vals)[sort_x]
    q_fisico = np.interp(x_px, x_ref, q_ref)

    # 2. Mapeo Y -> Altura H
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
    texto = texto.replace("*", "X").replace("S", "5").replace("I", "1")
    return texto


def buscador_int(frase: str):
    aceptables = ["1", "2", "3", "4", "5", "6", "7", "8", "9", "."]
    if frase == "Curva NPSHr":
        return "NPSHr"
    numero = "".join([c for c in frase if c in aceptables])
    return numero if numero else None


def ajustar_polinomio(puntos_qh, grado=3):
    """Ajusta un polinomio de grado `grado` (por defecto 2 para curvas de bombas),

    calcula el error cuadrático medio (RMSE) y el coeficiente R^2.
    """
    pts = np.array(puntos_qh, dtype=float)
    Q = pts[:, 0]
    H = pts[:, 1]

    # Ajuste polinómico H = a*Q^n + b*Q^(n-1) + ... + c
    coeficientes = np.polyfit(Q, H, deg=grado)
    poly_func = np.poly1d(coeficientes)

    # Cálculo de residuos y métricas de error
    H_pred = poly_func(Q)
    residuos = H - H_pred
    mse = np.mean(residuos**2)
    rmse = np.sqrt(mse)

    # Coeficiente de determinación R^2
    ss_tot = np.sum((H - np.mean(H)) ** 2)
    ss_res = np.sum(residuos**2)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot != 0 else 1.0

    return {
        "coeficientes": coeficientes.tolist(),
        "grado": grado,
        "rmse": float(rmse),
        "r2": float(r2),
        "rango_Q": [float(np.min(Q)), float(np.max(Q))],
    }


dict_Bell_and_Gossett = {}

# ==============================================================================
# PROCESAMIENTO SERIE e-80
# ==============================================================================
with open("Bombas/Bell_and_Gossett/datos/curvas_extraidas.pkl", "rb") as f:
    curvas = pickle.load(f)

with open("Bombas/Bell_and_Gossett/datos/cabeceras_graficos.pkl", "rb") as f_2:
    cabeceras = pickle.load(f_2)

with open("Bombas/Bell_and_Gossett/datos/ejes_graficos.pkl", "rb") as f_3:
    ejes = pickle.load(f_3)

dict_e_80 = {}

for i in range(len(curvas)):
    info_curva = curvas[i]
    info_cabecera = cabeceras[i]

    modelo_grafico = limpiar_texto_ocr(info_cabecera["textos"][0])
    rpm_grafico = limpiar_texto_ocr(info_cabecera["textos"][1])

    dict_rpm = {}
    for j in info_curva["curvas"]:
        rodete = buscador_int(j["etiqueta"])
        if rodete:
            px_x = [t[0] for t in ejes[i]["eje_x"]]
            Q = [t[1] for t in ejes[i]["eje_x"]]
            px_y = [t[0] for t in ejes[i]["eje_y"]]
            H = [t[1] for t in ejes[i]["eje_y"]]

            puntos_qh = pixeles_a_magnitudes(j["puntos"], px_x, Q, px_y, H)
            dict_rodete = {}
            # Ajuste polinómico de 2do o 3er orden (Grado 2 recomendado para H-Q de bombas)
            grado_ajuste = 3 if rodete != "NPSHr" else 3
            dict_rodete["ajuste"] = ajustar_polinomio(puntos_qh, grado=grado_ajuste)
            dict_rodete["puntos"] = puntos_qh
            dict_rpm[rodete] = dict_rodete

    if modelo_grafico not in dict_e_80:
        dict_e_80[modelo_grafico] = {}

    dict_e_80[modelo_grafico][rpm_grafico] = dict_rpm

dict_Bell_and_Gossett["e-80"] = dict_e_80

# ==============================================================================
# PROCESAMIENTO SERIE e-1531
# ==============================================================================
with open("Bombas/Bell_and_Gossett/datos/curvas_extraidas_2.pkl", "rb") as f:
    curvas = pickle.load(f)

with open("Bombas/Bell_and_Gossett/datos/cabeceras_graficos_2.pkl", "rb") as f_2:
    cabeceras = pickle.load(f_2)

with open("Bombas/Bell_and_Gossett/datos/ejes_graficos_2.pkl", "rb") as f_3:
    ejes = pickle.load(f_3)

dict_e_1531 = {}

for i in range(len(curvas)):
    info_curva = curvas[i]
    info_cabecera = cabeceras[i]

    modelo_grafico = limpiar_texto_ocr(info_cabecera["textos"][0])
    rpm_grafico = limpiar_texto_ocr(info_cabecera["textos"][1])

    dict_rpm = {}
    for j in info_curva["curvas"]:
        rodete = buscador_int(j["etiqueta"])
        if rodete:
            px_x = [t[0] for t in ejes[i]["eje_x"]]
            Q = [t[1] for t in ejes[i]["eje_x"]]
            px_y = [t[0] for t in ejes[i]["eje_y"]]
            H = [t[1] for t in ejes[i]["eje_y"]]

            puntos_qh = pixeles_a_magnitudes(j["puntos"], px_x, Q, px_y, H)
            dict_rodete = {}
            grado_ajuste = 3 if rodete != "NPSHr" else 3
            dict_rodete["ajuste"] = ajustar_polinomio(puntos_qh, grado=grado_ajuste)
            dict_rodete["puntos"] = puntos_qh
            dict_rpm[rodete] = dict_rodete

    if modelo_grafico not in dict_e_1531:
        dict_e_1531[modelo_grafico] = {}

    dict_e_1531[modelo_grafico][rpm_grafico] = dict_rpm

dict_Bell_and_Gossett["e-1531"] = dict_e_1531

# Guardar el diccionario estandarizado
with open(
    "Bombas/Bell_and_Gossett/datos/diccionario_Bell_and_Gossett.pkl", "wb"
) as file:
    pickle.dump(dict_Bell_and_Gossett, file)

print(
    "¡Diccionario guardado exitosamente con ajustes polinómicos y métricas de error!"
)