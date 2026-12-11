import pickle
import cv2
import numpy as np
from scipy.spatial import KDTree

"""
Extracción de curvas de funcionamiento para el segundo lote de gráficos
utilizando exactamente el método directo del primer código (sin Lookahead 
ni restricciones adicionales).
"""

# 1. Cargar archivos desde la carpeta 'datos/'
print("Cargando archivos desde 'datos/'...")
with open("Bombas/Bell_and_Gossett/datos/graficos_limpios_2.pkl", "rb") as file:
    graficos_limpios = pickle.load(file)

with open(
    "Bombas/Bell_and_Gossett/datos/esquinas_graficos_2.pkl", "rb"
) as archivo:
    esquinas_de_graficos = pickle.load(archivo)

with open("Bombas/Bell_and_Gossett/datos/rodetes_graficos_2.pkl", "rb") as archivo:
    rodetes_graficos = pickle.load(archivo)

total_graficos = len(graficos_limpios)
todas_las_curvas = []

print(f"Procesando {total_graficos} gráficos en lote...\n")

# BUCLE GENERAL PARA RECORRER TODOS LOS GRÁFICOS
for analizado in range(total_graficos):
    anal = graficos_limpios[analizado]
    esq_anal = esquinas_de_graficos[analizado]
    rodetes_info = rodetes_graficos[analizado]["rodetes"]

    x, y, w, h = esq_anal["bbox"]

    # ==============================================================================
    # 2. FILTRO DE EXTRACCIÓN Y EXTRAÍBLE DE PÍXELES (RANGOS DEL CÓDIGO 1)
    # ==============================================================================
    puntos_negros = []
    anal_gris = cv2.cvtColor(anal, cv2.COLOR_BGR2GRAY)

    for i in range(len(anal_gris)):
        fila = anal_gris[i]
        for j in range(len(fila)):
            if i > y + 7 and i < y + h - 7:
                if j > x + 10 and j < x + w - 10:
                    if i > y and j < x + int(0.7 * w):
                        if fila[j] <= 57 and j > x + 0.08 * w:   # creo que con 56 sirve 
                            puntos_negros.append((j, i))
                        elif fila[j] <= 70 and j < x + 0.08 * w:
                            puntos_negros.append((j, i))
                    elif i > y + int(h * 0.15) and j > x + int(0.7 * w):
                        if fila[j] <= 57 and j > x + 0.08 * w:  # 56
                            puntos_negros.append((j, i))
                        elif fila[j] <= 70 and j < x + 0.08 * w:
                            puntos_negros.append((j, i))

    if len(puntos_negros) < 5:
        print(
            f"  ⚠️ Gráfico {analizado + 1}/{total_graficos}: Sin puntos suficientes."
        )
        todas_las_curvas.append({"indice": analizado, "curvas": []})
        continue

    pts_raw = np.array(puntos_negros)

    # ==============================================================================
    # 3. FILTRADO VECTORIAL DE RUIDO (KD-TREE DEL CÓDIGO 1)
    # ==============================================================================
    tree_raw = KDTree(pts_raw)
    vecinos_por_punto = tree_raw.query_ball_point(pts_raw, r=5)

    mascara_densidad = np.array([len(v) >= 4 for v in vecinos_por_punto])
    pts_limpios = pts_raw[mascara_densidad]

    if len(pts_limpios) < 10:
        print(
            f"  ⚠️ Gráfico {analizado + 1}/{total_graficos}: Nube de puntos vacía tras filtro."
        )
        todas_las_curvas.append({"indice": analizado, "curvas": []})
        continue

    tree = KDTree(pts_limpios)

    # ==============================================================================
    # 4. ENGANCHE DE INICIO USANDO LA POSICIÓN EN PIXELES DEL TEXTO
    # ==============================================================================
    semillas_curvas = []

    for r in rodetes_info:
        pos_texto = np.array([r["x_global"], r["y_global"]])
        distancia, idx_cercano = tree.query(pos_texto)
        pt_inicio = pts_limpios[idx_cercano]

        semillas_curvas.append(
            {"etiqueta": f"Rodete {r['texto']}", "punto_inicio": pt_inicio}
        )

    pos_npsh = np.array([x + int(w * 0.15), y + int(h * 0.91)])
    _, idx_npsh = tree.query(pos_npsh)
    semillas_curvas.append(
        {"etiqueta": "Curva NPSHr", "punto_inicio": pts_limpios[idx_npsh]}
    )

    # ==============================================================================
    # 5. ALGORITMO DE RASTREO POR MÍNIMO ERROR VERTICAL EN 2D (EXACTO CÓDIGO 1)
    # ==============================================================================
    curvas_reconstruidas = []

    for semilla in semillas_curvas:
        pt_actual = semilla["punto_inicio"]
        puntos_curva = [pt_actual]

        x_max = x + int(w * 0.92)
        huecos = 0

        while pt_actual[0] < x_max and huecos < 6:
            x_curr, y_curr = pt_actual

            # Predicción de dirección basada en los últimos 6 puntos
            if len(puntos_curva) >= 4:
                pts_previos = np.array(puntos_curva[-6:])
                poly = np.polyfit(pts_previos[:, 0], pts_previos[:, 1], deg=1)
                slope = poly[0]
            else:
                slope = 0.0  # Inercia horizontal inicial

            dx_forward = 3
            y_pred = y_curr + (slope * dx_forward)

            # Buscar puntos candidatos en el cono frontal (r=7)
            indices_candidatos = tree.query_ball_point(
                [x_curr + dx_forward, y_pred], r=7
            )

            candidatos_forward = [
                pts_limpios[idx]
                for idx in indices_candidatos
                if pts_limpios[idx][0] > x_curr
            ]

            if len(candidatos_forward) > 0:
                # Ordenar para seleccionar el candidato que minimiza la desviación vertical respecto a la proyección
                candidatos_forward.sort(
                    key=lambda p: abs(p[1] - (y_curr + slope * (p[0] - x_curr)))
                )
                pt_actual = candidatos_forward[0]
                puntos_curva.append(pt_actual)
                huecos = 0
            else:
                # Paso virtual para cruzar pequeñas interrupciones
                pt_actual = np.array([x_curr + dx_forward, int(y_pred)])
                huecos += 1

        if len(puntos_curva) > 15:

            # | Filtro cuma para pendiente siempre positiva|

                    
            curvas_reconstruidas.append(
                {
                    "etiqueta": semilla["etiqueta"],
                    "puntos": np.array(puntos_curva),
                }
            )

    todas_las_curvas.append(
        {"indice": analizado, "curvas": curvas_reconstruidas}
    )
    print(
        f"  ✓ Gráfico {analizado + 1}/{total_graficos}: {len(curvas_reconstruidas)} curvas extraídas."
    )

# 6. Guardar diccionario completo
archivo_salida = "Bombas/Bell_and_Gossett/datos/curvas_extraidas_2.pkl"
with open(archivo_salida, "wb") as f_out:
    pickle.dump(todas_las_curvas, f_out)

print(
    f"\n¡Proceso finalizado! Todas las curvas se guardaron en '{archivo_salida}'."
)