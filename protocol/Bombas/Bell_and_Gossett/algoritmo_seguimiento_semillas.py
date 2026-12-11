import pickle
import cv2
import numpy as np
from scipy.spatial import KDTree
import matplotlib.pyplot as plt

"""Aquí se extrajeron y escribieron los puntos de las curvas de funcionamiento"""

## ---------------------- 6# ------------------------- ##

# 1. Cargar archivos desde la carpeta 'datos/'
print("Cargando archivos desde 'datos/'...")
with open("Bombas/Bell_and_Gossett/datos/graficos_limpios.pkl", "rb") as file:
    graficos_limpios = pickle.load(file)

with open("Bombas/Bell_and_Gossett/datos/esquinas_graficos.pkl", "rb") as archivo:
    esquinas_de_graficos = pickle.load(archivo)

with open("Bombas/Bell_and_Gossett/datos/rodetes_graficos.pkl", "rb") as archivo:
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
    # 2. Tu filtro de extracción original (REPLICADO 100% EXACTO)
    # ==============================================================================
    puntos_negros = []
    anal_gris = cv2.cvtColor(anal, cv2.COLOR_BGR2GRAY)

    for i in range(len(anal_gris)):
        fila = anal_gris[i]
        for j in range(len(fila)):
            if i > y + 7 and i < y + h - 7:
                if j > x + 10 and j < x + w - 10:
                    if i > y and j < x + int(0.7 * w):
                        if fila[j] <= 34:  # ---- 33 es el más negro
                            puntos_negros.append((j, i))
                    if i > y + int(h * 0.15) and j > x + int(0.7 * w):
                        if fila[j] <= 34:  # ----- 33 es el más negro
                            puntos_negros.append((j, i))

    if len(puntos_negros) < 5:
        print(f"  ⚠️ Gráfico {analizado + 1}/{total_graficos}: Sin puntos suficientes.")
        todas_las_curvas.append({"indice": analizado, "curvas": []})
        continue

    # Convertir la lista a un arreglo de NumPy (N, 2)
    pts_raw = np.array(puntos_negros)  # [ [x0, y0], [x1, y1], ... ]

    # ==============================================================================
    # 3. FILTRADO VECTORIAL DE RUIDO (KD-TREE DE PROXIMIDAD EN 2D - 100% EXACTO)
    # ==============================================================================
    tree_raw = KDTree(pts_raw)
    vecinos_por_punto = tree_raw.query_ball_point(pts_raw, r=5)

    mascara_densidad = np.array([len(v) >= 4 for v in vecinos_por_punto])
    pts_limpios = pts_raw[mascara_densidad]

    if len(pts_limpios) < 10:
        print(f"  ⚠️ Gráfico {analizado + 1}/{total_graficos}: Nube de puntos vacía tras filtro.")
        todas_las_curvas.append({"indice": analizado, "curvas": []})
        continue

    tree = KDTree(pts_limpios)

    # ==============================================================================
    # 4. ENGANCHE DE INICIO USANDO LA POSICIÓN EN PIXELES DEL TEXTO (100% EXACTO)
    # ==============================================================================
    semillas_curvas = []

    for r in rodetes_info:
        pos_texto = np.array([r["x_global"], r["y_global"]])
        distancia, idx_cercano = tree.query(pos_texto)
        pt_inicio = pts_limpios[idx_cercano]

        semillas_curvas.append(
            {"etiqueta": f"Rodete {r['texto']}", "punto_inicio": pt_inicio}
        )

    # Añadir semilla estimada para la curva inferior NPSHr
    pos_npsh = np.array([x + int(w * 0.15), y + int(h * 0.91)])
    _, idx_npsh = tree.query(pos_npsh)
    semillas_curvas.append(
        {"etiqueta": "Curva NPSHr", "punto_inicio": pts_limpios[idx_npsh]}
    )

    # ==============================================================================
    # 5. ALGORITMO DE RASTREO POR CONEXIÓN DE PUNTOS VECINOS EN 2D (100% EXACTO)
    # ==============================================================================
    curvas_reconstruidas = []

    for semilla in semillas_curvas:
        pt_actual = semilla["punto_inicio"]
        puntos_curva = [pt_actual]

        x_max = x + int(w * 0.92)
        huecos = 0

        while pt_actual[0] < x_max and huecos < 6:
            x_curr, y_curr = pt_actual

            # Predicción de dirección basada en los últimos puntos de la curva
            if len(puntos_curva) >= 4:
                pts_previos = np.array(puntos_curva[-6:])
                poly = np.polyfit(pts_previos[:, 0], pts_previos[:, 1], deg=1)
                slope = poly[0]
            else:
                slope = 0.0  # Inercia horizontal al inicio

            # Definir ventana vectorial hacia adelante (+X)
            dx_forward = 3  # Avance en X
            y_pred = y_curr + (slope * dx_forward)

            # Buscar puntos en la nube que estén en el cono frontal
            indices_candidatos = tree.query_ball_point(
                [x_curr + dx_forward, y_pred], r=7
            )

            candidatos_forward = [
                pts_limpios[idx]
                for idx in indices_candidatos
                if pts_limpios[idx][0] > x_curr
            ]

            if len(candidatos_forward) > 0:
                # Seleccionar candidato que minimice error vertical
                candidatos_forward.sort(
                    key=lambda p: abs(p[1] - (y_curr + slope * (p[0] - x_curr)))
                )
                pt_actual = candidatos_forward[0]
                puntos_curva.append(pt_actual)
                huecos = 0
            else:
                # Avanzar virtualmente un paso si hay una pequeña interrupción
                pt_actual = np.array([x_curr + dx_forward, int(y_pred)])
                huecos += 1

        if len(puntos_curva) > 15:
            if analizado == 11:
                plt.plot([i[0] for i in puntos_curva], [i[1] for i in puntos_curva])
                plt.title(semilla["etiqueta"])
                plt.show()
            curvas_reconstruidas.append(
                {
                    "etiqueta": semilla["etiqueta"],
                    "puntos": np.array(puntos_curva),
                }
            )

    todas_las_curvas.append({"indice": analizado, "curvas": curvas_reconstruidas})
    print(f"  ✓ Gráfico {analizado + 1}/{total_graficos}: {len(curvas_reconstruidas)} curvas extraídas.")

# 6. Guardar diccionario completo
archivo_salida = "Bombas/Bell_and_Gossett/datos/curvas_extraidas.pkl"
with open(archivo_salida, "wb") as f_out:
    pickle.dump(todas_las_curvas, f_out)

print(f"\n¡Proceso finalizado! Todas las curvas se guardaron en '{archivo_salida}'.")