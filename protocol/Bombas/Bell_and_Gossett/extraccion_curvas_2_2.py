import pickle
import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import KDTree

"""
Extracción de curvas de funcionamiento utilizando exclusivamente 
el algoritmo de toma de decisiones con visión futura (Lookahead).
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


# ==============================================================================
# FUNCIÓN DE TOMA DE DECISIONES CON VISIÓN FUTURA (LOOKAHEAD PURO)
# ==============================================================================
def evaluar_lookahead(cand, historia, tree, pts_limpios, x_max, steps=12, dx_fw=3):
    """Simula 'steps' pasos hacia adelante para un candidato y retorna

    la coordenada X máxima que alcanzaría dicho camino.
    """
    curr = cand
    path_sim = list(historia) + [curr]
    gap = 0

    for _ in range(steps):
        if curr[0] >= x_max or gap >= 4:
            break

        # Inercia de trayectoria basada en los últimos puntos
        if len(path_sim) >= 4:
            pts_p = np.array(path_sim[-5:])
            poly = np.polyfit(pts_p[:, 0], pts_p[:, 1], deg=1)
            slope = poly[0]
        else:
            slope = 0.0

        y_pred = curr[1] + (slope * dx_fw)
        indices = tree.query_ball_point([curr[0] + dx_fw, y_pred], r=8)

        # Buscar cualquier candidato que esté hacia adelante en X
        cands = [
            pts_limpios[idx]
            for idx in indices
            if pts_limpios[idx][0] > curr[0]
        ]

        if len(cands) > 0:
            cands.sort(
                key=lambda p: abs(p[1] - (curr[1] + slope * (p[0] - curr[0])))
            )
            curr = cands[0]
            path_sim.append(curr)
            gap = 0
        else:
            curr = np.array([curr[0] + dx_fw, int(y_pred)])
            gap += 1

    return curr[0]  # Retorna la máxima coordenada X alcanzada en la simulación


print(f"Procesando {total_graficos} gráficos en lote...\n")

# BUCLE GENERAL PARA RECORRER TODOS LOS GRÁFICOS
for analizado in range(total_graficos):
    anal = graficos_limpios[analizado]
    esq_anal = esquinas_de_graficos[analizado]
    rodetes_info = rodetes_graficos[analizado]["rodetes"]

    x, y, w, h = esq_anal["bbox"]

    # ==============================================================================
    # 2. Filtro de extracción original
    # ==============================================================================
    puntos_negros = []
    anal_gris = cv2.cvtColor(anal, cv2.COLOR_BGR2GRAY)

    for i in range(len(anal_gris)):
        fila = anal_gris[i]
        for j in range(len(fila)):
            if i > y + 7 and i < y + h - 7:
                if j > x + 10 and j < x + w - 10:
                    if i > y and j < x + int(0.7 * w):
                        if fila[j] <=60 and j > x + 0.3*w:
                            puntos_negros.append((j, i))
                        elif fila[j] <=70 and j < x + 0.3*w:
                            puntos_negros.append((j, i))
                    if i > y + int(h * 0.15) and j > x + int(0.7 * w):
                        if fila[j] <=60 and j > x + 0.3*w:
                            puntos_negros.append((j, i))
                        elif fila[j] <=70 and j < x + 0.3*w:
                            puntos_negros.append((j, i))

    if len(puntos_negros) < 5:
        print(
            f"  ⚠️ Gráfico {analizado + 1}/{total_graficos}: Sin puntos suficientes."
        )
        todas_las_curvas.append({"indice": analizado, "curvas": []})
        continue

    pts_raw = np.array(puntos_negros)

    # ==============================================================================
    # 3. FILTRADO VECTORIAL DE RUIDO (KD-TREE)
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
    # 5. RASTREO BASADO EXCLUSIVAMENTE EN DECISIONES LOOKAHEAD
    # ==============================================================================
    curvas_reconstruidas = []

    for semilla in semillas_curvas:
        pt_actual = semilla["punto_inicio"]
        puntos_curva = [pt_actual]

        x_max = x + int(w * 0.92)
        huecos = 0

        while pt_actual[0] < x_max and huecos < 8:
            x_curr, y_curr = pt_actual

            # Tendencia previa
            if len(puntos_curva) >= 4:
                pts_previos = np.array(puntos_curva[-6:])
                poly = np.polyfit(pts_previos[:, 0], pts_previos[:, 1], deg=1)
                slope = poly[0]
            else:
                slope = 0.0

            dx_forward = 3
            y_pred = y_curr + (slope * dx_forward)

            # Buscar puntos candidatos hacia adelante
            indices_candidatos = tree.query_ball_point(
                [x_curr + dx_forward, y_pred], r=8
            )

            candidatos_forward = [
                pts_limpios[idx]
                for idx in indices_candidatos
                if pts_limpios[idx][0] > x_curr
            ]

            # Evaluador de decisiones según el número de candidatos
            if len(candidatos_forward) == 1:
                pt_actual = candidatos_forward[0]
                puntos_curva.append(pt_actual)
                huecos = 0

            elif len(candidatos_forward) > 1:
                # Decidir tomando el candidato que alcance mayor avance X a futuro
                mejor_cand = max(
                    candidatos_forward,
                    key=lambda c: evaluar_lookahead(
                        c,
                        puntos_curva,
                        tree,
                        pts_limpios,
                        x_max,
                        steps=12,
                        dx_fw=dx_forward,
                    ),
                )
                pt_actual = mejor_cand
                puntos_curva.append(pt_actual)
                huecos = 0

            else:
                # Paso virtual para continuar si hay un pequeño hueco
                pt_actual = np.array([x_curr + dx_forward, int(y_pred)])
                huecos += 1

        if len(puntos_curva) > 15:
            if analizado == 16:
                plt.plot(
                    [i[0] for i in puntos_curva], [i[1] for i in puntos_curva]
                )
                plt.title(f"{semilla['etiqueta']} (Lookahead Puro)")
                plt.gca().invert_yaxis()
                plt.show()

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