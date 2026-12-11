import pickle
import cv2
import numpy as np
from scipy.spatial import KDTree

"""
Extracción automatizada de curvas de funcionamiento para el lote completo de gráficos.
Incluye localización de semillas por debajo de etiquetas OCR (+Y), ordenamiento topológico
y sustracción de puntos procesados para evitar traslapes en curvas cercanas.
"""


def obtener_tamano_rodete(r):
    """Extrae el valor numérico del diámetro del rodete para ordenamiento."""
    texto = str(r.get("texto", ""))
    num = "".join([c for c in texto if c.isdigit() or c == "."])
    try:
        return float(num)
    except ValueError:
        return 0.0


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
    # 2. FILTRO DE EXTRACCIÓN Y EXTRAÍBLE DE PÍXELES
    # ==============================================================================
    puntos_negros = []
    anal_gris = cv2.cvtColor(anal, cv2.COLOR_BGR2GRAY)

    for i in range(len(anal_gris)):
        fila = anal_gris[i]
        for j in range(len(fila)):
            if i > y + 7 and i < y + h - 7:
                if j > x + 10 and j < x + w - 10:
                    if i > y and j < x + int(0.7 * w):
                        if fila[j] <= 57 and j > x + 0.08 * w:
                            puntos_negros.append((j, i))
                        elif fila[j] <= 70 and j < x + 0.08 * w:
                            puntos_negros.append((j, i))
                    elif i > y + int(h * 0.15) and j > x + int(0.7 * w):
                        if fila[j] <= 57 and j > x + 0.08 * w:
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
    # 4. ENGANCHE DE INICIO POR ESCANEO DESCENDENTE (+Y) BAJO LAS ETIQUETAS
    # ==============================================================================
    rodetes_ordenados = sorted(
        rodetes_info, key=obtener_tamano_rodete, reverse=True
    )

    semillas_curvas = []
    puntos_usados_semillas = set()

    for r in rodetes_ordenados:
        x_glob = r["x_global"]
        y_glob = r["y_global"]

        h_label = r.get("h_global", r.get("h", 12))
        w_label = r.get("w_global", r.get("w", 25))

        # Ventana de búsqueda situada debajo (+Y) y ligeramente a la derecha del texto
        x_scan_min = x_glob
        x_scan_max = x_glob + w_label + 20
        y_scan_start = y_glob + int(h_label * 0.4)
        y_scan_end = y_glob + h_label + 35

        indices_candidatos = [
            idx
            for idx, pt in enumerate(pts_limpios)
            if (x_scan_min <= pt[0] <= x_scan_max)
            and (y_scan_start <= pt[1] <= y_scan_end)
            and (idx not in puntos_usados_semillas)
        ]

        if len(indices_candidatos) > 0:
            pt_target = np.array([x_glob + w_label, y_glob + h_label])
            indices_candidatos.sort(
                key=lambda idx: (
                    pts_limpios[idx][1],
                    np.linalg.norm(pts_limpios[idx] - pt_target),
                )
            )
            idx_elegido = indices_candidatos[0]
            pt_inicio = pts_limpios[idx_elegido]
            puntos_usados_semillas.add(idx_elegido)
        else:
            distancia, idx_cercano = tree.query(
                [x_glob + w_label, y_glob + h_label]
            )
            pt_inicio = pts_limpios[idx_cercano]
            puntos_usados_semillas.add(idx_cercano)

        semillas_curvas.append(
            {
                "etiqueta": f"Rodete {r['texto']}",
                "punto_inicio": pt_inicio,
                "y_inicio": pt_inicio[1],
            }
        )

    # Ordenamiento topológico vertical (de la curva más alta a la más baja)
    semillas_curvas.sort(key=lambda s: s["y_inicio"])

    # Semilla para la curva inferior de NPSHr
    pos_npsh = np.array([x + int(w * 0.15), y + int(h * 0.91)])
    _, idx_npsh = tree.query(pos_npsh)
    semillas_curvas.append(
        {"etiqueta": "Curva NPSHr", "punto_inicio": pts_limpios[idx_npsh]}
    )

    # ==============================================================================
    # 5. RASTREO CON EXCLUSIÓN DINÁMICA DE PUNTOS
    # ==============================================================================
    curvas_reconstruidas = []
    puntos_globales_visitados = set()

    for semilla in semillas_curvas:
        pt_actual = semilla["punto_inicio"]
        puntos_curva = [pt_actual]

        x_max = x + int(w * 0.92)
        huecos = 0

        while pt_actual[0] < x_max and huecos < 6:
            x_curr, y_curr = pt_actual

            # Predicción direccional por mínimos cuadrados locales
            if len(puntos_curva) >= 4:
                pts_previos = np.array(puntos_curva[-6:])
                poly = np.polyfit(pts_previos[:, 0], pts_previos[:, 1], deg=1)
                slope = poly[0]
            else:
                slope = 0.0

            dx_forward = 3
            y_pred = y_curr + (slope * dx_forward)

            indices_candidatos = tree.query_ball_point(
                [x_curr + dx_forward, y_pred], r=7
            )

            # Filtrar puntos disponibles excluyendo los que ya fueron asignados a otras curvas
            candidatos_forward = [
                (idx, pts_limpios[idx])
                for idx in indices_candidatos
                if pts_limpios[idx][0] > x_curr
                and idx not in puntos_globales_visitados
            ]

            if len(candidatos_forward) > 0:
                candidatos_forward.sort(
                    key=lambda item: abs(
                        item[1][1] - (y_curr + slope * (item[1][0] - x_curr))
                    )
                )
                idx_elegido, pt_actual = candidatos_forward[0]
                puntos_curva.append(pt_actual)
                puntos_globales_visitados.add(idx_elegido)
                huecos = 0
            else:
                pt_actual = np.array([x_curr + dx_forward, int(y_pred)])
                huecos += 1

        if len(puntos_curva) > 15:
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