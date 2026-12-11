import pickle
import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import KDTree

# Problema 16
analizado = 33

# ==============================================================================
# 1. CARGAR ARCHIVOS
# ==============================================================================
with open("Bombas/Bell_and_Gossett/datos/graficos_limpios_2.pkl", "rb") as file:
    graficos_limpios = pickle.load(file)

with open(
    "Bombas/Bell_and_Gossett/datos/esquinas_graficos_2.pkl", "rb"
) as archivo:
    esquinas_de_graficos = pickle.load(archivo)

with open("Bombas/Bell_and_Gossett/datos/rodetes_graficos_2.pkl", "rb") as archivo:
    rodetes_graficos = pickle.load(archivo)

with open(
    "Bombas/Bell_and_Gossett/datos/graficos_codificados_2.pkl", "rb"
) as archivo:
    graficos_originales = pickle.load(archivo)

anal = graficos_limpios[analizado]
imagen_original = graficos_originales[analizado].copy()
esq_anal = esquinas_de_graficos[analizado]
rodetes_info = rodetes_graficos[analizado]["rodetes"]

x, y, w, h = esq_anal["bbox"]

# ==============================================================================
# 2. FILTRO DE EXTRACCIÓN DE PUNTOS
# ==============================================================================
puntos_negros = []
anal_gris = cv2.cvtColor(anal, cv2.COLOR_BGR2GRAY)

for i in range(len(anal_gris)):
    fila = anal_gris[i]
    for j in range(len(fila)):
        if i > y + 7 and i < y + h - 7:
            if j > x + 10 and j < x + w - 10:
                if i > y and j < x + int(0.7 * w):
                    if fila[j] <= 56 and j > x + 0.08 * w:
                        puntos_negros.append((j, i))
                    elif fila[j] <= 70 and j < x + 0.08 * w:
                        puntos_negros.append((j, i))
                elif i > y + int(h * 0.15) and j > x + int(0.7 * w):
                    if fila[j] <= 56 and j > x + 0.08 * w:
                        puntos_negros.append((j, i))
                    elif fila[j] <= 70 and j < x + 0.08 * w:
                        puntos_negros.append((j, i))

pts_raw = np.array(puntos_negros)

# ==============================================================================
# 3. FILTRADO VECTORIAL DE RUIDO (KD-TREE EN 2D)
# ==============================================================================
tree_raw = KDTree(pts_raw)
vecinos_por_punto = tree_raw.query_ball_point(pts_raw, r=5)

mascara_densidad = np.array([len(v) >= 4 for v in vecinos_por_punto])
pts_limpios = pts_raw[mascara_densidad]

print(
    f"✓ Nube de Puntos: {len(pts_raw)} puntos reducidos a {len(pts_limpios)} puntos limpios."
)

tree = KDTree(pts_limpios)

# ==============================================================================
# 4. ENGANCHE DE INICIO POR ESCANEO DESCENDENTE (+Y) BAJO LAS ETIQUETAS
# ==============================================================================


def obtener_tamano_rodete(r):
    texto = str(r.get("texto", ""))
    num = "".join([c for c in texto if c.isdigit() or c == "."])
    try:
        return float(num)
    except ValueError:
        return 0.0


# Ordenar rodetes de mayor a menor diámetro (7" -> 6.5" -> ... -> 4.12")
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

    # Definir ventana de escaneo vertical por debajo (+Y) de la etiqueta OCR
    x_scan_min = x_glob
    x_scan_max = x_glob + w_label + 20
    y_scan_start = y_glob + int(
        h_label * 0.4
    )  # Iniciar desde el borde inferior del texto
    y_scan_end = y_glob + h_label + 35  # Escanear hacia abajo (+Y)

    # Filtrar puntos de la nube situados en el área bajo el texto
    indices_candidatos = [
        idx
        for idx, pt in enumerate(pts_limpios)
        if (x_scan_min <= pt[0] <= x_scan_max)
        and (y_scan_start <= pt[1] <= y_scan_end)
        and (idx not in puntos_usados_semillas)
    ]

    if len(indices_candidatos) > 0:
        # Seleccionar el primer punto encontrado al bajar (menor Y dentro de la ventana)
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
        # Fallback de respaldo usando proximidad
        distancia, idx_cercano = tree.query([x_glob + w_label, y_glob + h_label])
        pt_inicio = pts_limpios[idx_cercano]
        puntos_usados_semillas.add(idx_cercano)

    semillas_curvas.append(
        {
            "etiqueta": f"Rodete {r['texto']}",
            "punto_inicio": pt_inicio,
            "y_inicio": pt_inicio[1],
        }
    )

# Ordenamiento topológico: asegurar que la lista de semillas esté ordenada de arriba a abajo en la imagen
semillas_curvas.sort(key=lambda s: s["y_inicio"])

# Añadir semilla para NPSHr (se ubica más abajo en la parte inferior)
pos_npsh = np.array([x + int(w * 0.15), y + int(h * 0.91)])
_, idx_npsh = tree.query(pos_npsh)
semillas_curvas.append(
    {"etiqueta": "Curva NPSHr", "punto_inicio": pts_limpios[idx_npsh]}
)

# ==============================================================================
# 5. RASTREO CON SUSTRACCIÓN DE MÁSCARA (EVITA CRUCE ENTRE 4.5" Y 4.12")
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

        # Predicción de trayectoria
        if len(puntos_curva) >= 4:
            pts_previos = np.array(puntos_curva[-6:])
            poly = np.polyfit(pts_previos[:, 0], pts_previos[:, 1], deg=1)
            slope = poly[0]
        else:
            slope = 0.0  # Inercia horizontal al inicio

        dx_forward = 3
        y_pred = y_curr + (slope * dx_forward)

        # Buscar vecinos en ventana frontal
        indices_candidatos = tree.query_ball_point(
            [x_curr + dx_forward, y_pred], r=7
        )

        # Excluir puntos que ya pertenezcan a curvas procesadas previamente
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

# ==============================================================================
# 6. VISUALIZACIÓN
# ==============================================================================
plt.figure(figsize=(11, 11))
plt.imshow(cv2.cvtColor(imagen_original, cv2.COLOR_BGR2RGB))

plt.scatter(
    pts_limpios[:, 0],
    pts_limpios[:, 1],
    c="lightgray",
    s=2,
    label="Nube de Puntos",
)

colores = [
    "red",
    "green",
    "blue",
    "orange",
    "magenta",
    "cyan",
    "purple",
]

for idx, curva in enumerate(curvas_reconstruidas):
    pts = curva["puntos"]
    color = colores[idx % len(colores)]

    plt.plot(
        pts[:, 0],
        pts[:, 1],
        color=color,
        linewidth=3,
        label=curva["etiqueta"],
    )

    plt.scatter(
        pts[0, 0], pts[0, 1], color=color, s=80, edgecolors="black", zorder=5
    )

plt.title(
    f"Rastreo Puro sobre Nube de Puntos 2D (Gráfico {analizado + 1})\n"
    f"Curvas conectadas exitosamente: {len(curvas_reconstruidas)}"
)
plt.legend(loc="lower left")
plt.axis("off")
plt.show()