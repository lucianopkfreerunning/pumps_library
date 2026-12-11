import pickle
import cv2
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial import KDTree


# problema 16


analizado = 33

# 1. Cargar archivos desde la carpeta 'datos/'
with open("Bombas/Bell_and_Gossett/datos/graficos_limpios_2.pkl", "rb") as file:
    graficos_limpios = pickle.load(file)

with open("Bombas/Bell_and_Gossett/datos/esquinas_graficos_2.pkl", "rb") as archivo:
    esquinas_de_graficos = pickle.load(archivo)

with open("Bombas/Bell_and_Gossett/datos/rodetes_graficos_2.pkl", "rb") as archivo:
    rodetes_graficos = pickle.load(archivo)

with open("Bombas/Bell_and_Gossett/datos/graficos_codificados_2.pkl", "rb") as archivo:
    graficos_originales = pickle.load(archivo)

anal = graficos_limpios[analizado]
imagen_original = graficos_originales[analizado].copy()
esq_anal = esquinas_de_graficos[analizado]
rodetes_info = rodetes_graficos[analizado]["rodetes"]

x, y, w, h = esq_anal["bbox"]

# 2. Tu filtro de extracción original -> Lista de coordenadas (X, Y)
puntos_negros = []
anal_gris = cv2.cvtColor(anal, cv2.COLOR_BGR2GRAY)

for i in range(len(anal_gris)):
    fila = anal_gris[i]
    for j in range(len(fila)):
        if i > y + 7 and i < y + h - 7:
            if j > x + 10 and j < x + w - 10:
                if i > y and j < x + int(0.7 * w):
                    if fila[j] <=56 and j > x + 0.08*w:          # ---- 33 es el más negro
                        puntos_negros.append((j, i))
                    elif fila[j] <=70 and j < x + 0.08*w:
                        puntos_negros.append((j, i))
                elif i > y + int(h * 0.15) and j > x + int(0.7 * w):
                    if fila[j] <=56 and j > x + 0.08*w:          # ---- 33 es el más negro
                        puntos_negros.append((j, i))
                    elif fila[j] <=70 and j < x + 0.08*w:
                        puntos_negros.append((j, i))
                

# Convertir la lista a un arreglo de NumPy (N, 2)
pts_raw = np.array(puntos_negros)  # [ [x0, y0], [x1, y1], ... ]



# ==============================================================================
# 3. FILTRADO VECTORIAL DE RUÍDO (KD-TREE DE PROXIMIDAD EN 2D)
# ==============================================================================
tree_raw = KDTree(pts_raw)
# Contar cuántos puntos vecinos hay dentro de un radio de 5 píxeles
vecinos_por_punto = tree_raw.query_ball_point(pts_raw, r=5)

# Quedarse solo con puntos que pertenezcan a un trazo/densidad (mínimo 4 vecinos)
mascara_densidad = np.array([len(v) >= 4 for v in vecinos_por_punto])
pts_limpios = pts_raw[mascara_densidad]

plt.scatter([i[0] for i in pts_limpios], [i[1] for i in pts_limpios], s = 3, c = "red")
plt.show()


print(
    f"✓ Nube de Puntos: {len(pts_raw)} puntos reducidos a {len(pts_limpios)} puntos limpios."
)

# Crear el KDTree definitivo sobre los puntos limpios
tree = KDTree(pts_limpios)

# ==============================================================================
# 4. ENGANCHE DE INICIO USANDO LA POSICIÓN EN PIXELES DEL TEXTO DE LOS RODETES
# ==============================================================================
semillas_curvas = []

for r in rodetes_info:
    pos_texto = np.array([r["x_global"], r["y_global"]])

    # Buscar el punto de la nube más cercano al texto del rodete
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
# 5. ALGORITMO DE RASTREO POR CONEXIÓN DE PUNTOS VECINOS EN 2D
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

        # Buscar puntos en la nube que estén en el cono frontal: X en [X+1, X+5] e Y cercano a Y_pred
        indices_candidatos = tree.query_ball_point(
            [x_curr + dx_forward, y_pred], r=7
        )

        candidatos_forward = [
            pts_limpios[idx]
            for idx in indices_candidatos
            if pts_limpios[idx][0] > x_curr
        ]

        if len(candidatos_forward) > 0:
            # Seleccionar el candidato que minimice el error vertical con la predicción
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
        
        curvas_reconstruidas.append(
            {
                "etiqueta": semilla["etiqueta"],
                "puntos": np.array(puntos_curva),
            }
        )

# ==============================================================================
# 6. VISUALIZACIÓN PURE POINT CLOUD SOBRE LA IMAGEN
# ==============================================================================
plt.figure(figsize=(11, 11))
plt.imshow(cv2.cvtColor(imagen_original, cv2.COLOR_BGR2RGB))

# 1. Mostrar de fondo la nube de puntos limpios filtrada en gris claro
plt.scatter(
    pts_limpios[:, 0],
    pts_limpios[:, 1],
    c="lightgray",
    s=2,
    label="Nube de Puntos",
)

# 2. Dibujar las curvas conectadas por el algoritmo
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

    # Trazar la línea continua conectando los puntos
    plt.plot(
        pts[:, 0],
        pts[:, 1],
        color=color,
        linewidth=3,
        label=curva["etiqueta"],
    )

    # Dibujar la semilla de enganche inicial en la nube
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