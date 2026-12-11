"""Aquí se debugeará de forma general la biblioteca de alejandría"""

import math
import pickle
import matplotlib.pyplot as plt
import numpy as np

# 1. Cargar el diccionario guardado
ruta_dict = (
    "Bombas/Bell_and_Gossett/datos/diccionario_Bell_and_Gossett.pkl"
)
with open(ruta_dict, "rb") as f:
    dict_Bell_and_Gossett = pickle.load(f)

datos_e80 = dict_Bell_and_Gossett["e-1531"]

# 2. Calcular cuántos gráficos (Modelo + RPM) existen en total
total_graficos = sum(len(rpms) for rpms in datos_e80.values())

# 3. Configurar la grilla de subplots (4 columnas por fila)
cols = 4
rows = math.ceil(total_graficos / cols)

fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
# Asegurar que 'axes' sea interpretable como lista unidimensional
axes = np.array(axes).flatten() if total_graficos > 1 else [axes]

idx = 0

# 4. Recorrer la jerarquía: Modelo -> RPM -> Rodete -> Arreglo [[Q, H], ...]
for modelo, rpms in datos_e80.items():
    for rpm, rodetes in rpms.items():
        ax = axes[idx]

        for rodete, puntos in rodetes.items():
            # Validar que existan puntos dentro del arreglo de NumPy
            if puntos is None or puntos.size == 0:
                continue

            # Extracción limpia de Q e H mediante slicing de NumPy
            q_vals = puntos[:, 0]  # Primera columna: Caudal
            h_vals = puntos[:, 1]  # Segunda columna: Altura / NPSHr

            # Estilo diferenciado si es la curva de NPSHr
            if rodete == "NPSHr":
                ax.plot(
                    q_vals,
                    h_vals,
                    "--k",
                    label="NPSHr",
                    linewidth=1.2,
                    alpha=0.7,
                )
            else:
                ax.plot(
                    q_vals,
                    h_vals,
                    "o-",
                    label=f'{rodete}"' if rodete.replace(".", "").isdigit() else rodete,
                    linewidth=1.5,
                    markersize=3.5,
                )

        ax.set_title(f"{modelo}\n({rpm})", fontsize=9, fontweight="bold")
        ax.set_xlabel("Caudal (Q)", fontsize=8)
        ax.set_ylabel("Altura (H)", fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=7, loc="upper right")

        idx += 1

# 5. Ocultar celdas vacías de la grilla si no se completa la última fila
for j in range(idx, len(axes)):
    fig.delaxes(axes[j])

plt.suptitle(
    "Auditoría General de Curvas - Serie e-80", fontsize=14, fontweight="bold", y=1.02
)
plt.tight_layout()
plt.show()