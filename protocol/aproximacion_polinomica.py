import pickle
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import PchipInterpolator

# 1. Cargar el diccionario
with open(
    "Bombas/Bell_and_Gossett/datos/diccionario_Bell_and_Gossett.pkl", "rb"
) as file:
    todo_dict = pickle.load(file)


def info(*args, **kargs)-> list:
    """info(brand: str, series: str, model: str, rpm: int)\n
    returns all the information about the categories searched.\n
    example:\n
    info() -> ["Bell and Gossett", "brand_2". . .]\n
    info("Bell and Gossett") -> ["e-80", "e-1531". . .]\n
    info("Bell and Gossett", "e-80") -> ["2x2x9.5C", "2.5x2.5x9.5C", "model_3". . . .]"""

    path = "Bombas/" + args[0] + "/" + "datos/diccionario_Bell_and_Gossett.pkl"
    largo_consultado = len(args)
    with open(path, "rb") as file:
        dict = pickle.load(file)

    if largo_consultado == 2:
        return dict[args[1]].keys()
    elif largo_consultado == 3:
        return dict[args[1]][args[2]].keys()
    elif largo_consultado == 4:
        return dict[args[1]][args[2]][args[3]].keys()
    elif largo_consultado == 1:
        return dict.keys()

print(info("Bell_and_Gossett", "e-1531", "5A", "1750 RPM"))
#print(todo_dict["e-1531"][ "5A"][ "1750 RPM"]["5.5"])
q = [i[0] for i in todo_dict["e-1531"][ "5A"][ "1750 RPM"]["5.5"]["puntos"]]
h = [i[1] for i in todo_dict["e-1531"][ "5A"][ "1750 RPM"]["5.5"]["puntos"]]

coeficientes = todo_dict["e-1531"][ "5A"][ "1750 RPM"]["5.5"]["ajuste"]["coeficientes"]
grado = todo_dict["e-1531"][ "5A"][ "1750 RPM"]["5.5"]["ajuste"]["grado"]
rango = todo_dict["e-1531"][ "5A"][ "1750 RPM"]["5.5"]["ajuste"]["rango_Q"]
r2 = todo_dict["e-1531"][ "5A"][ "1750 RPM"]["5.5"]["ajuste"]["r2"]
funcion = lambda x: coeficientes[0]*(x**3) + coeficientes[1]*(x**2) + coeficientes[2]*x + coeficientes[3] 

x = np.linspace(rango[0], rango[1], 100)
plt.scatter(q, h, label = "puntos")
plt.plot(x, [funcion(i) for i in x], label = f"Curva ajustada, R^2: {r2}", color = "red")
plt.legend()
plt.show()