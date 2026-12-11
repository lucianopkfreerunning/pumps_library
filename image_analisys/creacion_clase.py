from importlib import resources
import matplotlib.pyplot as plt
import pickle
import numpy as np
## -----------------------  9# -------------------- ##

## El siguiente paso es definir de que forma se puede dar a conocer los datos que se 
## poseen

## La primera solución es usar Literal[] pero significaría hacer una lista inmensa
## La segunda solución es hacer una función para saber si existe la bomba buscada
## La tercera solución es hacer una función que muestre los rodetes que hay con alguna interfáz interactiva o algo usando ciertos parámetros como marca así: (marca) --> devuelve todas las marcas, (Bell and Gossett, serie) --> devuelve todas las series y así 



##### QUEDA POR IMPLEMENTAR:  NPSH necesita de un re escalado ya que no se rige por los ejes que se usan para las bombas de agua #####


"""En este documento se creará las clases de las bombas"""

## Las bombas van a tener marca, serie, modelo, rpm, rodete

def para_xticks(valor):
    potencia_de_10 = 0
    valor_entero = ""
    for i in str(valor):
        if i == ".":
            break
        else:
            valor_entero += i
    potencia_de_10 += len(valor_entero) - 1
    return int(valor_entero[0])*(10**(potencia_de_10)) + int(valor_entero[0])*(10**(potencia_de_10 - 1))

def para_xticks_2(lista):
    return [int(i) for i in lista]


def encontrar_cercanos(Q, lista):
    punto_menor = None
    menor = 0
    for i in range(len(lista)):
        x = lista[i][0]
        if Q > x and menor:
            menor = x
            punto_menor = lista[i]
        elif Q < x:
            return [punto_menor, lista[i]]
        elif Q == x:
            return lista[i]


def exist(brand: str, series: str, model: str, rpm: int, impeller: int) -> bool:  
    """it returns if the asked information exists in the data base"""
    pass


from importlib import resources
import pickle

def info(*args, **kargs) -> list:
    """info(brand: str, series: str, model: str, rpm: int)
    returns all the information about the categories searched.
    example:
    info() -> ["Bell_and_Gossett", "brand_2", ...]
    info("Bell_and_Gossett") -> ["e-80", "e-1531", ...]
    info("Bell_and_Gossett", "e-80") -> ["2x2x9.5C", "2.5x2.5x9.5C", ...]"""

    # 1. Caso sin argumentos: info() -> lista las carpetas de marcas dentro de Bombas
    if len(args) == 0:
        carpeta_bombas = resources.files("image_analisys.Bombas")
        marcas = [
            item.name for item in carpeta_bombas.iterdir()
            if item.is_dir() and not item.name.startswith("__")
        ]
        return marcas

    # 2. Caso con marca: construye la ruta del subpaquete dinámicamente
    marca = args[0]
    paquete_datos = f"image_analisys.Bombas.{marca}.datos"
    nombre_archivo = f"diccionario_{marca}.pkl"

    recurso = resources.files(paquete_datos).joinpath(nombre_archivo)

    with recurso.open("rb") as file:
        datos = pickle.load(file)

    # 3. Navega por los niveles restantes
    nivel_actual = datos
    for clave in args[1:]:
        nivel_actual = nivel_actual[clave]

    return list(nivel_actual.keys())

############### LA CLASE ################

class BellAndGossett:
    """h_point(Q)\n
    plot_impeller()\n
    plot_impellers()"""
    def __init__(self,
                  series:str,
                    model: str,
                        rpm,
                            impeller: str,
                                SI: bool):
        self.si = SI
        self.serie = series
        self.modelo = model
        self.rpm = rpm
        self.rodete = impeller
        self.puntos = None
        self.curva = None
        self.rango_curva = None
        self.todo_dict = None
        self.rpm_base = None
        self.rpm_mas_cercana = None
        self.llamar_datos()
        self.encontrar_rpm_base()
        # AFINIDAD LOGRA PODER USAR MÁS RPMS
        self.afinidad()


    def llamar_datos(self):
        recurso = resources.files("image_analisys.Bombas.Bell_and_Gossett.datos").joinpath("diccionario_Bell_and_Gossett.pkl")
        
        with recurso.open("rb") as file:
            self.todo_dict = pickle.load(file)

    def llamar_curva(self):
        self.puntos = self.todo_dict[self.serie][self.modelo][self.rpm][self.rodete]["puntos"]
        coeficientes = self.todo_dict[self.serie][self.modelo][self.rpm][self.rodete]["ajuste"]["coeficientes"]
        self.curva = lambda x: coeficientes[0]*(x**3) + coeficientes[1]*(x**2) + coeficientes[2]*x + coeficientes[3] 
        self.rango_curva = self.todo_dict[self.serie][self.modelo][self.rpm][self.rodete]["ajuste"]["rango_Q"]

    def encontrar_rpm_base(self):
        llaves = self.todo_dict[self.serie][self.modelo].keys()
        self.rpm_base = []
        for i in llaves:
            a = i.strip(" PRM")
            self.rpm_base.append(int(a))

    def re_calcular_curva(self):
        # Se saca la curva más cercana
        min_diff = None
        curva_mas_cercana = None
        for i in self.rpm_base:
            if min_diff == None:
                min_diff = abs(self.rpm - i)
                curva_mas_cercana = i
            else:
                diff_a = abs(self.rpm - i)
                if min_diff > diff_a:
                    min_diff = diff_a
                    curva_mas_cercana = i
        self.rpm_mas_cercana = str(curva_mas_cercana) + " RPM"
        rango = self.todo_dict[self.serie][self.modelo][str(curva_mas_cercana) + " RPM"][self.rodete]["ajuste"]["rango_Q"]
        self.rango_curva = [0, rango[1]*(self.rpm/curva_mas_cercana)]
        coeficientes = self.todo_dict[self.serie][self.modelo][str(curva_mas_cercana) + " RPM"][self.rodete]["ajuste"]["coeficientes"]
        self.curva = lambda x: (coeficientes[0]*(x**3) + coeficientes[1]*(x**2) + coeficientes[2]*x + coeficientes[3])*((self.rpm/int(self.rpm_mas_cercana.strip(" RPM")))**2)     

    def afinidad(self):
            rpm_max = max(self.rpm_base)
            rpm_min = min(self.rpm_base)
            if type(self.rpm) not in [type(1), type(0.12)]:
                raise ValueError("The parameter RPM must be an int type or a float")            
            elif self.rpm > rpm_max:
                raise ValueError(f"The RPM selected are larger than the expected, please use one between {rpm_min} and {rpm_max}")
            elif self.rpm < rpm_min:
                raise ValueError(f"The RPM selected are smaller than the expected, please use one between {rpm_min} and {rpm_max}")
            else:
                self.re_calcular_curva()
                
        

    def h_point(self, Q)-> float:
        """returns the H point of Q of the current impeller"""
        if self.si == False:
            if Q < self.rango_curva[0]:
                print(f"The flow rate is less than the acceptable range for the impeller {self.rodete} in model {self.modelo} of the series {self.serie} spining at {self.rpm}\nAcceptable ranges: {self.rango_curva[0]} to {self.rango_curva[1]} GPM")
                return
            elif Q > self.rango_curva[1]:
                print(f"The flow rate is more than the acceptable range for the impeller {self.rodete} in model {self.modelo} of the series {self.serie} spining at {self.rpm}\nAcceptable ranges: {self.rango_curva[0]} to {self.rango_curva[1]} GPM")
                return
            else:
                return self.curva(Q)
        elif self.si == True:
            if Q < self.rango_curva[0]*0.006309:
                print(f"The flow rate is less than the acceptable range for the impeller {self.rodete} in model {self.modelo} of the series {self.serie} spining at {self.rpm}\nAcceptable ranges: {self.rango_curva[0]*0.006309} to {self.rango_curva[1]*0.006309} M$^3$/S")
                return
            elif Q > self.rango_curva[1]*0.006309:
                print(f"The flow rate is more than the acceptable range for the impeller {self.rodete} in model {self.modelo} of the series {self.serie} spining at {self.rpm}\nAcceptable ranges: {self.rango_curva[0]*0.006309} to {self.rango_curva[1]*0.006309} M$^3$/S")
                return
            else:
                galones = Q/0.006309
                return self.curva(galones)*0.3048

    def plot_impeller(self):
        """shows the plot graphic of the current impeller"""

        if self.si == False:

            titulo = f"Series: {self.serie}  |  Model: {self.modelo}  |  RPM: {self.rpm}  |  Impeller: {self.rodete}  |  International System: {self.si}"

            x = np.linspace(self.rango_curva[0], self.rango_curva[1], 200)
            y = [self.curva(i) for i in x]
            plt.plot(x, y, linewidth = 3.5, color = "black")
            plt.title(titulo, fontweight="bold")
            plt.ylabel("[FT]", fontweight="bold")
            plt.xlabel("[GPM]", fontweight="bold")
            plt.ylim(bottom = 0, top = max(y) + int(0.1*max(y)))
            plt.grid()
            plt.show()
        elif self.si == True:
            titulo = f"Series: {self.serie}  |  Model: {self.modelo}  |  RPM: {self.rpm}  |  Impeller: {self.rodete}  |  International System: {self.si}"
            
            x = np.linspace(self.rango_curva[0], self.rango_curva[1], 200)
            x_m = [i*0.006309 for i in x]
            y = [self.curva(i)*0.3048 for i in x]
            plt.plot(x_m, y, linewidth = 3.5, color = "black")
            plt.title(titulo, fontweight="bold")
            plt.ylabel("[M]", fontweight="bold")
            plt.xlabel("[M$^3$/S]", fontweight="bold")
            plt.ylim(bottom = 0, top = max(y) + int(0.1*max(y)))
            plt.grid()
            plt.show()

    def plot_impellers(self):
        """shows all the impellers of the combination (model, rpm) and your pump"""

        rodetes = self.todo_dict[self.serie][self.modelo][self.rpm_mas_cercana].keys()
        if self.si == False:
                for j in rodetes:
                    if j == "NPSHr":
                        break
                    coeficientes = self.todo_dict[self.serie][self.modelo][self.rpm_mas_cercana][j]["ajuste"]["coeficientes"]
                    rango_a= self.todo_dict[self.serie][self.modelo][self.rpm_mas_cercana][j]["ajuste"]["rango_Q"]
                    curva_a = lambda x: coeficientes[0]*(x**3) + coeficientes[1]*(x**2) + coeficientes[2]*x + coeficientes[3]

                    x = np.linspace(0, rango_a[-1]*(self.rpm/int(self.rpm_mas_cercana.strip(" RPM"))), 100)
                    y = [curva_a(i)*((self.rpm/int(self.rpm_mas_cercana.strip(" RPM")))**2) for i in x]
        
                    plt.plot(x, y, linewidth = 3.5, label = f"{j}\"")

                x_e = np.linspace(self.rango_curva[0], self.rango_curva[1], 100)
                y_e = [self.curva(i) for i in x_e]
                plt.plot(x_e, y_e, linewidth = 3.5, label = "Your Pump", color = "black")
                titulo = f"Series: {self.serie}  |  Model: {self.modelo}  |  RPM: {self.rpm}  |  International System: {self.si} "
                plt.title(titulo, fontweight="bold")
                plt.ylim(bottom = 0)
                plt.ylabel("[FT]", fontweight="bold")
                plt.xlabel("[GPM]", fontweight="bold")
                plt.legend()
                plt.grid()
                plt.show()
        elif self.si == True:
            for j in rodetes:
                if j == "NPSHr":
                    break
                coeficientes = self.todo_dict[self.serie][self.modelo][self.rpm_mas_cercana][j]["ajuste"]["coeficientes"]
                rango_a= self.todo_dict[self.serie][self.modelo][self.rpm_mas_cercana][j]["ajuste"]["rango_Q"]
                curva_a = lambda x: coeficientes[0]*(x**3) + coeficientes[1]*(x**2) + coeficientes[2]*x + coeficientes[3]
                x = np.linspace(0, rango_a[1]*(self.rpm/int(self.rpm_mas_cercana.strip(" RPM"))), 100)
                x_m = [i*0.006309 for i in x]
                y = [curva_a(i)*0.3048*((self.rpm/int(self.rpm_mas_cercana.strip(" RPM")))**2) for i in x]
                    
                plt.plot(x_m, y, linewidth = 3.5, label = f"{j}\"")
            x = np.linspace(self.rango_curva[0], self.rango_curva[1], 200)
            x_m = [i*0.006309 for i in x]
            y = [self.curva(i)*0.3048 for i in x]
            plt.plot(x_m , y, linewidth = 3.5, label = "Your Pump", color = "black")
            titulo = f"Series: {self.serie}  |  Model: {self.modelo}  |  RPM: {self.rpm}  |  International System: {self.si} "
            plt.title(titulo, fontweight="bold")
            plt.ylim(bottom = 0)
            plt.xlabel("[M$^3$/S]", fontweight="bold")
            plt.ylabel("[M]",fontweight="bold")
            plt.legend()
            plt.grid()
            plt.show()




#print(info("Bell_and_Gossett", "e-80"))

#bomba_1 = BellAndGossett("e-80",'3X3X7C', 1800, "7", True)

#bomba_1.plot_impeller()
#bomba_1.plot_impellers()
#print(bomba_1.h_point(0.123))
