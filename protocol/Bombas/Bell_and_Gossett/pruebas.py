import pickle
import matplotlib.pyplot as plt
import cv2

#1 check 2
with open("Bombas/Bell_and_Gossett/datos/graficos_codificados_2.pkl", "rb") as file:
    datos = pickle.load(file)
#2 check 2
with open("Bombas/Bell_and_Gossett/datos/graficos_limpios_2.pkl", "rb") as file:
    datos_1 = pickle.load(file)
#3 check 2
with open("Bombas/Bell_and_Gossett/datos/esquinas_graficos_2.pkl", "rb") as file:
    datos_2 = pickle.load(file)
#4 check 2
with open("Bombas/Bell_and_Gossett/datos/rodetes_graficos_2.pkl", "rb") as file:
    datos_3 = pickle.load(file)
#5 check 2
with open("Bombas/Bell_and_Gossett/datos/ejes_graficos_2.pkl", "rb") as file:
    datos_4 = pickle.load(file)
#6 check 2
with open("Bombas/Bell_and_Gossett/datos/curvas_extraidas_2.pkl", "rb") as file:
    datos_5 = pickle.load(file)
#7 check 
with open("Bombas/Bell_and_Gossett/datos/cabeceras_graficos_2.pkl", "rb") as file:
    datos_6 = pickle.load(file)

revisado = 0

print(len(datos))
print(len(datos_1))
print(len(datos_2))
print(len(datos_3))
print(len(datos_4))
print(len(datos_5))
print(len(datos_6))

## Revisar sus esquinas

imagen_rgb = cv2.cvtColor(datos[revisado], cv2.COLOR_BGR2RGB)


ejes = datos_4[revisado]

print(datos_4[revisado])


plt.figure(figsize=(8, 6))
plt.title(f"imagen {revisado}")
plt.imshow(imagen_rgb)
plt.axis("off")  # Opcional: oculta los ejes X e Y

plt.scatter([i[0] for i in ejes["eje_x"]], [927]*len(ejes["eje_x"]))
plt.scatter([151]*len(ejes["eje_y"]), [i[0] for i in ejes["eje_y"]])
plt.show()

#print(datos_2[revisado])
