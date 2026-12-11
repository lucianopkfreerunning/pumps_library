import pickle

with open("Bombas/Bell_and_Gossett/datos/curvas_extraidas.pkl", "rb") as f:
    graficos = pickle.load(f)

print(graficos[0]["curvas"])