"""Ejecuta el modelo con cuatro perfiles ficticios y compara con el nivel esperado."""
import sys
import time

import joblib
import pandas as pd

from generar_datos import NIVELES, VARIABLES

CASOS = [
    ("Estudiante A", [4.5, 2, 98, 1, 85], 0),
    ("Estudiante B", [3.2, 15, 75, 0, 55], 1),
    ("Estudiante C", [2.1, 32, 35, -1, 20], 2),
    ("Estudiante D", [2.9, 22, 55, -1, 35], 2),
]

modelo = joblib.load("modelo_ews.joblib")
X = pd.DataFrame([c[1] for c in CASOS], columns=VARIABLES)
inicio = time.perf_counter()
probabilidades = modelo.predict_proba(X)
ms = (time.perf_counter() - inicio) * 1000

fallos = 0
for (nombre, valores, esperado), p in zip(CASOS, probabilidades):
    nivel = int(p.argmax())
    fallos += nivel != esperado
    print(f"{nombre}: nota {valores[0]}, inasistencia {valores[1]} %, tareas {valores[2]} %")
    print(f"   {NIVELES[nivel]} ({p[nivel]:.1%})  esperado: {NIVELES[esperado]}  {'OK' if nivel == esperado else 'FALLA'}")
print(f"\n{len(CASOS) - fallos} de {len(CASOS)} casos correctos. Tiempo de cálculo: {ms:.0f} ms")
sys.exit(1 if fallos else 0)
