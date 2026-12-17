"""Entrena y compara dos modelos. Guarda el bosque aleatorio para Python y para el navegador."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from generar_datos import NIVELES, VARIABLES, generar

datos = generar()
X, y = datos[VARIABLES], datos["riesgo"]
X_ent, X_pru, y_ent, y_pru = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)
print(f"Entrenamiento: {len(X_ent)} estudiantes. Prueba: {len(X_pru)} estudiantes.\n")

modelos = {
    "Regresión logística": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
    "Bosque aleatorio": RandomForestClassifier(n_estimators=120, max_depth=8, random_state=42),
}
metricas = {}
print(f"{'Modelo':<22}{'Exactitud':>10}{'F1':>8}{'Precisión*':>12}{'Recall*':>9}{'Validación':>12}")
for nombre, modelo in modelos.items():
    validacion = cross_val_score(modelo, X_ent, y_ent, cv=5).mean()
    modelo.fit(X_ent, y_ent)
    p = modelo.predict(X_pru)
    m = [accuracy_score(y_pru, p), f1_score(y_pru, p, average="weighted"),
         precision_score(y_pru, p, labels=[2], average="macro"), recall_score(y_pru, p, labels=[2], average="macro"), validacion]
    metricas[nombre] = [round(float(v), 4) for v in m]
    print(f"{nombre:<22}{m[0]:>10.1%}{m[1]:>8.1%}{m[2]:>12.1%}{m[3]:>9.1%}{m[4]:>12.1%}")
print("* Calculados para el nivel de riesgo crítico.\n")

bosque = modelos["Bosque aleatorio"]
importancia = dict(zip(VARIABLES, bosque.feature_importances_.round(4).tolist()))
print("Importancia de las variables:")
for v, i in sorted(importancia.items(), key=lambda x: -x[1]):
    print(f"  {v:<13}{i:.1%}")

joblib.dump(bosque, "modelo_ews.joblib")
matriz = confusion_matrix(y_pru, bosque.predict(X_pru))
json.dump({"metricas": metricas, "importancia": importancia, "matriz": matriz.tolist()},
          open("resultados.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# Exporta los árboles para que el tablero funcione sin servidor
arboles = []
for arbol in bosque.estimators_:
    t = arbol.tree_
    arboles.append([
        [int(t.feature[i]), float(t.threshold[i]), int(t.children_left[i]), int(t.children_right[i])]
        if t.children_left[i] != -1 else [round(float(v), 4) for v in t.value[i][0] / t.value[i][0].sum()]
        for i in range(t.node_count)])
with open("modelo_ews.js", "w", encoding="utf-8") as f:
    f.write("const MODELO = " + json.dumps({"variables": VARIABLES, "niveles": NIVELES, "importancia": importancia, "arboles": arboles}, ensure_ascii=False, separators=(",", ":")) + ";\n")

fig, ejes = plt.subplots(1, 2, figsize=(11, 4.2))
ejes[0].imshow(matriz, cmap="Blues")
for i in range(3):
    for j in range(3):
        ejes[0].text(j, i, matriz[i, j], ha="center", va="center", fontsize=14, color="white" if matriz[i, j] > matriz.max() / 2 else "#16202c")
corto = ["Sin riesgo", "Moderado", "Crítico"]
ejes[0].set(xticks=range(3), yticks=range(3), xticklabels=corto, yticklabels=corto, xlabel="Predicción del modelo", ylabel="Nivel registrado", title="Matriz de confusión")
orden = sorted(importancia, key=importancia.get)
nombres = {"promedio": "Promedio", "inasistencia": "Inasistencia", "tareas": "Tareas entregadas", "tendencia": "Tendencia", "uso": "Uso de la plataforma"}
ejes[1].barh([nombres[v] for v in orden], [importancia[v] * 100 for v in orden], color="#1f5fa8")
for k, v in enumerate(orden):
    ejes[1].text(importancia[v] * 100 + 0.6, k, f"{importancia[v] * 100:.1f} %", va="center")
ejes[1].set(title="Importancia de las variables", xlim=(0, max(importancia.values()) * 118), xticks=[])
ejes[1].spines[["top", "right", "bottom"]].set_visible(False)
fig.tight_layout()
fig.savefig("graficas.png", dpi=170)
print("\nModelo guardado en modelo_ews.joblib y modelo_ews.js")
