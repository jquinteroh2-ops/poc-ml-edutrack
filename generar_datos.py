"""Crea 1.500 registros sintéticos de estudiantes. No contiene datos de personas reales."""
import numpy as np
import pandas as pd

VARIABLES = ["promedio", "inasistencia", "tareas", "tendencia", "uso"]
NIVELES = ["Sin riesgo", "Riesgo moderado", "Riesgo crítico"]


def clasificar(f):
    """Regla usada para etiquetar: combina nota, asistencia y entregas."""
    if f.promedio < 3.0 or f.inasistencia >= 25:
        return 2
    puntos = (f.promedio < 3.5) + (f.inasistencia >= 12) + (f.tareas < 70) + (f.tendencia < 0)
    if puntos >= 3:
        return 2
    return 1 if puntos >= 1 else 0


def generar(n=1500, semilla=42):
    r = np.random.default_rng(semilla)
    base = r.normal(0, 1, n)  # compromiso general del estudiante
    datos = pd.DataFrame({
        "promedio": np.clip(3.7 + 0.55 * base + r.normal(0, 0.35, n), 1, 5).round(1),
        "inasistencia": np.clip(9 - 5 * base + r.normal(0, 5, n), 0, 50).round(0),
        "tareas": np.clip(80 + 12 * base + r.normal(0, 9, n), 10, 100).round(0),
        "tendencia": np.clip(np.round(0.5 * base + r.normal(0, 0.6, n)), -1, 1),
        "uso": np.clip(60 + 14 * base + r.normal(0, 14, n), 0, 100).round(0),
    })
    datos["riesgo"] = datos.apply(clasificar, axis=1)
    # 4 % de etiquetas cambiadas, para imitar errores de registro
    cambio = r.random(n) < 0.04
    datos.loc[cambio, "riesgo"] = r.integers(0, 3, cambio.sum())
    return datos


if __name__ == "__main__":
    d = generar()
    d.to_csv("datos_sinteticos.csv", index=False)
    print(d.head().to_string(index=False))
    print("\nEstudiantes por nivel:")
    for i, nombre in enumerate(NIVELES):
        print(f"  {nombre}: {(d.riesgo == i).sum()}")
