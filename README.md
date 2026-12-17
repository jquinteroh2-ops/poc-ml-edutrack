# Alerta temprana con Machine Learning

Prueba de concepto para EduTrack. Estima el riesgo académico de un estudiante a partir de cinco datos: promedio, inasistencia, tareas entregadas, tendencia de las notas y uso de la plataforma.

**Los datos son simulados.** No hay información de estudiantes reales y los resultados no sirven para tomar decisiones sobre personas.

## Ver la demostración

Abre `dashboard_poc.html` en el navegador. No necesita servidor ni instalación. Los archivos `dashboard_poc.html` y `modelo_ews.js` deben estar en la misma carpeta.

## Entrenar de nuevo

Requiere Python 3.13.

    pip install -r requirements.txt
    python generar_datos.py
    python entrenar.py
    python probar.py

## Archivos

| Archivo | Contenido |
| --- | --- |
| `generar_datos.py` | Crea 1.500 registros simulados |
| `entrenar.py` | Compara dos modelos y guarda el bosque aleatorio |
| `probar.py` | Cuatro casos con resultado esperado |
| `dashboard_poc.html` | Tablero interactivo |
| `modelo_ews.js` | El modelo entrenado, en formato para el navegador |
| `resultados.json`, `graficas.png` | Métricas y gráficas |
