"""Muestra lo que aprendió el bandido LinUCB, leyendo la base de datos de AGLI.

Uso:  python leer_bandido.py [ruta/a/agli.db]
      (por defecto instance/agli.db; en PythonAnywhere: Files -> agli/instance/agli.db -> descargar)
Salida: tabla de pesos en consola + params/pesos_bandido.csv
"""
import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from agli_engine.bandit_module import FEATURE_NAMES

RUTA_DB = Path(sys.argv[1] if len(sys.argv) > 1 else "instance/agli.db")
AQUI = Path(__file__).resolve().parent

SIGNIFICADO = {
    "bias": "Recompensa base (intercepto)",
    "b": "Dificultad IRT del ítem",
    "a": "Discriminación IRT del ítem",
    "gap(b-theta)": "Brecha dificultad − habilidad (b − θ)",
    "gap^2": "Brecha al cuadrado (castiga ítems muy lejos de θ)",
    "P(L) del KC": "Dominio BKT del eje antes de responder",
    "novedad": "Qué tan poco se ha mostrado el ítem",
}

con = sqlite3.connect(RUTA_DB)
fila = con.execute("SELECT bandit_json, exposures_json FROM estado_motor WHERE id = 1").fetchone()
if fila is None:
    sys.exit("La base de datos no tiene estado del bandido (nadie ha respondido todavía).")
bandido = json.loads(fila[0])
exposiciones = json.loads(fila[1]) if fila[1] else {}
kcs = json.loads((AQUI / "params" / "engine_params.json").read_text(encoding="utf-8"))["kcs"]

A = np.array(bandido["A"])
b = np.array(bandido["b"])
pesos = np.linalg.solve(A, b)                       # theta_hat = A^-1 b
ee = np.sqrt(np.diag(np.linalg.inv(A)))             # sqrt((A^-1)_ii): lo que LinUCB usa para explorar
n_upd = bandido.get("n_updates", int(round(A[0, 0] - 1)))

nombres = list(FEATURE_NAMES[:7]) + [f"eje: {k}" for k in kcs]
tabla = pd.DataFrame({
    "feature": nombres,
    "significado": [SIGNIFICADO.get(n, "Indicador del eje temático") for n in nombres],
    "peso": pesos.round(4),
    "incertidumbre_relativa": ee.round(4),
    "veces_observada": np.round(np.diag(A) - 1, 2),  # suma de x² de esa feature (ridge = 1)
})
tabla["direccion"] = np.where(tabla.peso > 0, "+ más recompensa", "− menos recompensa")

pd.set_option("display.width", 180)
pd.set_option("display.max_colwidth", 50)
print(f"Base de datos: {RUTA_DB}")
print(f"Actualizaciones del bandido: {n_upd}   |   alpha = {bandido['alpha']}")
print(f"Ítems distintos mostrados: {len(exposiciones)}  |  exposiciones totales: {sum(exposiciones.values())}\n")
print(tabla.to_string(index=False))
print("\nLectura:")
print("- Peso positivo: el bandido aprendió que esa característica se asocia a más recompensa "
      "(½·informatividad + ½·ganancia de dominio).")
print("- incertidumbre_relativa = sqrt((A⁻¹)ᵢᵢ): baja cuanto más se ha observado la característica; "
      "es lo que LinUCB multiplica por alpha para explorar.")
print("- bias y los indicadores de eje suman lo mismo (siempre hay un eje activo): interprétalos juntos, "
      "no por separado.")
print("- Con pocas actualizaciones (decenas) los pesos todavía son inestables; repórtalos como tendencia.")

top = pd.Series(exposiciones).sort_values(ascending=False).head(10)
print("\nÍtems más mostrados:\n", top.to_string())

salida = AQUI / "params" / "pesos_bandido.csv"
tabla.to_csv(salida, index=False, encoding="utf-8-sig")
print(f"\nGuardado en {salida}")
