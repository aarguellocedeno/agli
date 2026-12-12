import json
from pathlib import Path

P = json.loads((Path(__file__).resolve().parent / "params" / "engine_params.json").read_text(encoding="utf-8"))

cab = ["Eje temático", "P(L0) prior", "P(T) learn", "P(S) slip", "P(G) guess"]
filas = [[kc] + [f"{v[k]:.3f}".replace(".", ",") for k in ("prior", "learn", "slip", "guess")]
         for kc, v in sorted(P["bkt"].items())]
ancho = [max(len(str(x)) for x in col) for col in zip(cab, *filas)]

def linea(izq, med, der):
    return izq + med.join("─" * (w + 2) for w in ancho) + der

def fila(celdas):
    partes = [f" {c:<{ancho[0]}} " if i == 0 else f" {c:>{ancho[i]}} " for i, c in enumerate(celdas)]
    return "│" + "│".join(partes) + "│"

print("\nParámetros BKT estimados por eje temático (calibrate.py, split train)\n")
print(linea("┌", "┬", "┐"))
print(fila(cab))
print(linea("├", "┼", "┤"))
for f in filas:
    print(fila(f))
print(linea("└", "┴", "┘"))
print("Cotas del EM: slip ≤ 0,30 · guess ≤ 0,40\n")
