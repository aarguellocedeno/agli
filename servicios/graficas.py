"""Geometría de las gráficas de línea del modo investigador (SVG hecho en el servidor, sin librerías)."""
from __future__ import annotations

ANCHO, ALTO = 760, 260
M_IZQ, M_DER, M_SUP, M_INF = 44, 215, 14, 30     # margen derecho amplio: etiquetas directas al final de cada línea


def lineas(series: dict[str, list[float]], ymin: float, ymax: float, colores: dict[str, str],
           nombres: dict[str, str], marcas_y: list[float], fmt=lambda v: f"{v:.2f}") -> dict:
    """series: {clave: [y0, y1, ...]} con el mismo largo. Devuelve todo lo que la plantilla necesita dibujar."""
    n = max((len(v) for v in series.values()), default=1)
    w, h = ANCHO - M_IZQ - M_DER, ALTO - M_SUP - M_INF
    sx = lambda i: M_IZQ + (w * i / (n - 1) if n > 1 else w / 2)
    sy = lambda v: M_SUP + h * (1 - (min(max(v, ymin), ymax) - ymin) / (ymax - ymin))
    trazos = []
    for k, ys in series.items():
        pts = [(round(sx(i), 1), round(sy(v), 1), v) for i, v in enumerate(ys)]
        trazos.append({"clave": k, "nombre": nombres.get(k, k), "color": colores.get(k, "#4F6E62"),
                       "d": " ".join(f"{x},{y}" for x, y, _ in pts),
                       "puntos": [{"x": x, "y": y, "n": i, "txt": fmt(v)} for i, (x, y, v) in enumerate(pts)],
                       "fin": pts[-1] if pts else (0, 0, 0)})
    # etiquetas directas: separar las que quedarían encimadas (mínimo 15 px)
    orden = sorted(trazos, key=lambda t: t["fin"][1])
    ult = -99
    for t in orden:
        y = max(t["fin"][1], ult + 15)
        t["y_etq"] = round(y, 1)
        ult = y
    paso_x = max(1, round(n / 12))
    return {"ancho": ANCHO, "alto": ALTO, "trazos": trazos, "x0": M_IZQ, "x1": M_IZQ + w, "y0": M_SUP, "y1": M_SUP + h,
            "ejes_y": [{"y": round(sy(v), 1), "txt": fmt(v)} for v in marcas_y],
            "ejes_x": [{"x": round(sx(i), 1), "txt": str(i)} for i in range(0, n, paso_x)]}
