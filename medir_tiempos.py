import json
import platform
import statistics as stats
import sys
import time
from pathlib import Path

import numpy as np

REPS = int(sys.argv[1]) if len(sys.argv) > 1 else 5
N_PREG = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
RUTA_CSV = sys.argv[3] if len(sys.argv) > 3 else None
sys.argv = sys.argv[:1] + ([RUTA_CSV] if RUTA_CSV else [])   # calibrate.py lee sys.argv al importarse

import calibrate as cal  # noqa: E402
from agli_engine import AdaptiveEngine, EngineParams

AQUI = Path(__file__).resolve().parent


def resumen(xs, escala=1.0):
    xs = [x * escala for x in xs]
    return {"media": round(stats.mean(xs), 4),
            "desv": round(stats.stdev(xs), 4) if len(xs) > 1 else 0.0,
            "min": round(min(xs), 4), "max": round(max(xs), 4),
            "p95": round(float(np.percentile(xs, 95)), 4), "n": len(xs)}


def medir_entrenamiento():
    df, banco = cal.cargar()
    kcs = sorted(banco["eje_tematico"].unique())
    train = df[df.split == "train"]
    t = {"bkt_em": [], "irt_2pl": [], "total": []}
    for i in range(REPS):
        t0 = time.perf_counter()
        cal.calibrar_bkt(train, kcs)
        t1 = time.perf_counter()
        cal.calibrar_irt(train, banco)
        t2 = time.perf_counter()
        t["bkt_em"].append(t1 - t0)
        t["irt_2pl"].append(t2 - t1)
        t["total"].append(t2 - t0)
        print(f"  rep {i + 1}/{REPS}: BKT {t1 - t0:.2f} s | IRT {t2 - t1:.2f} s")
    return {"filas_train": int(len(train)), "repeticiones": REPS,
            **{k: resumen(v) for k, v in t.items()}}


def medir_motor():
    eng = AdaptiveEngine(EngineParams.load(AQUI / "params" / "engine_params.json"))
    rng = np.random.default_rng(0)
    t_next, t_sub = [], []
    st, hechas = eng.new_student(), 0
    for _ in range(N_PREG):
        if hechas == 30:                    # un estudiante nuevo cada 30 preguntas
            st, hechas = eng.new_student(), 0
        t0 = time.perf_counter()
        rec = eng.next_item(st)
        t1 = time.perf_counter()
        eng.submit(st, rec, bool(rng.random() < rec.p_pred))
        t2 = time.perf_counter()
        t_next.append(t1 - t0)
        t_sub.append(t2 - t1)
        hechas += 1
    total = [a + b for a, b in zip(t_next, t_sub)]
    return {"preguntas": N_PREG, "unidad": "ms",
            "next_item": resumen(t_next, 1000), "submit": resumen(t_sub, 1000),
            "por_pregunta": resumen(total, 1000)}


if __name__ == "__main__":
    print(f"Entrenamiento offline ({REPS} repeticiones)...")
    ent = medir_entrenamiento()
    print(f"Latencia del motor ({N_PREG} preguntas simuladas)...")
    mot = medir_motor()
    rep = {"entrenamiento_s": ent, "motor_en_linea_ms": mot,
           "entorno": {"python": platform.python_version(), "numpy": np.__version__,
                       "cpu": platform.processor() or platform.machine(),
                       "so": platform.platform()}}
    (AQUI / "params" / "reporte_tiempos.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False))

    e, m = ent, mot
    print("\n=== ENTRENAMIENTO (s) ===")
    for k in ("bkt_em", "irt_2pl", "total"):
        print(f"  {k:<8} {e[k]['media']:.3f} ± {e[k]['desv']:.3f}")
    print("\n=== MOTOR EN LÍNEA (ms por llamada) ===")
    for k in ("next_item", "submit", "por_pregunta"):
        print(f"  {k:<12} media {m[k]['media']:.3f} | p95 {m[k]['p95']:.3f}")
