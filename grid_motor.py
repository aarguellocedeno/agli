import dataclasses
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np

N_EST = int(sys.argv[1]) if len(sys.argv) > 1 else 100
N_SEM = int(sys.argv[2]) if len(sys.argv) > 2 else 3
sys.argv = sys.argv[:1]

from agli_engine import AdaptiveEngine, EngineParams          # noqa: E402
from agli_engine.bandit_module import LinUCB, FEATURE_NAMES    # noqa: E402
from evaluate import Mundo                                     # noqa: E402

AQUI = Path(__file__).resolve().parent
PASOS, OBJ, MIN_PREC = 40, 0.72, 0.90

GRID_1 = {"alpha": [0.0, 0.3, 1.0], "w_zpd": [0.5, 1.0, 2.0]}
GRID_2 = {"mastery_threshold": [0.80, 0.85, 0.90, 0.95], "boss": [(3, 2), (3, 3), (5, 4)]}


def con_hyper(params, **cambios):
    return dataclasses.replace(params, hyper={**params.hyper, **cambios})


def jugar(params, seed):
    rng = np.random.default_rng(seed)
    mundo = Mundo(params, rng)                       
    eng = AdaptiveEngine(params, bandit=LinUCB(len(FEATURE_NAMES), alpha=params.hyper["alpha"]))
    zona, regret, decl, decl_ok, n_dom = [], [], 0, 0, 0
    for _ in range(N_EST):
        s, st = mundo.nuevo(), eng.new_student()
        for _ in range(PASOS):
            kc = None if st.boss else eng._choose_kc(st)
            cands = eng._candidates(st, kc) if kc else None
            rec = eng.next_item(st)
            it = eng.by_id[rec.item_id]
            p_true = mundo.p_true(s, it)
            zona.append(0.60 <= p_true <= 0.85)
            if cands is not None and not rec.is_boss:
                regret.append(abs(p_true - OBJ) - min(abs(mundo.p_true(s, c) - OBJ) for c in cands))
            y, _ = mundo.responder(s, it)
            fb = eng.submit(st, rec, y)
            for e in fb["eventos"]:
                if e.startswith("kc_dominado:"):
                    decl += 1
                    decl_ok += int(s["L"][e.split(":", 1)[1]])
    return {"pct_zona": float(np.mean(zona)), "regret": float(np.mean(regret)),
            "decl": decl, "decl_ok": decl_ok, "dominios_est": decl / N_EST}


def evaluar(params):
    r = [jugar(params, 200 + s) for s in range(N_SEM)]
    decl, ok = sum(x["decl"] for x in r), sum(x["decl_ok"] for x in r)
    return {"pct_zona": float(np.mean([x["pct_zona"] for x in r])),
            "pct_zona_sd": float(np.std([x["pct_zona"] for x in r])),
            "regret": float(np.mean([x["regret"] for x in r])),
            "precision_dom": ok / decl if decl else float("nan"),
            "dominios_est": float(np.mean([x["dominios_est"] for x in r]))}


def elegir(filas):
    """Maximiza pct_zona con precision_dom >= MIN_PREC. Las configuraciones a menos de 1 desviacion de la
    mejor cuentan como EMPATE (diferencias de ruido) y se desempatan por velocidad de dominio (dominios/est)."""
    ok = [f for f in filas if f["precision_dom"] >= MIN_PREC] or filas
    top = max(ok, key=lambda f: f["pct_zona"])
    empatadas = [f for f in ok if f["pct_zona"] >= top["pct_zona"] - top["pct_zona_sd"]]
    elegida = max(empatadas, key=lambda f: f["dominios_est"])
    elegida["_empatadas"] = len(empatadas)
    return elegida


def linea(f, claves):
    cfg = "  ".join(f"{k}={f[k]}" for k in claves)
    return (f"{cfg:<44} zona={f['pct_zona']:.1%}±{f['pct_zona_sd']:.1%}  regret={f['regret']:.3f}  "
            f"prec_dom={f['precision_dom']:.1%}  dominios/est={f['dominios_est']:.2f}")


def main():
    t0 = time.time()
    P = EngineParams.load(AQUI / "params" / "engine_params.json")
    print(f"{N_EST} estudiantes x {PASOS} preguntas x {N_SEM} semillas por configuracion. "
          f"Actual: {P.hyper}\n")

    print("ETAPA 1: alpha x w_zpd")
    f1 = []
    for a, w in itertools.product(GRID_1["alpha"], GRID_1["w_zpd"]):
        f1.append({"alpha": a, "w_zpd": w, **evaluar(con_hyper(P, alpha=a, w_zpd=w))})
        print(" ", linea(f1[-1], ["alpha", "w_zpd"]))
    m1 = elegir(f1)
    print(f"-> elegida etapa 1: alpha={m1['alpha']}, w_zpd={m1['w_zpd']}  "
          f"({m1['_empatadas']} de {len(f1)} configuraciones empatan dentro del ruido)  [{time.time() - t0:.0f}s]\n")

    print("ETAPA 2: umbral de dominio x regla del jefe (con la mejor etapa 1)")
    f2 = []
    for th, (bl, bp) in itertools.product(GRID_2["mastery_threshold"], GRID_2["boss"]):
        p2 = con_hyper(P, alpha=m1["alpha"], w_zpd=m1["w_zpd"], mastery_threshold=th, boss_len=bl, boss_pass=bp)
        f2.append({"umbral": th, "jefe": f"{bp}/{bl}", **evaluar(p2)})
        print(" ", linea(f2[-1], ["umbral", "jefe"]))
    m2 = elegir(f2)
    print(f"-> elegida etapa 2: umbral={m2['umbral']}, jefe={m2['jefe']}  "
          f"({m2['_empatadas']} de {len(f2)} configuraciones empatan dentro del ruido)  [{time.time() - t0:.0f}s]\n")

    base = next((f for f in f2 if f["umbral"] == 0.85 and f["jefe"] == "2/3"), None)
    print("=" * 70)
    print(f"Mejor:   alpha={m1['alpha']}  w_zpd={m1['w_zpd']}  umbral={m2['umbral']}  jefe={m2['jefe']}  "
          f"-> zona {m2['pct_zona']:.1%}, prec_dom {m2['precision_dom']:.1%}, dominios/est {m2['dominios_est']:.2f}")
    if base:
        print(f"Actual*: alpha=0.3  w_zpd=1.0  umbral=0.85  jefe=2/3  "
              f"-> zona {base['pct_zona']:.1%}, prec_dom {base['precision_dom']:.1%}, dominios/est {base['dominios_est']:.2f}"
              "   (*con el alpha/w_zpd de la etapa 1)")
    json.dump({"etapa1": f1, "etapa2": f2, "mejor": {"alpha": m1["alpha"], "w_zpd": m1["w_zpd"],
               "mastery_threshold": m2["umbral"], "jefe": m2["jefe"]}, "criterio": f"max pct_zona con precision_dom>={MIN_PREC}"},
              open(AQUI / "params" / "grid_motor.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print(f"\nListo en {time.time() - t0:.0f}s. Detalle: params/grid_motor.json")


if __name__ == "__main__":
    main()
