import copy
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAPIDO = "--rapido" in sys.argv
SOLO_MOTOR = "--solo-motor" in sys.argv
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
sys.argv = sys.argv[:1] + ARGS[:1]          

import calibrate as cal  

sys.argv = sys.argv[:1]                      
import evaluate as ev  # noqa: E402
from agli_engine import EngineParams  # noqa: E402
from scipy.stats import f_oneway  # noqa: E402

AQUI = Path(__file__).resolve().parent


GRILLA_BKT = {"n_restarts": [5, 10, 20], "max_iter": [100, 300]}
GRILLA_IRT = {"sd_b": [0.25, 0.5, 1.0, 2.0], "sd_loga": [0.1, 0.3, 0.6]}
GRILLA_MOTOR = {"alpha": [0.0, 0.15, 0.3, 0.6, 1.0],
                "target_prob": [0.65, 0.72, 0.80],
                "mastery_threshold": [0.80, 0.85, 0.90]}
if RAPIDO:
    GRILLA_MOTOR = {"alpha": [0.0, 0.3, 1.0], "target_prob": [0.65, 0.72, 0.80],
                    "mastery_threshold": [0.80, 0.85]}
SIM_ESTUDIANTES = 60 if RAPIDO else 120
SIM_PASOS = 40
SIM_SEMILLAS = [1, 2, 3] if RAPIDO else [1, 2, 3, 4, 5]
ACTUALES = {"alpha": 0.3, "target_prob": 0.72, "mastery_threshold": 0.85}   # HYPER de calibrate.py


def combinaciones(grilla):
    claves = list(grilla)
    for valores in itertools.product(*grilla.values()):
        yield dict(zip(claves, valores))


def items_de(banco, a, b, sd):
    return {q: {"id": q, "kc": k, "dificultad": int(d), "a": float(a[j]), "b": float(b[j]),
                "sd_b": float(sd[j])}
            for j, (q, k, d) in enumerate(zip(banco["id"], banco["eje_tematico"], banco["dificultad"]))}


def tabla(filas, orden, asc=True):
    return pd.DataFrame(filas).sort_values(orden, ascending=asc).reset_index(drop=True)



def grilla_modelos():
    df, banco = cal.cargar()
    kcs = sorted(banco["eje_tematico"].unique())
    train = df[df.split == "train"]
    val = df[df.split == "predict"]      
    test = df[df.split == "test"]         


    bkt_base, _ = cal.calibrar_bkt(train, kcs)
    a, b, sd, *_ = cal.calibrar_irt(train, banco)
    items_base = items_de(banco, a, b, sd)

    print(f"\n[1/3] BKT: {len(list(combinaciones(GRILLA_BKT)))} combinaciones (validación = predict)")
    filas_bkt = []
    for c in combinaciones(GRILLA_BKT):
        t0 = time.perf_counter()
        bkt, rep = cal.calibrar_bkt(train, kcs, n_restarts=c["n_restarts"], max_iter=c["max_iter"])
        seg = time.perf_counter() - t0
        rp = cal.replay(val, items_base, bkt)
        m = cal.metricas(rp.y, rp.p_bkt)
        fila = {**c, "loglik_train": round(sum(r["loglik"] for r in rep.values()), 2),
                "logloss_val": round(m["logloss"], 5), "AUC_val": round(m["AUC"], 4),
                "brier_val": round(m["brier"], 5), "tiempo_s": round(seg, 2)}
        filas_bkt.append(fila)
        print(f"  {c} -> logloss {fila['logloss_val']:.5f} | AUC {fila['AUC_val']:.4f} | {seg:.1f} s")
    t_bkt = tabla(filas_bkt, ["logloss_val", "tiempo_s"])
    mejor_bkt = t_bkt.iloc[0]

    print(f"\n[2/3] IRT: {len(list(combinaciones(GRILLA_IRT)))} combinaciones (validación = predict)")
    filas_irt = []
    for c in combinaciones(GRILLA_IRT):
        t0 = time.perf_counter()
        a, b, sd, *_ = cal.calibrar_irt(train, banco, sd_b=c["sd_b"], sd_loga=c["sd_loga"])
        seg = time.perf_counter() - t0
        rp = cal.replay(val, items_de(banco, a, b, sd), bkt_base)
        m = cal.metricas(rp.y, rp.p_irt)
        fila = {**c, "logloss_val": round(m["logloss"], 5), "AUC_val": round(m["AUC"], 4),
                "brier_val": round(m["brier"], 5), "a_rango": [round(a.min(), 2), round(a.max(), 2)],
                "tiempo_s": round(seg, 3)}
        filas_irt.append(fila)
        print(f"  {c} -> logloss {fila['logloss_val']:.5f} | AUC {fila['AUC_val']:.4f}")
    t_irt = tabla(filas_irt, ["logloss_val"])
    mejor_irt = t_irt.iloc[0]

    # Reporte final en TEST con los ganadores
    bkt_g, _ = cal.calibrar_bkt(train, kcs, n_restarts=int(mejor_bkt.n_restarts),
                                max_iter=int(mejor_bkt.max_iter))
    a, b, sd, *_ = cal.calibrar_irt(train, banco, sd_b=float(mejor_irt.sd_b),
                                    sd_loga=float(mejor_irt.sd_loga))
    rp_t = cal.replay(test, items_de(banco, a, b, sd), bkt_g)
    rp_t0 = cal.replay(test, items_base, bkt_base)
    test_rep = {"ganadores": {"BKT": cal.metricas(rp_t.y, rp_t.p_bkt),
                              "IRT": cal.metricas(rp_t.y, rp_t.p_irt)},
                "valores_actuales": {"BKT": cal.metricas(rp_t0.y, rp_t0.p_bkt),
                                     "IRT": cal.metricas(rp_t0.y, rp_t0.p_irt)}}
    return t_bkt, t_irt, test_rep



def grilla_motor():
    base = EngineParams.load(AQUI / "params" / "engine_params.json")
    combos = list(combinaciones(GRILLA_MOTOR))
    print(f"\n[3/3] Motor: {len(combos)} combinaciones x {len(SIM_SEMILLAS)} semillas "
          f"({SIM_ESTUDIANTES} estudiantes simulados x {SIM_PASOS} preguntas)")
    filas, corridas = [], []
    for i, c in enumerate(combos, 1):
        p = copy.deepcopy(base)
        p.hyper.update(c)
        res = [ev.correr("motor_completo", p, SIM_ESTUDIANTES, SIM_PASOS, seed=s) for s in SIM_SEMILLAS]
        prom = lambda k: float(np.mean([r[k] for r in res]))  # noqa: E731
        ee = lambda k: float(np.std([r[k] for r in res], ddof=1) / np.sqrt(len(res)))  # noqa: E731
        fila = {**c,
                "acierto_real": round(prom("acierto_real"), 4),
                "brier_PL_final": round(prom("Brier_P(L)_final"), 5),
                "brier_PL_ee": round(ee("Brier_P(L)_final"), 5),
                "acierto_ee": round(ee("acierto_real"), 4),
                "AUC_PL_final": round(prom("AUC_P(L)_final_vs_dominio_real"), 4),
                "AUC_p_pred": round(prom("AUC_P_predicha_en_el_lazo"), 4),
                "pct_exploracion": round(prom("pct_exploracion"), 4),
                "items_usados": round(prom("items_usados_de_81"), 1),
                "exposicion_max_item": round(prom("exposicion_max_item"), 1),
                "kc_dominados_por_est": round(prom("kc_dominados_por_estudiante"), 3)}
        fila["actual"] = all(abs(c[k] - v) < 1e-9 for k, v in ACTUALES.items())
        filas.append(fila)
        for sem, r in zip(SIM_SEMILLAS, res):
            corridas.append({**c, "semilla": sem, "brier_PL_final": r["Brier_P(L)_final"],
                             "acierto_real": r["acierto_real"]})
        print(f"  {i:>2}/{len(combos)} {c} -> acierto {fila['acierto_real']:.3f} | "
              f"Brier P(L) {fila['brier_PL_final']:.4f} | explora {fila['pct_exploracion']:.3f}")
    t = pd.DataFrame(filas).sort_values("brier_PL_final").reset_index(drop=True)
    cr = pd.DataFrame(corridas)
    # Análisis de sensibilidad por factor
    factores, elegido = {}, {}
    for f in GRILLA_MOTOR:
        if len(GRILLA_MOTOR[f]) < 2:
            elegido[f] = float(ACTUALES[f])
            continue
        res_f = {}
        for met in ("brier_PL_final", "acierto_real"):
            grupos = [g[met].to_numpy() for _, g in cr.groupby(f)]
            F, pval = f_oneway(*grupos)
            medias = cr.groupby(f)[met].agg(["mean", "std", "count"])
            res_f[met] = {"F": round(float(F), 3), "p": round(float(pval), 4),
                          "medias": {str(k): {"media": round(r["mean"], 5),
                                              "ee": round(r["std"] / np.sqrt(r["count"]), 5)}
                                     for k, r in medias.iterrows()}}
        significativo = res_f["brier_PL_final"]["p"] < 0.05
        if significativo:
            elegido[f] = float(cr.groupby(f)["brier_PL_final"].mean().idxmin())
        else:
            elegido[f] = float(ACTUALES[f])
        factores[f] = {**res_f, "efecto_significativo": bool(significativo), "valor_elegido": elegido[f]}
    info = {"n_corridas": int(len(cr)), "factores": factores, "elegido": elegido}
    return t, info


def main():
    t0 = time.perf_counter()
    if SOLO_MOTOR:
        t_bkt = t_irt = pd.DataFrame()
        test_rep, ganadores = {}, {}
    else:
        t_bkt, t_irt, test_rep = grilla_modelos()
        mb, mi = t_bkt.iloc[0], t_irt.iloc[0]
        ganadores = {"MODELO": {"bkt_n_restarts": int(mb.n_restarts), "bkt_max_iter": int(mb.max_iter),
                                "irt_sd_b": float(mi.sd_b), "irt_sd_loga": float(mi.sd_loga)}}
    t_mot, info_mot = grilla_motor()
    ganadores["HYPER"] = info_mot["elegido"]
    rep = {
        "criterios": {
            "BKT_IRT": "menor logloss en el split predict; empate -> menor tiempo",
            "motor": f"ANOVA de una vía por hiperparámetro sobre el Brier de P(L) final "
                     f"({len(SIM_SEMILLAS)} semillas x {SIM_ESTUDIANTES} estudiantes simulados por "
                     "combinación); sin efecto significativo (p >= 0.05) se conserva el valor actual",
            "test": "no se usa para elegir; solo se reporta con los ganadores",
        },
        "ganadores": ganadores,
        "test_final": test_rep,
        "motor_sensibilidad": info_mot,
        "grilla_bkt": t_bkt.to_dict("records"),
        "grilla_irt": t_irt.to_dict("records"),
        "grilla_motor": t_mot.to_dict("records"),
        "tiempo_total_s": round(time.perf_counter() - t0, 1),
    }
    (AQUI / "params" / "reporte_grilla.json").write_text(
        json.dumps(rep, indent=2, ensure_ascii=False, default=str))

    pd.set_option("display.width", 200)
    if not SOLO_MOTOR:
        print("\n=== TOP 3 BKT (predict) ===\n", t_bkt.head(3).to_string(index=False))
        print("\n=== TOP 3 IRT (predict) ===\n", t_irt.head(3).to_string(index=False))
    cols = list(GRILLA_MOTOR) + ["acierto_real", "brier_PL_final", "brier_PL_ee", "AUC_PL_final", "actual"]
    print("\n=== MOTOR: 10 mejores por Brier de P(L) ===\n", t_mot[cols].head(10).to_string(index=False))
    print("\n=== MOTOR: SENSIBILIDAD POR FACTOR (ANOVA) ===")
    for f, d in info_mot["factores"].items():
        b, a = d["brier_PL_final"], d["acierto_real"]
        medias = "  ".join(f"{k}: {v['media']:.4f}±{v['ee']:.4f}" for k, v in b["medias"].items())
        print(f"  {f:<18} Brier P(L) F={b['F']:.2f} p={b['p']:.3f} | acierto F={a['F']:.2f} p={a['p']:.3f}"
              f"  -> {'SIGNIFICATIVO' if d['efecto_significativo'] else 'sin efecto'};"
              f" se usa {d['valor_elegido']}")
        print(f"  {'':<18} medias Brier por nivel: {medias}")
    if test_rep:
        print("\n=== TEST (solo reporte) ===")
    for nombre, d in test_rep.items():
        print(f"  {nombre:<17} BKT AUC {d['BKT']['AUC']:.4f} logloss {d['BKT']['logloss']:.4f} | "
              f"IRT AUC {d['IRT']['AUC']:.4f} logloss {d['IRT']['logloss']:.4f}")
    print("\n=== VALORES GANADORES (copiar en calibrate.py) ===")
    if "MODELO" in ganadores:
        print("MODELO =", ganadores["MODELO"])
    print("HYPER  (actualizar estas claves) =", ganadores["HYPER"])
    print(f"\nTiempo total: {rep['tiempo_total_s']} s  ->  params/reporte_grilla.json")


if __name__ == "__main__":
    main()
