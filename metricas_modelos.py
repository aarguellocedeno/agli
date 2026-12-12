import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_score, recall_score)

sys.argv = sys.argv[:1]
from calibrate import cargar, replay
from agli_engine.bkt_module import BKTParams
from agli_engine.irt_module import sigmoid

AQUI = Path(__file__).resolve().parent
UMBRAL = 0.5


def logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def evaluar(y, p):
    pred = (np.asarray(p) >= UMBRAL).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp),
            "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "precision_acierto": float(precision_score(y, pred, zero_division=0)),
            "recall_acierto": float(recall_score(y, pred, zero_division=0)),
            "n": int(len(y))}


def imprimir(nombre, m):
    print(f"\n{nombre}   accuracy = {m['accuracy']:.1%}   (balanced = {m['balanced_accuracy']:.1%})")
    print("                    Predice FALLA   Predice ACIERTA")
    print(f"  Real FALLA        {m['TN']:>12}   {m['FP']:>15}")
    print(f"  Real ACIERTA      {m['FN']:>12}   {m['TP']:>15}")
    print(f"  precision(acierta) = {m['precision_acierto']:.1%}   recall(acierta) = {m['recall_acierto']:.1%}")


def main():
    P = json.loads((AQUI / "params" / "engine_params.json").read_text(encoding="utf-8"))
    bkt = {k: BKTParams.from_dict(v) for k, v in P["bkt"].items()}
    items = {i["id"]: i for i in P["items"]}
    s = P["stacker"]
    df, _ = cargar()
    rp = replay(df[df.split != "train"], items, bkt)
    rp["p_stack"] = sigmoid(s["w0"] + s["w_irt"] * logit(rp.p_irt) + s["w_bkt"] * logit(rp.p_bkt))
    train_media = float(df[df.split == "train"].correct.mean())

    salida = {"umbral": UMBRAL, "base_siempre_acierta_train": train_media}
    for split, nota in [("test", "datos no vistos (resultado limpio)"),
                        ("predict", "split donde se ajusto el stacker (optimista para BKT+IRT)")]:
        d = rp[rp.split == split]
        mayoritaria = max(d.y.mean(), 1 - d.y.mean())
        print(f"\n{'=' * 64}\nSplit {split.upper()}: {nota}   n = {len(d)}")
        print(f"Referencia: predecir siempre la clase mayoritaria = {mayoritaria:.1%} de accuracy")
        salida[split] = {"referencia_clase_mayoritaria": float(mayoritaria)}
        for nombre, col in [("Solo BKT", "p_bkt"), ("Solo IRT", "p_irt"), ("BKT + IRT", "p_stack")]:
            m = evaluar(d.y, d[col])
            salida[split][nombre] = m
            imprimir(nombre, m)

    (AQUI / "params" / "metricas_modelos.json").write_text(
        json.dumps(salida, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ejes = plt.subplots(1, 3, figsize=(12, 4.2))
        for ax, nombre in zip(ejes, ["Solo BKT", "Solo IRT", "BKT + IRT"]):
            m = salida["test"][nombre]
            mat = np.array([[m["TN"], m["FP"]], [m["FN"], m["TP"]]])
            ax.imshow(mat, cmap="Blues", vmin=0, vmax=mat.max())   # escala desde 0: color comparable entre cuadros
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{mat[i, j]}\n({mat[i, j] / mat[i].sum():.0%} de la fila)", ha="center",
                            va="center", color="white" if mat[i, j] > 0.6 * mat.max() else "black")
            ax.set_xticks([0, 1], ["Predice\nfalla", "Predice\nacierta"])
            ax.set_yticks([0, 1], ["Real\nfalla", "Real\nacierta"])
            ax.set_title(f"{nombre}\naccuracy = {m['accuracy']:.1%}")
        fig.suptitle(f"Matrices de confusion - split test (n = {salida['test']['Solo BKT']['n']}, umbral 0.5)")
        fig.tight_layout()
        ruta = AQUI / "params" / "matrices_confusion.png"
        fig.savefig(ruta, dpi=150)
        print(f"\nFigura guardada en {ruta}")
    except ImportError:
        print("\n(matplotlib no esta instalado: se omite la figura. pip install matplotlib)")

    print(f"Resultados guardados en {AQUI / 'params' / 'metricas_modelos.json'}")


if __name__ == "__main__":
    main()
