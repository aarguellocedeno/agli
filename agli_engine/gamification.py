from __future__ import annotations

BASE_XP = 100
XP_POR_NIVEL = 600
MULT_MAX = 3.0
P_RACHA_PROTEGIDA = 0.25


def xp_por_acierto(b: float, theta: float, boss: bool = False) -> int:
    mult = min(MULT_MAX, max(1.0, (b - theta) + 1.5))
    return int(BASE_XP * mult * (2 if boss else 1))


def nivel(xp: int) -> int:
    return 1 + xp // XP_POR_NIVEL


def racha_protegida(es_exploracion: bool, p_pred: float) -> bool:
    return es_exploracion or p_pred < P_RACHA_PROTEGIDA
