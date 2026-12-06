"""Калибровка переходных вероятностей по пробным прогонам (шаг Ш4 МАГМА).

Каждая калибровочная группа - наблюдаемая вероятность исхода операции
агента (например, «верификатор ловит ошибочный черновик»). В имитационном
режиме исходы проб разыгрываются из «истинных» значений; в live-режиме
измеряются на реальной БЯМ. Оценка - частотная со сглаживанием Дирихле:

    p_hat = (n_success + alpha) / (n_probe + 2 * alpha),  alpha = 1,

что защищает от нулевых/единичных оценок на малых выборках.
"""
import random
from typing import Dict, List, Tuple


def probe_group(rng: random.Random, p_true: float, n_probe: int) -> Tuple[int, int]:
    """Имитация n_probe проб операции с истинной вероятностью успеха p_true."""
    s = sum(1 for _ in range(n_probe) if rng.random() < p_true)
    return s, n_probe


def estimate(successes: int, n: int, alpha: float = 1.0) -> float:
    return (successes + alpha) / (n + 2 * alpha)


def calibrate_simulate(task: dict, seed: int, n_probe: int = 30,
                       alpha: float = 1.0) -> Tuple[Dict[str, float], Dict[str, dict]]:
    """Возвращает (pv_hat, детали: group -> {p_true, s, n, p_hat, |err|})."""
    rng = random.Random(seed)
    pv = dict(task["true"])
    detail = {}
    for g in task["groups"]:
        pt = task["true"][g]
        s, n = probe_group(rng, pt, n_probe)
        ph = estimate(s, n, alpha)
        pv[g] = ph
        detail[g] = dict(p_true=pt, s=s, n=n, p_hat=ph, err=abs(ph - pt))
    return pv, detail


def calibrate_from_counts(counts: Dict[str, List[Tuple[int, int]]],
                          alpha: float = 1.0) -> Dict[str, float]:
    """Калибровка из готовых пар (successes, n) по группам (для live-режима)."""
    out = {}
    for g, pairs in counts.items():
        s = sum(x[0] for x in pairs)
        n = sum(x[1] for x in pairs)
        out[g] = estimate(s, n, alpha)
    return out
