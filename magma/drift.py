"""Мониторинг дрейфа переходных вероятностей в рантайме (шаг Ш7 МАГМА).

Детектор работает на уровне КАЛИБРОВОЧНЫХ ГРУПП (наблюдаемых исходов
операций агентов), а не отдельных строк матрицы: исходы всех переходов
группы пулируются, что даёт статистическую мощность даже для редко
посещаемых состояний. Для каждой группы в скользящем окне считается
бинарная статистика хи-квадрат:

    chi2 = (o1 - e1)^2 / e1 + (o0 - e0)^2 / e0,  e1 = n * p_hat,

порог - квантиль chi2(1) уровня alpha (аппроксимация Уилсона-Хилферти).
Превышение - сигнал дрейфа группы и триггер её перекалибровки.
"""
import math
import random
from collections import deque
from typing import Callable, Dict, List, Optional, Tuple

Z_Q = {0.95: 1.6449, 0.99: 2.3263, 0.999: 3.0902, 0.90: 1.2816, 0.975: 1.9600}


def chi2_quantile1(alpha: float) -> float:
    """Квантиль хи-квадрат с 1 ст.с. уровня 1-alpha (Уилсон-Хилферти)."""
    z = Z_Q.get(round(1 - alpha, 4))
    if z is None:                       # общий случай через нормальную квантиль
        z = 3.0902 if alpha <= 0.001 else 2.5758 if alpha <= 0.01 else 1.96
    t = 1.0 - 2.0 / 9.0 + z * math.sqrt(2.0 / 9.0)
    return t ** 3


class GroupDriftDetector:
    """Детектор дрейфа по калибровочным группам.

    mapper(s, t) -> (group, outcome 0/1) или None (переход не наблюдается).
    """

    def __init__(self, p_hat_groups: Dict[str, float],
                 mapper: Callable[[str, str], Optional[Tuple[str, int]]],
                 window: int = 400, alpha: float = 0.01, min_obs: int = 25,
                 cooldown: int = 200):
        self.p = dict(p_hat_groups)
        self.mapper = mapper
        self.window = deque(maxlen=window)
        self.alpha = alpha
        self.min_obs = min_obs
        self.cooldown = cooldown
        self.n_seen = 0
        self.alarms: List[Tuple[int, str, float]] = []
        self._last_alarm: Dict[str, int] = {}

    def observe(self, s: str, t: str) -> List[Tuple[str, float]]:
        self.n_seen += 1
        go = self.mapper(s, t)
        if go is not None:
            self.window.append(go)
        if self.n_seen % 25:
            return []
        return self.test()

    def test(self) -> List[Tuple[str, float]]:
        cnt: Dict[str, List[int]] = {}
        for g, o in self.window:
            c = cnt.setdefault(g, [0, 0])
            c[o] += 1
        hits = []
        crit = chi2_quantile1(self.alpha)
        for g, (o0, o1) in cnt.items():
            n = o0 + o1
            if g not in self.p or n < self.min_obs:
                continue
            e1 = n * self.p[g]
            e0 = n - e1
            if e1 < 5 or e0 < 5:
                continue
            chi2 = (o1 - e1) ** 2 / e1 + (o0 - e0) ** 2 / e0
            if chi2 > crit and self.n_seen - self._last_alarm.get(g, -10 ** 9) > self.cooldown:
                self._last_alarm[g] = self.n_seen
                self.alarms.append((self.n_seen, g, chi2))
                hits.append((g, chi2))
        return hits


def z1_outcome_map(s: str, t: str) -> Optional[Tuple[str, int]]:
    """Карта исходов операции для цепи Z1 (по именам состояний)."""
    if s.startswith("draft"):
        return ("pd_C", 1 if t.endswith("_C") else 0)
    if s.startswith("verify"):
        if s.endswith("_C"):
            return ("v_passC", 1 if t == "G_OK" else 0)
        return ("v_catchW", 1 if t != "G_BAD" else 0)
    if s.startswith("revise"):
        if s.endswith("_C"):
            return ("keepC", 1 if t.endswith("_C") else 0)
        return ("fixW", 1 if t.endswith("_C") else 0)
    return None


def drift_experiment(build_chain, pv_base: Dict, pv_drift: Dict, seed: int,
                     mapper: Callable, p_hat_groups: Dict[str, float],
                     runs_pre: int = 400, runs_post: int = 400,
                     window: int = 400, alpha: float = 0.01) -> Dict:
    """Имитация рантайма: runs_pre прогонов на pv_base, затем дрейф к pv_drift."""
    rng = random.Random(seed)
    ch_base = build_chain(pv_base)
    ch_drift = build_chain(pv_drift)
    det = GroupDriftDetector(p_hat_groups, mapper, window=window, alpha=alpha,
                             cooldown=window // 2)

    first_alarm = None
    pre_alarms: List[Tuple[int, str, float]] = []
    post_alarms: List[Tuple[int, str, float]] = []

    def run(chain, tag):
        nonlocal first_alarm
        s = chain.start
        steps = 0
        while s not in chain.absorbing and steps < 500:
            x = rng.random()
            acc = 0.0
            nxt = s
            for t, p in chain.P[s].items():
                acc += p
                if x <= acc:
                    nxt = t
                    break
            hits = det.observe(s, nxt)
            if hits and tag == "pre":
                pre_alarms.extend((det.n_seen, g, c) for g, c in hits)
            if hits and tag == "post":
                post_alarms.extend((det.n_seen, g, c) for g, c in hits)
                if first_alarm is None:
                    first_alarm = (det.n_seen, hits[0][0])
            s = nxt
            steps += 1

    for _ in range(runs_pre):
        run(ch_base, "pre")
    trans_pre = det.n_seen
    for _ in range(runs_post):
        run(ch_drift, "post")
    delay = (first_alarm[0] - trans_pre) if first_alarm else None
    mean_tpr = det.n_seen / max(1, runs_pre + runs_post)
    return dict(transitions_pre=trans_pre, transitions_total=det.n_seen,
                first_alarm_at=first_alarm[0] if first_alarm else None,
                first_alarm_group=first_alarm[1] if first_alarm else None,
                detection_delay_transitions=delay,
                detection_delay_runs=(delay / mean_tpr) if delay is not None else None,
                mean_transitions_per_run=mean_tpr,
                false_alarms_pre=len(pre_alarms),
                pre_alarm_groups=sorted({g for _, g, _ in pre_alarms}),
                post_alarm_groups=sorted({g for _, g, _ in post_alarms}),
                post_alarms_total=len(post_alarms),
                first_alarm_per_group={g: min(t for t, gg, _ in post_alarms if gg == g) - trans_pre
                                       for g in sorted({g for _, g, _ in post_alarms})},
                window=window, alpha=alpha,
                detected=first_alarm is not None)
