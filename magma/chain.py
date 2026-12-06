"""Абсорбирующая цепь Маркова: представление и замкнуто-форменный анализ.

Модель выполнения многоагентной системы в методологии МАГМА:
  * состояния = объективные конфигурации задачи (этап x скрытое качество);
  * переходы  = исходы операций агентов (вызовов БЯМ);
  * абсорбирующие состояния: успех (G_OK), скрытый дефект (G_BAD),
    отказ/исчерпание бюджета (FAIL), эскалация к эксперту (ESC_*).

Анализ - через решения систем линейных уравнений с матрицей (I - Q),
равносильных фундаментальной матрице N = (I - Q)^-1 [Кемени, Снелл],
но дешевле (O(n^3) на величину, а не O(n^4) на полное обращение):
  * nu = (I-Q)^-1 e_s0    - ожидаемые числа посещений состояний из s0;
  * u  = (I-Q)^-1 r_G     - вероятности достичь абсорбирующего G
                            (r_G[s] = P[s][G], схема первого шага);
  * B  = N R              - вероятности поглощения (по одному решению на
                            каждое абсорбирующее состояние);
  * E[стоимость] = nu . c - скалярное произведение с вектором стоимости;
  * чувствительность: d u_s / d p_ij = nu_i (u_j - u_i).
"""
from typing import Dict, List, Tuple

from . import linalg


class Chain:
    """Цепь Маркова с выделенными абсорбирующими состояниями."""

    def __init__(self, states: List[str], absorbing: List[str], start: str,
                 P: Dict[str, Dict[str, float]],
                 calls: Dict[str, int] = None, tokens: Dict[str, int] = None):
        self.states = list(states)
        self.absorbing = set(absorbing)
        self.start = start
        self.P = {s: dict(row) for s, row in P.items()}
        self.calls = calls or {s: 0 for s in states}
        self.tokens = tokens or {s: 0 for s in states}
        self._validate()
        self._cache = {}

    # ---------------------------------------------------------------- проверка
    def _validate(self):
        if self.start in self.absorbing:
            raise ValueError("стартовое состояние не может быть абсорбирующим")
        for s in self.states:
            row = self.P.get(s)
            if row is None:
                raise ValueError("нет строки переходов для %r" % s)
            total = sum(row.values())
            if s in self.absorbing:
                if abs(total - 1.0) > 1e-9 or row.get(s, 0.0) != 1.0:
                    raise ValueError("абсорбирующее %r: сумма=%r" % (s, total))
            elif abs(total - 1.0) > 1e-6:
                raise ValueError("строка %r не нормирована: сумма=%.6f" % (s, total))
            for t in row:
                if t not in self.P:
                    raise ValueError("переход %r -> %r: нет такого состояния" % (s, t))

    # ------------------------------------------------------------ разбиение
    def _split(self) -> Tuple[List[str], List[str]]:
        if "split" not in self._cache:
            tr = [s for s in self.states if s not in self.absorbing]
            ab = sorted(self.absorbing)
            self._cache["split"] = (tr, ab)
        return self._cache["split"]

    def _iq(self, tr: List[str]) -> List[List[float]]:
        n = len(tr)
        return [[(1.0 if i == j else 0.0) - self.P[tr[i]].get(tr[j], 0.0)
                 for j in range(n)] for i in range(n)]

    def visits(self) -> Dict[str, float]:
        """nu[s] - ожидаемое число посещений s при старте из start.

        nu = e_s0^T N = N^T e_s0, т.е. решаем ТРАНСПОНИРОВАНную систему
        (I - Q)^T nu = e_s0 (в отличие от reach(), где система прямая).
        """
        if "nu" in self._cache:
            return self._cache["nu"]
        tr, _ = self._split()
        i0 = tr.index(self.start)
        e0 = [1.0 if i == i0 else 0.0 for i in range(len(tr))]
        iq = self._iq(tr)
        iqt = [[iq[j][i] for j in range(len(tr))] for i in range(len(tr))]
        nu = linalg.solve(iqt, e0)
        self._cache["nu"] = {s: nu[i] for i, s in enumerate(tr)}
        return self._cache["nu"]

    def reach(self, a: str) -> Dict[str, float]:
        """u[s] = P(поглощение в a | старт из s); схема первого шага."""
        key = ("u", a)
        if key in self._cache:
            return self._cache[key]
        tr, _ = self._split()
        r = [self.P[s].get(a, 0.0) for s in tr]
        u = linalg.solve(self._iq(tr), r)
        out = {s: u[i] for i, s in enumerate(tr)}
        for x in self.absorbing:
            out[x] = 1.0 if x == a else 0.0
        self._cache[key] = out
        return out

    def absorption(self) -> Dict[str, Dict[str, float]]:
        """B[s][a] - вероятность поглощения в a при старте из s."""
        if "B" in self._cache:
            return self._cache["B"]
        _, ab = self._split()
        us = {a: self.reach(a) for a in ab}
        self._cache["B"] = {s: {a: us[a][s] for a in ab}
                            for s in list(us[ab[0]].keys())} if ab else {}
        return self._cache["B"]

    def expected_steps(self) -> float:
        return sum(self.visits().values())

    def expected_calls(self) -> float:
        nu = self.visits()
        return sum(nu[s] * self.calls.get(s, 0) for s in nu)

    def expected_tokens(self) -> float:
        nu = self.visits()
        return sum(nu[s] * self.tokens.get(s, 0) for s in nu)

    def p_absorb(self, a: str, start: str = None) -> float:
        return self.reach(a)[start or self.start]

    # ---------------------------------------------------------- чувствительность
    def sensitivity(self, target: str) -> Dict[Tuple[str, str], float]:
        """d P(поглощение в target | start) / d p_ij = nu_i (u_j - u_i)."""
        u = self.reach(target)
        nu = self.visits()
        out = {}
        for i, row in self.P.items():
            if i in self.absorbing:
                continue
            for j in row:
                out[(i, j)] = nu.get(i, 0.0) * (u[j] - u[i])
        return out


def wilson_ci(k: int, n: int, z: float = 1.959963985) -> Tuple[float, float]:
    """Доверительный интервал Уилсона для доли k/n (по умолчанию 95%)."""
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1.0 + z * z / n
    c = p + z * z / (2 * n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5)
    return ((c - h) / d, (c + h) / d)
