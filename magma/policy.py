"""MDP-слой МАГМА (шаг Ш5): выбор политики маршрутизации по КАЛИБРОВАННОЙ
матрице переходов до развёртывания системы.

Политика mu - конечный набор управляющих параметров архитектуры
(глубина ретраев, эскалация, альтернативные ветки, лимит раундов).
Каждая политика разворачивается в абсорбирующую цепь, для которой
замкнуто-форменно вычисляются P(успех), E[вызовы], E[токены].

Выбор:  mu* = argmax J(mu) = P_succ(mu) - lambda * E[tok](mu) / B
при ограничении E[tok](mu) <= k_over * B (защита бюджета).
lambda и k_over фиксируются ДО анализа (значения по умолчанию: 0.25 и 1.6).
"""
from typing import Dict, List, Tuple

from . import tasks


def evaluate_policy(task_key: str, policy: Dict, pv: Dict,
                    lam: float = 0.25, k_over: float = 1.6) -> Dict:
    t = tasks.TASKS[task_key]
    ch = tasks.build(task_key, "A4", policy, pv)
    p_succ = tasks.success_total(task_key, ch, pv)
    e_tok = ch.expected_tokens()
    e_calls = ch.expected_calls()
    return dict(policy=policy, label=tasks.policy_label(task_key, policy),
                p_succ=p_succ, e_calls=e_calls, e_tokens=e_tok,
                p_defect=ch.p_absorb("G_BAD"), p_fail=ch.p_absorb("FAIL"),
                feasible=bool(e_tok <= k_over * t["budget"]),
                J=p_succ - lam * e_tok / t["budget"], chain=ch)


def select_policy(task_key: str, pv: Dict, lam: float = 0.25,
                  k_over: float = 1.6) -> Tuple[Dict, List[Dict]]:
    """Полный перебор кандидатов; возврат (лучшая политика, вся таблица)."""
    t = tasks.TASKS[task_key]
    rows = []
    for pol in t["candidates"]:
        r = evaluate_policy(task_key, pol, pv, lam, k_over)
        rows.append(r)
    feas = [r for r in rows if r["feasible"]]
    pool = feas if feas else rows          # если бюджета не хватает ни на что -
    best = max(pool, key=lambda r: (r["J"], -r["e_tokens"]))  # минимум затрат
    return best, rows
