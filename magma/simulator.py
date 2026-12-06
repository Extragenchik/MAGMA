"""Имитатор Монте-Карло выполнения цепей Маркова (проверка аналитики)."""
import random
from typing import Dict, List

from .chain import Chain, wilson_ci


def simulate_chain(chain: Chain, n_runs: int, seed: int) -> Dict:
    """n_runs независимых прогонов; возврат агрегатов по исходам и затратам."""
    rng = random.Random(seed)
    counts: Dict[str, int] = {}
    calls_sum = tokens_sum = steps_sum = 0
    calls_list: List[int] = []
    max_steps = 4 * (len(chain.states) + 8)
    hit_limit = 0
    for _ in range(n_runs):
        s = chain.start
        steps = calls = tokens = 0
        while s not in chain.absorbing:
            if steps > max_steps:
                hit_limit += 1
                s = "LIMIT"
                break
            row = chain.P[s]
            x = rng.random()
            acc = 0.0
            nxt = s
            for t, p in row.items():
                acc += p
                if x <= acc:
                    nxt = t
                    break
            calls += chain.calls.get(s, 0)
            tokens += chain.tokens.get(s, 0)
            steps += 1
            s = nxt
        counts[s] = counts.get(s, 0) + 1
        calls_sum += calls
        tokens_sum += tokens
        steps_sum += steps
        calls_list.append(calls)
    out = {"n": n_runs, "counts": counts, "hit_limit": hit_limit,
           "mean_calls": calls_sum / n_runs, "mean_tokens": tokens_sum / n_runs,
           "mean_steps": steps_sum / n_runs}
    calls_list.sort()
    out["p95_calls"] = calls_list[int(0.95 * (n_runs - 1))]
    for a in list(chain.absorbing) + ["LIMIT"]:
        k = counts.get(a, 0)
        out["P[%s]" % a] = k / n_runs
        out["CI[%s]" % a] = wilson_ci(k, n_runs)
    return out


def simulate_success(task: dict, chain: Chain, n_runs: int, seed: int,
                     pv_true: Dict) -> Dict:
    """То же + P(успех) с учётом исхода эскалации (взвешивание p_expert)."""
    res = simulate_chain(chain, n_runs, seed)
    w = task["esc_w"](pv_true)
    k_ok = res["counts"].get("G_OK", 0)
    k_esc_ok = 0.0
    for s, ws in w.items():
        k_esc_ok += ws * res["counts"].get(s, 0)
    p = (k_ok + k_esc_ok) / res["n"]
    res["P_success"] = p
    # приближённый CI: биномиальный для (k_ok + округлённый эскалационный вклад)
    res["CI_success"] = wilson_ci(int(round(k_ok + k_esc_ok)), res["n"])
    res["P_defect"] = res["counts"].get("G_BAD", 0) / res["n"]
    res["P_escalation"] = sum(res["counts"].get(s, 0) for s in w) / res["n"]
    return res
