"""Единые марковские модели и политики для живого эксперимента."""
import random

from .chain import Chain, wilson_ci

OK, BAD, FAIL, ESC = "G_OK", "G_BAD", "FAIL", "ESC"
REVISION_GROUPS = ("p0", "accept_c", "catch_w", "keep_c", "fix_w", "q1")
QA_GROUPS = ("find0", "find1", "find2", "find3", "find4", "find5",
             "j_suff", "j_prem", "ans5", "fc_accept_c", "fc_catch_w", "q1")
GROUPS = {"Z1": REVISION_GROUPS, "Z2": REVISION_GROUPS, "Z3": QA_GROUPS}
TITLES = {
    "Z1": "Структурированный технический раздел с верификацией",
    "Z2": "Генерация кода с открытыми и скрытыми тестами",
    "Z3": "Многошаговый вопрос-ответ с поиском свидетельств",
}
BUDGETS = {"Z1": 250000, "Z2": 12000, "Z3": 25000}


def candidates(task_key):
    base = [dict(arch="A1"), dict(arch="A2")]
    if task_key == "Z3":
        return base + [dict(arch="A4", R=r, esc=bool(e))
                       for r in (1, 2, 3, 4) for e in (0, 1)]
    return base + [dict(arch="A4", m=m, esc=bool(e))
                   for m in (1, 2, 3) for e in (0, 1)]


def fixed_a3(task_key):
    return dict(arch="A3", R=3, esc=False) if task_key == "Z3" else dict(arch="A3", m=2, esc=False)


def policy_label(task_key, policy):
    arch = policy["arch"]
    if arch == "A1":
        return "один вызов"
    if arch == "A2":
        return "верификация без исправления"
    if task_key == "Z3":
        base = "%d %s" % (policy["R"], "раунд" if policy["R"] == 1 else "раунда")
        base += " поиска"
    else:
        base = "%d %s" % (policy["m"], "исправление" if policy["m"] == 1 else "исправления")
    if arch == "A3":
        return base + ", без эскалации"
    return base + (", с эскалацией" if policy.get("esc") else ", без эскалации")


def parameter_vector(task_key, counts):
    out = {}
    missing = []
    for group in GROUPS[task_key]:
        detail = counts.get(group, {"s": 0, "n": 0})
        n, s = detail["n"], detail["s"]
        if n <= 0:
            missing.append(group)
            continue
        out[group] = (s + 1.0) / (n + (6.0 if group.startswith("find") else 2.0))
    if task_key == "Z3":
        out.update(ans0=0.0, ans1=0.0, ans2=0.0, ans3=0.0, ans4=0.0)
    if missing:
        raise ValueError("не оценены параметры: " + ", ".join(missing))
    return out


def _cost(costs, operation):
    if operation not in costs:
        raise ValueError("не измерена стоимость операции " + operation)
    return costs[operation]


def _finish(states, transitions, absorbing, start, costs):
    for terminal in absorbing:
        transitions[terminal] = {terminal: 1.0}
    states = states + [terminal for terminal in absorbing if terminal not in states]
    calls = {s: 0 for s in states}
    tokens = {s: 0 for s in states}
    for state, operation in costs.items():
        if state in calls:
            calls[state] = 0 if operation == 0 else 1
            tokens[state] = operation
    return Chain(states, absorbing, start, transitions, calls, tokens)


def _single(policy, pv, costs):
    states = ["single", OK, BAD]
    transitions = {"single": {OK: pv["q1"], BAD: 1.0 - pv["q1"]}}
    return _finish(states, transitions, [OK, BAD], "single", {"single": _cost(costs, "single")})


def _revision(task_key, arch, policy, pv, costs):
    if arch == "A1":
        return _single(policy, pv, costs)
    m = 0 if arch == "A2" else int(policy.get("m", 2))
    esc = arch == "A4" and policy.get("esc", False)
    absorbing = [OK, BAD, FAIL] + ([ESC] if esc else [])
    states = ["generate"]
    transitions = {"generate": {"verify1_C": pv["p0"], "verify1_W": 1.0 - pv["p0"]}}
    state_costs = {"generate": _cost(costs, "generate")}
    for i in range(1, m + 2):
        vc, vw = "verify%d_C" % i, "verify%d_W" % i
        states.extend((vc, vw))
        state_costs[vc] = state_costs[vw] = _cost(costs, "verify")
        terminal = ESC if esc else FAIL
        for state, accept, good in ((vc, pv["accept_c"], True), (vw, 1.0 - pv["catch_w"], False)):
            accepted = OK if good else BAD
            if i <= m:
                rejected = ("revise%d_C" if good else "revise%d_W") % i
            else:
                rejected = terminal
            transitions[state] = {accepted: accept, rejected: 1.0 - accept}
        if i <= m:
            rc, rw = "revise%d_C" % i, "revise%d_W" % i
            states.extend((rc, rw))
            state_costs[rc] = state_costs[rw] = _cost(costs, "revise")
            transitions[rc] = {"verify%d_C" % (i + 1): pv["keep_c"],
                               "verify%d_W" % (i + 1): 1.0 - pv["keep_c"]}
            transitions[rw] = {"verify%d_C" % (i + 1): pv["fix_w"],
                               "verify%d_W" % (i + 1): 1.0 - pv["fix_w"]}
    return _finish(states, transitions, absorbing, "generate", state_costs)


def _qa(arch, policy, pv, costs):
    if arch == "A1":
        return _single(policy, pv, costs)
    rounds = 1 if arch == "A2" else int(policy.get("R", 3))
    esc = arch == "A4" and policy.get("esc", False)
    absorbing = [OK, BAD, FAIL] + ([ESC] if esc else [])
    states, transitions, state_costs = [], {}, {}
    find = [pv["find%d" % i] for i in range(6)]
    find_total = sum(find)
    if find_total <= 0.0:
        raise ValueError("нулевое распределение find")
    find = [p / find_total for p in find]
    answers = [pv["ans0"], pv["ans1"], pv["ans2"], pv["ans3"], pv["ans4"],
               pv["ans5"]]

    def add(state, operation=None):
        if state not in states:
            states.append(state)
        if operation:
            state_costs[state] = _cost(costs, operation)

    for i in range(1, rounds + 1):
        for e in range(6):
            query = "query%d_e%d" % (i, e)
            if not (i == 1 and e > 0):
                add(query, "query")
                row = {}
                if e == 5:
                    target = "answer%d_e5" % i if arch == "A2" else "judge%d_e5" % i
                    row[target] = 1.0
                else:
                    for delta, probability in enumerate(find):
                        target_e = min(5, e + delta)
                        if arch == "A2":
                            target = "answer%d_e%d" % (i, target_e)
                        else:
                            target = "judge%d_e%d" % (i, target_e)
                        row[target] = row.get(target, 0.0) + probability
                transitions[query] = row
            judge = "judge%d_e%d" % (i, e)
            answer = "answer%d_e%d" % (i, e)
            if arch != "A2":
                add(judge, "judge")
                if i == rounds:
                    transitions[judge] = {answer: 1.0}
                else:
                    sufficient = pv["j_suff"] if e == 5 else pv["j_prem"]
                    transitions[judge] = {answer: sufficient,
                                          "query%d_e%d" % (i + 1, e): 1.0 - sufficient}
            add(answer, "answer")
            fc_c, fc_w = "fc%d_e%d_C" % (i, e), "fc%d_e%d_W" % (i, e)
            transitions[answer] = {fc_c: answers[e], fc_w: 1.0 - answers[e]}
            add(fc_c, "factcheck")
            add(fc_w, "factcheck")
            terminal = ESC if esc else FAIL
            for state, accept, good in ((fc_c, pv["fc_accept_c"], True),
                                        (fc_w, 1.0 - pv["fc_catch_w"], False)):
                accepted = OK if good else BAD
                rejected = ("query%d_e%d" % (i + 1, e)) if i < rounds else terminal
                transitions[state] = {accepted: accept, rejected: 1.0 - accept}
    return _finish(states, transitions, absorbing, "query1_e0", state_costs)


def build_chain(task_key, arch, policy, pv, costs):
    return _qa(arch, policy, pv, costs) if task_key == "Z3" else _revision(task_key, arch, policy, pv, costs)


def evaluate(task_key, arch, policy, pv, costs, lam=0.25):
    chain = build_chain(task_key, arch, policy, pv, costs)
    p_succ = chain.p_absorb(OK)
    p_defect = chain.p_absorb(BAD)
    p_fail = chain.p_absorb(FAIL)
    p_esc = chain.p_absorb(ESC) if ESC in chain.absorbing else 0.0
    tokens = chain.expected_tokens()
    return dict(arch=arch, policy=policy, label=policy_label(task_key, policy),
                p_succ=p_succ, p_ok=p_succ, p_defect=p_defect, p_fail=p_fail,
                p_esc=p_esc, e_calls=chain.expected_calls(), e_tokens=tokens,
                n_states=len(chain.states), feasible=tokens <= BUDGETS[task_key],
                J=p_succ - lam * tokens / BUDGETS[task_key], chain=chain)


def select_policy(task_key, pv, costs, lam=0.25):
    rows = [evaluate(task_key, row["arch"], row, pv, costs, lam) for row in candidates(task_key)]
    feasible = [row for row in rows if row["feasible"]]
    if not feasible:
        raise ValueError("ни одна политика не укладывается в бюджет")
    best = max(feasible, key=lambda row: (row["J"], -row["p_defect"], -row["p_fail"], -row["e_tokens"]))
    return best, rows


def posterior_interval(task_key, arch, policy, counts, costs, samples=500, seed=1, lam=0.25):
    rng = random.Random(seed)
    groups = GROUPS[task_key]
    values = []
    for _ in range(samples):
        pv = {}
        for group in groups:
            detail = counts[group]
            if detail["n"] <= 0:
                raise ValueError("пустая калибровочная группа " + group)
            if not group.startswith("find"):
                pv[group] = rng.betavariate(detail["s"] + 1.0, detail["n"] - detail["s"] + 1.0)
        if task_key == "Z3":
            draws = [rng.gammavariate(counts["find%d" % k]["s"] + 1.0, 1.0) for k in range(6)]
            total = sum(draws)
            for k in range(6):
                pv["find%d" % k] = draws[k] / total
            pv.update(ans0=0.0, ans1=0.0, ans2=0.0, ans3=0.0, ans4=0.0)
        values.append(evaluate(task_key, arch, policy, pv, costs, lam)["p_succ"])
    values.sort()
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


def group_detail(successes, total, multinomial=False):
    denominator = total + (6.0 if multinomial else 2.0)
    return dict(s=int(successes), n=int(total),
                p_hat=((successes + 1.0) / denominator) if total else None,
                ci=wilson_ci(successes, total) if total and not multinomial else None)
