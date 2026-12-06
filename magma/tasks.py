"""Спецификации задач Z1-Z3, архитектуры A1-A4 и политики маршрутизации.

Каждая задача задаётся набором НАБЛЮДАЕМЫХ параметров (obs) - вероятностей
исходов операций агентов, которые измеряются калибровочными пробами
(в имитационном режиме разыгрываются из «истинных» значений, в live-режиме
измеряются на реальной БЯМ через Ollama).

Архитектуры (едины для всех задач):
  A1 - одиночный агент (один вызов, самопроверка в промпте);
  A2 - фиксированный конвейер без верификации;
  A3 - конвейер с верификатором и фиксированной политикой ретраев
       (m=2, без эскалации; исчерпание - приёмка «как есть» либо отказ);
  A4 - МАГМА: та же база, но политика (глубина ретраев, эскалация,
       альтернативные ветки, лимиты) выбирается MDP-слоем по
       КАЛИБРОВАННОЙ матрице до развёртывания, с бюджетным ограничением.

Абсорбирующие состояния: G_OK - успех; G_BAD - принятый, но ошибочный
результат (скрытый дефект); FAIL - отказ/исчерпание бюджета;
ESC_* - эскалация к эксперту (успех взвешивается долей p_expert).
"""
from typing import Dict, List

from .chain import Chain

G_OK, G_BAD, FAIL = "G_OK", "G_BAD", "FAIL"

# --------------------------------------------------------------------------- Z1
Z1_TRUE = dict(
    # наблюдаемые параметры (калибровочные группы)
    pd_C=0.68,        # черновик истинно корректен после «план+черновик»
    v_passC=0.90,     # верификатор пропускает корректный черновик
    v_catchW=0.80,    # верификатор ловит ошибочный черновик
    keepC=0.90,       # правка сохраняет корректный черновик
    fixW=0.65,        # правка исправляет ошибочный черновик
    replan_fixW=0.78, # перепланирование исправляет ошибочный черновик
    q1=0.45,          # одиночный агент: доля истинно корректных результатов
    # служебные (не входят в цепь; взвешивают эскалацию в отчёте)
    expert_C=0.95, expert_W=0.90,
)
Z1_COST = dict(plan=(1, 600), draft=(1, 1500), verify=(1, 800),
               revise=(1, 1000), replan=(1, 2100), mono=(1, 2600))
Z1_BUDGET = 6000      # токенов на экземпляр задачи (проектное ограничение)
Z1_GROUPS = ["pd_C", "v_passC", "v_catchW", "keepC", "fixW", "replan_fixW", "q1"]


def z1_chain(arch: str, policy: Dict, pv: Dict) -> Chain:
    """Цепь задачи Z1 «генерация раздела документа с верификацией»."""
    c = Z1_COST
    if arch == "A1":
        P = {"mono": {G_OK: pv["q1"], G_BAD: 1 - pv["q1"]},
             G_OK: {G_OK: 1.0}, G_BAD: {G_BAD: 1.0}}
        return Chain(["mono", G_OK, G_BAD], [G_OK, G_BAD], "mono", P,
                     calls={"mono": 1}, tokens={"mono": c["mono"][1]})
    if arch == "A2":
        P = {"plan": {"draft1": 1.0},
             "draft1": {G_OK: pv["pd_C"], G_BAD: 1 - pv["pd_C"]},
             G_OK: {G_OK: 1.0}, G_BAD: {G_BAD: 1.0}}
        return Chain(["plan", "draft1", G_OK, G_BAD], [G_OK, G_BAD], "plan", P,
                     calls={"plan": 1, "draft1": 1},
                     tokens={"plan": c["plan"][1], "draft1": c["draft"][1]})
    # A3 / A4
    m = policy["m"]                       # максимум итераций правки
    esc = policy.get("esc", False)        # эскалация при исчерпании
    replan = policy.get("replan", False)  # перепланирование при повторном отказе
    states = ["plan", "draft1"]
    P: Dict[str, Dict[str, float]] = {"plan": {"draft1": 1.0},
                                      "draft1": {}}
    P["draft1"] = {"verify1_C": pv["pd_C"], "verify1_W": 1 - pv["pd_C"]}
    calls = {"plan": 1, "draft1": 1}
    tokens = {"plan": c["plan"][1], "draft1": c["draft"][1]}
    absorbing = [G_OK, G_BAD] + ([  "ESC_C", "ESC_W"] if esc else [])
    for i in range(1, m + 2):             # i - номер раунда черновика
        vc, vw = "verify%d_C" % i, "verify%d_W" % i
        states += [vc, vw]
        calls[vc] = calls[vw] = 1
        tokens[vc] = tokens[vw] = c["verify"][1]
        if i <= m:
            P[vc] = {G_OK: pv["v_passC"], "revise%d_C" % i: 1 - pv["v_passC"]}
            P[vw] = {G_BAD: 1 - pv["v_catchW"], "revise%d_W" % i: pv["v_catchW"]}
        else:                             # исчерпание лимита правок
            if esc:                       # вердикт есть, но правок не осталось
                P[vc] = {G_OK: pv["v_passC"], "ESC_C": 1 - pv["v_passC"]}
                P[vw] = {G_BAD: 1 - pv["v_catchW"], "ESC_W": pv["v_catchW"]}
            else:                         # A3: приёмка «как есть»
                P[vc] = {G_OK: 1.0}
                P[vw] = {G_BAD: 1.0}
        if i <= m:
            rc, rw = "revise%d_C" % i, "revise%d_W" % i
            states += [rc, rw]
            calls[rc] = 1
            tokens[rc] = c["revise"][1]
            P[rc] = {"verify%d_C" % (i + 1): pv["keepC"],
                     "verify%d_W" % (i + 1): 1 - pv["keepC"]}
            use_replan = replan and i >= 1
            calls[rw] = 1
            tokens[rw] = c["replan"][1] if use_replan else c["revise"][1]
            pfix = pv["replan_fixW"] if use_replan else pv["fixW"]
            P[rw] = {"verify%d_C" % (i + 1): pfix,
                     "verify%d_W" % (i + 1): 1 - pfix}
    for a in absorbing:
        P[a] = {a: 1.0}
    return Chain(states + absorbing, absorbing, "plan", P, calls, tokens)


Z1_CANDIDATES = [dict(m=m, esc=e, replan=r)
                 for m in (1, 2, 3) for e in (0, 1) for r in (0, 1)]
Z1_A3 = dict(m=2, esc=0, replan=0)

# --------------------------------------------------------------------------- Z2
Z2_TRUE = dict(
    impl_C=0.55,        # реализация истинно корректна
    ff=0.05,            # ложное падение тестов на корректном коде
    catch=0.85,         # тестовый набор ловит реальную ошибку
    fixW=0.60,          # отладка исправляет ошибку
    resolveC=0.90,      # отладка устраняет ложное падение, не сломав код
    regen_resolve=0.97, # перегенерация тестов устраняет ложное падение
    q2=0.35,            # одиночный агент
    expert_C=0.95, expert_W=0.85,
)
Z2_COST = dict(spec=(1, 500), impl=(1, 1800), test=(1, 900),
               debug=(1, 1200), regen=(1, 700), mono=(1, 2800))
Z2_BUDGET = 7000
Z2_GROUPS = ["impl_C", "ff", "catch", "fixW", "resolveC", "regen_resolve", "q2"]


def z2_chain(arch: str, policy: Dict, pv: Dict) -> Chain:
    """Цепь задачи Z2 «генерация кода с автотестами»."""
    c = Z2_COST
    if arch == "A1":
        P = {"mono": {G_OK: pv["q2"], G_BAD: 1 - pv["q2"]},
             G_OK: {G_OK: 1.0}, G_BAD: {G_BAD: 1.0}}
        return Chain(["mono", G_OK, G_BAD], [G_OK, G_BAD], "mono", P,
                     calls={"mono": 1}, tokens={"mono": c["mono"][1]})
    if arch == "A2":
        P = {"spec": {"impl1": 1.0},
             "impl1": {G_OK: pv["impl_C"], G_BAD: 1 - pv["impl_C"]},
             G_OK: {G_OK: 1.0}, G_BAD: {G_BAD: 1.0}}
        return Chain(["spec", "impl1", G_OK, G_BAD], [G_OK, G_BAD], "spec", P,
                     calls={"spec": 1, "impl1": 1},
                     tokens={"spec": c["spec"][1], "impl1": c["impl"][1]})
    m, esc = policy["m"], policy.get("esc", False)
    regen = policy.get("regen", False)
    states = ["spec", "impl1"]
    P = {"spec": {"impl1": 1.0},
         "impl1": {"test1_C": pv["impl_C"], "test1_W": 1 - pv["impl_C"]}}
    calls = {"spec": 1, "impl1": 1}
    tokens = {"spec": c["spec"][1], "impl1": c["impl"][1]}
    absorbing = [G_OK, G_BAD] + (["ESC_C", "ESC_W"] if esc else [])
    for i in range(1, m + 2):
        tc, tw = "test%d_C" % i, "test%d_W" % i
        states += [tc, tw]
        calls[tc] = calls[tw] = 1
        tokens[tc] = tokens[tw] = c["test"][1]
        if i <= m:
            P[tc] = {G_OK: 1 - pv["ff"], "dbg%d_C" % i: pv["ff"]}
            P[tw] = {G_BAD: 1 - pv["catch"], "dbg%d_W" % i: pv["catch"]}
        else:
            if esc:
                P[tc] = {G_OK: 1 - pv["ff"], "ESC_C": pv["ff"]}
                P[tw] = {G_BAD: 1 - pv["catch"], "ESC_W": pv["catch"]}
            else:
                P[tc] = {G_OK: 1.0}
                P[tw] = {G_BAD: 1.0}
        if i <= m:
            dc, dw = "dbg%d_C" % i, "dbg%d_W" % i
            states += [dc, dw]
            calls[dc] = calls[dw] = 1
            if regen:                     # ложные падения - перегенерацией тестов
                tokens[dc] = c["regen"][1]
                P[dc] = {"test%d_C" % (i + 1): pv["regen_resolve"],
                         "test%d_W" % (i + 1): 1 - pv["regen_resolve"]}
            else:
                tokens[dc] = c["debug"][1]
                P[dc] = {"test%d_C" % (i + 1): pv["resolveC"],
                         "test%d_W" % (i + 1): 1 - pv["resolveC"]}
            tokens[dw] = c["debug"][1]
            P[dw] = {"test%d_C" % (i + 1): pv["fixW"],
                     "test%d_W" % (i + 1): 1 - pv["fixW"]}
    for a in absorbing:
        P[a] = {a: 1.0}
    return Chain(states + absorbing, absorbing, "spec", P, calls, tokens)


Z2_CANDIDATES = [dict(m=m, esc=e, regen=r)
                 for m in (1, 2, 3) for e in (0, 1) for r in (0, 1)]
Z2_A3 = dict(m=2, esc=0, regen=0)

# --------------------------------------------------------------------------- Z3
Z3_TRUE = dict(
    find1=0.60,       # раунд поиска добавляет ровно 1 новое свидетельство
    find2=0.15,       # раунд поиска добавляет сразу 2
    j_suff=0.90,      # судья верно признаёт достаточность при e = 3
    j_prem=0.15,      # судья преждевременно признаёт достаточность при e < 3
    ans0=0.10, ans1=0.25, ans2=0.55, ans3=0.92,  # P(верный ответ | e)
    fc_passC=0.85,    # факт-контроль пропускает верный ответ
    fc_catchW=0.70,   # факт-контроль ловит неверный ответ
    deep_bonus1=0.10, # прирост find1 от улучшенного конструктора запросов
    deep_bonus2=0.05,
    q3=0.30,          # одиночный агент (без корпуса)
    expert0=0.50, expert1=0.60, expert2=0.75, expert3=0.90,
)
Z3_COST = dict(analyze=(1, 400), search=(1, 700), search_deep=(1, 1000),
               judge=(1, 300), answer=(1, 1200), fc=(1, 600), mono=(1, 1500))
Z3_BUDGET = 12000
Z3_GROUPS = ["find1", "find2", "j_suff", "j_prem", "ans0", "ans1", "ans2",
             "ans3", "fc_passC", "fc_catchW", "q3"]


def z3_chain(arch: str, policy: Dict, pv: Dict) -> Chain:
    """Цепь задачи Z3 «многошаговый вопрос-ответ с свидетельствами» (нужно e=3).

    Состояния несут номер раунда поиска i и число собранных свидетельств e,
    поэтому бюджет раундов R ограничен строго (защита от бесконечных циклов);
    при исчерпании бюджета: A3 - принудительный ответ / FAIL, A4 - эскалация.
    """
    c = Z3_COST
    ans = [pv["ans0"], pv["ans1"], pv["ans2"], pv["ans3"]]
    if arch == "A1":
        P = {"mono": {G_OK: pv["q3"], G_BAD: 1 - pv["q3"]},
             G_OK: {G_OK: 1.0}, G_BAD: {G_BAD: 1.0}}
        return Chain(["mono", G_OK, G_BAD], [G_OK, G_BAD], "mono", P,
                     calls={"mono": 1}, tokens={"mono": c["mono"][1]})

    deep = bool(policy.get("deep", False)) if arch in ("A3", "A4") else False
    f1 = min(0.95, pv["find1"] + (pv.get("deep_bonus1", 0.0) if deep else 0.0))
    f2 = max(0.0, min(0.95 - f1,
                      pv["find2"] + (pv.get("deep_bonus2", 0.0) if deep else 0.0)))
    f0 = max(0.0, 1.0 - f1 - f2)
    tok_search = c["search_deep"][1] if deep else c["search"][1]

    if arch == "A2":
        # однораундовый поиск -> ответ без судьи и факт-контроля
        states = ["analyze", "search1"] + ["ans_e%d" % e for e in range(3)]
        P = {"analyze": {"search1": 1.0},
             "search1": {"ans_e0": f0, "ans_e1": f1, "ans_e2": f2}}
        calls = {"analyze": 1, "search1": 1}
        tokens = {"analyze": c["analyze"][1], "search1": tok_search}
        for e in range(3):
            a = "ans_e%d" % e
            calls[a] = 1
            tokens[a] = c["answer"][1]
            P[a] = {G_OK: ans[e], G_BAD: 1 - ans[e]}
        absorbing = [G_OK, G_BAD]
        for x in absorbing:
            P[x] = {x: 1.0}
        return Chain(states + absorbing, absorbing, "analyze", P, calls, tokens)

    # A3 / A4: итеративный поиск с судьёй достаточности и факт-контролем
    R = int(policy.get("R", 4))
    esc = bool(policy.get("esc", False))
    states = ["analyze"]
    P = {"analyze": {"search1_e0": 1.0}}
    calls = {"analyze": 1}
    tokens = {"analyze": c["analyze"][1]}
    absorbing = [G_OK, G_BAD, FAIL]
    if esc:
        absorbing += ["ESC_e%d" % e for e in range(4)]

    def add(name, call_cost, tok):
        if name not in P:
            states.append(name)
        calls[name] = call_cost
        tokens[name] = tok

    for i in range(1, R + 1):
        ans_ref = set()
        for e in range(4):
            s = "search%d_e%d" % (i, e)
            add(s, 1, tok_search)
            row = {}
            for d, pr in ((0, f0), (1, f1), (2, f2)):
                if pr <= 0:
                    continue
                tgt = "judge%d_e%d" % (i, min(3, e + d))
                row[tgt] = row.get(tgt, 0.0) + pr
            P[s] = row
            j = "judge%d_e%d" % (i, e)
            add(j, 1, c["judge"][1])
            suff = pv["j_suff"] if e == 3 else pv["j_prem"]
            a_i_e = "ans%d_e%d" % (i, e)
            if i < R:
                cont = "search%d_e%d" % (i + 1, e)
                P[j] = {a_i_e: suff, cont: 1 - suff}
                if suff > 0:
                    ans_ref.add(e)
            else:                          # исчерпан бюджет раундов
                if e == 3:                 # свидетельства собраны - ответ
                    if esc:
                        P[j] = {a_i_e: suff, "ESC_e3": 1 - suff}
                    else:
                        P[j] = {a_i_e: suff, FAIL: 1 - suff}
                    if suff > 0:
                        ans_ref.add(e)
                else:                      # не собраны - A3: принудительный ответ
                    if esc:
                        P[j] = {"ESC_e%d" % e: 1.0}
                    else:
                        P[j] = {a_i_e: 1.0}
                        ans_ref.add(e)
        # ответ и факт-контроль для раунда i
        for e in sorted(ans_ref):
            a = "ans%d_e%d" % (i, e)
            add(a, 1, c["answer"][1])
            fc_c, fc_w = "fcC%d_e%d" % (i, e), "fcW%d_e%d" % (i, e)
            P[a] = {fc_c: ans[e], fc_w: 1 - ans[e]}
            add(fc_c, 1, c["fc"][1])
            add(fc_w, 1, c["fc"][1])
            if i < R:
                retry = "search%d_e%d" % (i + 1, e)
                P[fc_c] = {G_OK: pv["fc_passC"], retry: 1 - pv["fc_passC"]}
                P[fc_w] = {G_BAD: 1 - pv["fc_catchW"], retry: pv["fc_catchW"]}
            else:
                cap = ("ESC_e%d" % e) if esc else FAIL
                P[fc_c] = {G_OK: pv["fc_passC"], cap: 1 - pv["fc_passC"]}
                P[fc_w] = {G_BAD: 1 - pv["fc_catchW"], cap: pv["fc_catchW"]}
    for a in absorbing:
        P[a] = {a: 1.0}
    return Chain(states + absorbing, absorbing, "analyze", P, calls, tokens)


Z3_CANDIDATES = [dict(R=R, esc=e, deep=d)
                 for R in (3, 4, 5, 6) for e in (0, 1) for d in (0, 1)]
Z3_A3 = dict(R=4, esc=0, deep=0)

# ------------------------------------------------------------------ реестр задач
TASKS = {
    "Z1": dict(title="Генерация раздела документа с верификацией",
               true=Z1_TRUE, groups=Z1_GROUPS, budget=Z1_BUDGET,
               build=z1_chain, candidates=Z1_CANDIDATES, a3=Z1_A3,
               esc_states=lambda: ["ESC_C", "ESC_W"],
               esc_w=lambda pv: {"ESC_C": pv["expert_C"], "ESC_W": pv["expert_W"]}),
    "Z2": dict(title="Генерация кода с автоматическими тестами",
               true=Z2_TRUE, groups=Z2_GROUPS, budget=Z2_BUDGET,
               build=z2_chain, candidates=Z2_CANDIDATES, a3=Z2_A3,
               esc_states=lambda: ["ESC_C", "ESC_W"],
               esc_w=lambda pv: {"ESC_C": pv["expert_C"], "ESC_W": pv["expert_W"]}),
    "Z3": dict(title="Многошаговый вопрос-ответ с поиском свидетельств",
               true=Z3_TRUE, groups=Z3_GROUPS, budget=Z3_BUDGET,
               build=z3_chain, candidates=Z3_CANDIDATES, a3=Z3_A3,
               esc_states=lambda: ["ESC_e0", "ESC_e1", "ESC_e2", "ESC_e3"],
               esc_w=lambda pv: {("ESC_e%d" % e): pv["expert%d" % e]
                                 for e in range(4)}),
}


def build(task_key: str, arch: str, policy: Dict, pv: Dict) -> Chain:
    return TASKS[task_key]["build"](arch, policy, pv)


def success_total(task_key: str, chain: Chain, pv: Dict) -> float:
    """P(успех) с учётом исхода эскалации к эксперту."""
    p = chain.p_absorb(G_OK)
    w = TASKS[task_key]["esc_w"](pv)
    for s, ws in w.items():
        p += ws * chain.p_absorb(s)
    return p


def defect_rate(chain: Chain) -> float:
    return chain.p_absorb(G_BAD)


def policy_label(task_key: str, pol: Dict) -> str:
    if task_key in ("Z1", "Z2"):
        base = "m=%d" % pol["m"]
    else:
        base = "R=%d" % pol["R"]
    flags = [k for k in ("esc", "replan", "regen", "deep") if pol.get(k)]
    return base + ("+" + "+".join(flags) if flags else "")
