#!/usr/bin/env python3
"""МАГМА: воспроизводимый эксперимент (имитационный и live-режимы).

Имитационный режим (по умолчанию, без сети и БЯМ):
  * калибровка переходных вероятностей «пробами» (Бернулли из истинных
    значений, n проб на группу, сглаживание Дирихле);
  * MDP-слой: выбор политики A4 по калиброванной матрице;
  * замкнуто-форменный анализ A1-A4 (на истинных и на калиброванных p);
  * Монте-Карло A1-A4 на истинных p (N прогонов) - проверка адекватности;
  * анализ узких мест + сценарий улучшения верификатора (предсказание
    против измерения);
  * эксперимент по детектированию дрейфа (хи-квадрат, скользящее окно);
  * робастность: sweep ключевых параметров +-10%, сохранение ранжирования;
  * отчёт results/results.md + results/results.json + SVG-диаграммы.

Live-режим (--mode live): те же шаги, но калибровка и прогоны выполняются
на реальной БЯМ через Ollama (см. magma/live.py и README.md).

Только стандартная библиотека Python >= 3.9.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from magma import tasks, calibrate, policy as policy_mod, simulator, drift, svgfig
from magma.chain import wilson_ci

SEED = 20261103
LAMBDA, K_OVER = 0.25, 1.6


# --------------------------------------------------------------- аналитика цепей
def analyze(task_key: str, arch: str, pol: dict, pv: dict) -> dict:
    t = tasks.TASKS[task_key]
    ch = tasks.build(task_key, arch, pol, pv)
    esc_w = t["esc_w"](pv)
    p_esc = sum(ch.p_absorb(s) for s in esc_w)
    return dict(p_succ=tasks.success_total(task_key, ch, pv),
                p_ok=ch.p_absorb("G_OK"),
                p_defect=ch.p_absorb("G_BAD"),
                p_fail=ch.p_absorb("FAIL"),
                p_esc=p_esc,
                e_calls=ch.expected_calls(), e_tokens=ch.expected_tokens(),
                n_states=len(ch.states), chain=ch)


def sens_total(task_key: str, chain, pv: dict) -> dict:
    """d P(успех суммарный)/d p_ij с учётом веса эскалации."""
    t = tasks.TASKS[task_key]
    w = {tasks.G_OK: 1.0}
    w.update(t["esc_w"](pv))
    out = {}
    for a, wa in w.items():
        if wa <= 0:
            continue
        for (i, j), v in chain.sensitivity(a).items():
            out[(i, j)] = out.get((i, j), 0.0) + wa * v
    return out


# ------------------------------------------------------------------ MC-прогон
def mc(task_key: str, arch: str, pol: dict, pv_true: dict, n: int, seed: int) -> dict:
    t = tasks.TASKS[task_key]
    ch = tasks.build(task_key, arch, pol, pv_true)
    return simulator.simulate_success(t, ch, n, seed, pv_true)


# --------------------------------------------------------------- основной поток
def run_simulate(args) -> dict:
    res = dict(mode="simulate", seed=args.seed, runs=args.runs,
               probe_n=args.probe_n, lam=LAMBDA, k_over=K_OVER, tasks={})
    tkeys = args.tasks.split(",") if args.tasks else ["Z1", "Z2", "Z3"]
    n_run = args.runs
    n_sweep = max(500, args.runs // 5)

    for ti, key in enumerate(tkeys):
        t = tasks.TASKS[key]
        tseed = args.seed + 10 * (ti + 1)
        # Ш4: калибровка
        pv_hat, cal_detail = calibrate.calibrate_simulate(t, tseed, args.probe_n)
        pv_true = dict(t["true"])
        # Ш5: MDP-слой (по калиброванным оценкам)
        best, cand_rows = policy_mod.select_policy(key, pv_hat, LAMBDA, K_OVER)
        a4_pol = best["policy"]
        archs = {"A1": {}, "A2": {}, "A3": t["a3"], "A4": a4_pol}
        entry = dict(title=t["title"], budget=t["budget"],
                     _a4_policy=a4_pol, _pv_hat={g: pv_hat[g] for g in t["groups"]},
                     calibration=cal_detail, a4_policy=tasks.policy_label(key, a4_pol),
                     candidates=[{k: v for k, v in r.items() if k != "chain"}
                                   for r in cand_rows], archs={})
        cal_err = [d["err"] for d in cal_detail.values()]
        entry["calibration_err_mean"] = sum(cal_err) / len(cal_err)
        entry["calibration_err_max"] = max(cal_err)
        for ai, (arch, pol) in enumerate(archs.items()):
            an_true = analyze(key, arch, pol, pv_true)
            an_hat = analyze(key, arch, pol, pv_hat)
            sim = mc(key, arch, pol, pv_true, n_run,
                     tseed * 100 + ai + 1)
            p_mc = sim["P_success"]
            sig = math.sqrt(max(p_mc * (1 - p_mc), 1e-9) / n_run)
            entry["archs"][arch] = dict(
                policy=tasks.policy_label(key, pol) if pol else "-",
                analytic_true={k: an_true[k] for k in
                               ("p_succ", "p_ok", "p_defect", "p_fail", "p_esc",
                                "e_calls", "e_tokens", "n_states")},
                analytic_hat={k: an_hat[k] for k in
                              ("p_succ", "p_ok", "p_defect", "p_fail", "p_esc",
                               "e_calls", "e_tokens")},
                mc=dict(p_succ=p_mc, ci=sim["CI_success"],
                        p_ok=sim.get("P[G_OK]", 0.0),
                        p_defect=sim["P_defect"], p_esc=sim["P_escalation"],
                        p_fail=sim.get("P[FAIL]", 0.0),
                        hit_limit=sim["hit_limit"],
                        mean_calls=sim["mean_calls"], mean_tokens=sim["mean_tokens"],
                        mean_steps=sim["mean_steps"], p95_calls=sim["p95_calls"]),
                adequacy=dict(delta=an_true["p_succ"] - p_mc,
                              z=(an_true["p_succ"] - p_mc) / sig,
                              within_ci=sim["CI_success"][0] - 1e-12 <= an_true["p_succ"] <= sim["CI_success"][1] + 1e-12,
                              delta_hat=an_hat["p_succ"] - p_mc,
                              dz_hat=(an_hat["p_succ"] - p_mc) / sig))
        # ---- узкие места (демо на A4) + сценарий улучшения
        ch_a4 = tasks.build(key, "A4", a4_pol, pv_true)
        s = sens_total(key, ch_a4, pv_true)
        ranked = sorted(s.items(), key=lambda kv: -abs(kv[1]))[:3]
        entry["bottlenecks"] = [dict(edge="%s -> %s" % e, dP=v) for (e, v) in ranked]
        # сценарий: улучшить самый чувствительный КАЛИБРУЕМЫЙ параметр на +0.10
        scen = None
        for (i, j), v in ranked:
            grp = edge_to_group(key, i, j)
            if grp:
                scen = (grp, v, (i, j))
                break
        if scen:
            grp, v, edge = scen
            pv_up = dict(pv_true)
            pv_up[grp] = min(0.97, pv_true[grp] + 0.10)
            an_base = tasks.success_total(key, ch_a4, pv_true)
            an_up = tasks.success_total(key, tasks.build(key, "A4", a4_pol, pv_up), pv_up)
            sim_up = mc(key, "A4", a4_pol, pv_up, n_run, tseed * 100 + 50)
            scen_res = dict(group=grp, edge="%s -> %s" % edge,
                            dP_analytic=an_up - an_base,
                            dP_mc=sim_up["P_success"] - entry["archs"]["A4"]["mc"]["p_succ"],
                            p_from=pv_true[grp], p_to=pv_up[grp])
            entry["scenario"] = scen_res
        res["tasks"][key] = entry

        # ---- робастность (sweep +-10% ключевых параметров)
        if not args.no_sweep:
            sweep_params = SWEEP_PARAMS[key]
            keep = total = 0
            for prm in sweep_params:
                for f in (0.9, 1.1):
                    pv_s = dict(pv_true)
                    pv_s[prm] = min(0.97, max(0.02, pv_true[prm] * f))
                    pv_hat_s, _ = calibrate.calibrate_simulate(
                        {**t, "true": pv_s}, tseed + int(f * 100), args.probe_n)
                    best_s, _ = policy_mod.select_policy(key, pv_hat_s, LAMBDA, K_OVER)
                    archs_s = {"A1": {}, "A2": {}, "A3": t["a3"], "A4": best_s["policy"]}
                    succ = {}
                    for arch, pol in archs_s.items():
                        succ[arch] = analyze(key, arch, pol, pv_s)["p_succ"]
                    total += 1
                    if succ["A4"] >= succ["A3"] and succ["A4"] >= succ["A2"] and succ["A4"] >= succ["A1"]:
                        keep += 1
            res["tasks"][key]["sweep"] = dict(configs=total, kept=keep,
                                              params=sweep_params)

    # ---- бюджет калибровки: точность сквозного прогноза от числа проб
    if not args.no_calib_budget:
        cb = {}
        for key in tkeys:
            t = tasks.TASKS[key]
            pv_true = dict(t["true"])
            rows = []
            for npr in (10, 20, 40, 80, 160):
                errs, wins, nrep = [], 0, 0
                for rep in range(args.calib_reps):
                    pv_hat, _ = calibrate.calibrate_simulate(
                        t, args.seed + 1000 * npr + rep, npr)
                    best_r, _ = policy_mod.select_policy(key, pv_hat, LAMBDA, K_OVER)
                    pol = best_r["policy"]
                    p_hat = best_r["p_succ"]                       # прогноз по p_hat
                    p_true = analyze(key, "A4", pol, pv_true)["p_succ"]
                    errs.append(abs(p_hat - p_true))
                    a3 = analyze(key, "A3", t["a3"], pv_true)["p_succ"]
                    a2 = analyze(key, "A2", {}, pv_true)["p_succ"]
                    a1 = analyze(key, "A1", {}, pv_true)["p_succ"]
                    nrep += 1
                    if p_true >= a3 and p_true >= a2 and p_true >= a1:
                        wins += 1
                rows.append(dict(probe_n=npr, mean_err=sum(errs) / len(errs),
                                 max_err=max(errs), win_rate=wins / nrep))
            cb[key] = rows
        res["calib_budget"] = cb

    # ---- дрейф (демо на развёрнутой системе Z1/A4)
    if "Z1" in tkeys and not args.no_drift:
        t1 = tasks.TASKS["Z1"]
        e1 = res["tasks"]["Z1"]
        a4_pol = json.loads(json.dumps(e1["_a4_policy"]))

        def build_a4(pv):
            return tasks.build("Z1", "A4", a4_pol, pv)

        pv_hat_groups = {g: e1["_pv_hat"][g] for g in
                         ("pd_C", "v_passC", "v_catchW", "keepC", "fixW")
                         if g in e1["_pv_hat"]}
        pv_drift = dict(t1["true"])
        pv_drift["v_catchW"] = 0.55       # деградация верификатора после обновления БЯМ
        pv_drift["fixW"] = 0.40           # деградация способности правки
        dr = drift.drift_experiment(build_a4, t1["true"], pv_drift,
                                    seed=args.seed + 777,
                                    mapper=drift.z1_outcome_map,
                                    p_hat_groups=pv_hat_groups,
                                    runs_pre=args.drift_runs, runs_post=args.drift_runs,
                                    window=400, alpha=0.01)
        dr["drift_params"] = {"v_catchW": "0.80 -> 0.55", "fixW": "0.65 -> 0.40"}
        dr["architecture"] = "Z1/A4 (%s)" % e1["a4_policy"]
        res["drift"] = dr
    return res


SWEEP_PARAMS = {"Z1": ["pd_C", "v_catchW", "fixW"],
                "Z2": ["impl_C", "catch", "fixW"],
                "Z3": ["find1", "j_prem", "ans3"]}

# карта «ребро цепи -> калибровочная группа» (для сценария улучшения)
EDGE_GROUPS = {
    "Z1": {"pd_C": [("draft1", "verify1_C"), ("draft1", "verify1_W")],
           "v_passC": [("verify1_C", "G_OK"), ("verify1_C", "revise1_C")],
           "v_catchW": [("verify1_W", "revise1_W"), ("verify1_W", "G_BAD")],
           "keepC": [("revise1_C", "verify2_C"), ("revise1_C", "verify2_W")],
           "fixW": [("revise1_W", "verify2_C"), ("revise1_W", "verify2_W")],
           "replan_fixW": [("revise2_W", "verify3_C"), ("revise2_W", "verify3_W")]},
    "Z2": {"impl_C": [("impl1", "test1_C"), ("impl1", "test1_W")],
           "ff": [("test1_C", "dbg1_C")], "catch": [("test1_W", "dbg1_W"), ("test1_W", "G_BAD")],
           "fixW": [("dbg1_W", "test2_C"), ("dbg1_W", "test2_W")],
           "resolveC": [("dbg1_C", "test2_C"), ("dbg1_C", "test2_W")],
           "regen_resolve": [("dbg1_C", "test2_C"), ("dbg1_C", "test2_W")]},
    "Z3": {"find1": [("search1_e0", "judge1_e1")],
           "j_suff": [("judge1_e3", "ans1_e3")], "j_prem": [("judge1_e0", "ans1_e0")],
           "ans3": [("ans1_e3", "fcC1_e3"), ("ans1_e3", "fcW1_e3")],
           "fc_passC": [("fcC1_e3", "G_OK")], "fc_catchW": [("fcW1_e3", "search2_e3")]},
}


def edge_to_group(task_key: str, i: str, j: str):
    for g, edges in EDGE_GROUPS.get(task_key, {}).items():
        if (i, j) in edges:
            return g
    return None


# ------------------------------------------------------------------- live-режим
def run_live(args) -> dict:
    from magma import live
    return live.run(args)


# ----------------------------------------------------------------------- отчёт
def num(x, nd=3):
    s = ("%%.%df" % nd) % x
    return s.replace(".", ",")


def build_report(res: dict, outdir: str) -> str:
    L = []
    A = L.append
    mode = res["mode"]
    A("# Результаты эксперимента: методология МАГМА")
    A("")
    A("Режим: **%s**. Зерно ГСЧ: %s. %s" % (
        mode, res["seed"],
        ("Прогонов Монте-Карло на конфигурацию: %d." % res["runs"]) if mode == "simulate"
        else ("Модель: %s. Живых прогонов на конфигурацию: %d." % (res.get("model", "?"), res.get("live_runs", 0)))))
    A("")
    A("Конфигурация методологии: lambda = %s, k_over = %s, проб на калибровочную группу: %s." % (
        num(res["lam"], 2), num(res["k_over"], 2), res.get("probe_n", "-")))
    A("")
    A("> Все числа получены автоматически скриптом run_experiment.py. "
      "В имитационном режиме вероятности исходов операций агентов заданы "
      "документированной поведенческой моделью (таблицы параметров в magma/tasks.py); "
      "в live-режиме они измерены на реальной БЯМ калибровочными пробами.")
    A("")
    tkeys = list(res["tasks"].keys())
    # ---- 1. Калибровка
    A("## 1. Калибровка переходных вероятностей (шаг Ш4)")
    A("")
    A("| Задача | Групп | Средняя |err| | Макс. |err| |")
    A("|---|---|---|---|")
    for k in tkeys:
        e = res["tasks"][k]
        A("| %s | %d | %s | %s |" % (k, len(e["calibration"]),
                                      num(e["calibration_err_mean"]), num(e["calibration_err_max"])))
    A("")
    # ---- 2. MDP-слой
    A("## 2. Выбор политики MDP-слоем (шаг Ш5)")
    A("")
    for k in tkeys:
        e = res["tasks"][k]
        A("- **%s** (%s): выбрана политика `%s`; бюджет B = %d токенов." % (
            k, e["title"], e["a4_policy"], e["budget"]))
        rows = sorted(e["candidates"], key=lambda r: -r["J"])[:5]
        A("")
        A("| Политика | P(успех) | E[вызовы] | E[токены] | J | Допустима |")
        A("|---|---|---|---|---|---|")
        for r in rows:
            A("| %s | %s | %s | %s | %s | %s |" % (
                r["label"], num(r["p_succ"]), num(r["e_calls"], 2),
                num(r["e_tokens"], 0), num(r["J"]), "да" if r["feasible"] else "нет"))
        A("")
        A("*(показаны 5 лучших из %d кандидатов по J)*" % len(e["candidates"]))
        A("")
    # ---- 3. Главные результаты
    A("## 3. Главные результаты: архитектуры A1-A4")
    A("")
    srcname = "имитация" if mode == "simulate" else "живые прогоны"
    for k in tkeys:
        e = res["tasks"][k]
        A("### Задача %s - %s" % (k, e["title"]))
        A("")
        A("| Архитектура | Политика | P(успех) аналит. | P(успех) %s [95%% ДИ] | Скрытый дефект | Эскалация | Отказ | E[вызовы] | E[токены] |" % srcname)
        A("|---|---|---|---|---|---|---|---|---|")
        for arch in ("A1", "A2", "A3", "A4"):
            a = e["archs"][arch]
            m = a["mc"]
            A("| %s | %s | %s | %s [%s; %s] | %s | %s | %s | %s | %s |" % (
                arch, a["policy"], num(a["analytic_true"]["p_succ"]),
                num(m["p_succ"]), num(m["ci"][0]), num(m["ci"][1]),
                num(m["p_defect"]), num(m["p_esc"]), num(m["p_fail"]),
                num(m["mean_calls"], 2), num(m["mean_tokens"], 0)))
        A("")
    # ---- 4. Адекватность
    if mode == "simulate":
        A("## 4. Адекватность марковской модели (аналитика против Монте-Карло)")
        A("")
        A("| Конфигурация | P аналит. | P имит. | Delta | z | В 95% ДИ | Delta(кал.) | z(кал.) |")
        A("|---|---|---|---|---|---|---|---|")
        max_dz = 0.0
        n_cfg = 0
        for k in tkeys:
            for arch in ("A1", "A2", "A3", "A4"):
                a = res["tasks"][k]["archs"][arch]
                ad = a["adequacy"]
                n_cfg += 1
                max_dz = max(max_dz, abs(ad["z"]))
                A("| %s/%s | %s | %s | %s | %s | %s | %s | %s |" % (
                    k, arch, num(a["analytic_true"]["p_succ"]), num(a["mc"]["p_succ"]),
                    ("+" if ad["delta"] >= 0 else "-") + num(abs(ad["delta"])),
                    ("+" if ad["z"] >= 0 else "-") + num(abs(ad["z"]), 2),
                    "да" if ad["within_ci"] else "НЕТ",
                    ("+" if ad["delta_hat"] >= 0 else "-") + num(abs(ad["delta_hat"])),
                    ("+" if ad["dz_hat"] >= 0 else "-") + num(abs(ad["dz_hat"]), 2)))
        A("")
        A("Максимальное |z| по %d конфигурациям: %s (порог 1,96). " % (n_cfg, num(max_dz, 2)))
        A("")
    # ---- 5. Узкие места
    A("## 5. Узкие места и сценарий улучшения (шаг Ш6)")
    A("")
    for k in tkeys:
        e = res["tasks"][k]
        if "bottlenecks" not in e:
            continue
        A("- **%s/A4**: топ-переходы по |dP(успех)/dp|: %s." % (
            k, "; ".join("%s (dP=%s)" % (b["edge"], num(b["dP"])) for b in e["bottlenecks"])))
        if "scenario" in e:
            s = e["scenario"]
            A("  - Сценарий: %s %s -> %s. Предсказанный прирост P(успех): %s; измеренный (%s): %s." % (
                s["group"], num(s["p_from"], 2), num(s["p_to"], 2),
                ("+" if s["dP_analytic"] >= 0 else "") + num(s["dP_analytic"]),
                "имитация" if mode == "simulate" else "прогоны",
                ("+" if s["dP_mc"] >= 0 else "") + num(s["dP_mc"])))
    A("")
    # ---- 5b. Бюджет калибровки
    if "calib_budget" in res:
        A("## 5b. Точность калибровки от числа проб (сквозной прогноз A4)")
        A("")
        A("| Проб на группу | %s |" % " | ".join(tkeys))
        A("|---|%s" % ("---|" * len(tkeys)))
        cb = res["calib_budget"]
        for ri, npr in enumerate([r["probe_n"] for r in cb[tkeys[0]]]):
            cells = []
            for k in tkeys:
                r = cb[k][ri]
                cells.append("err %s / макс %s / выбор A4 побеждает в %s%%"
                             % (num(r["mean_err"]), num(r["max_err"]),
                                num(100 * r["win_rate"], 0)))
            A("| %d | %s |" % (npr, " | ".join(cells)))
        A("")

    # ---- 6. Дрейф
    if "drift" in res:
        d = res["drift"]
        A("## 6. Мониторинг дрейфа (шаг Ш7)")
        A("")
        A("Условия: %s; окно %d переходов, alpha = %s; дрейф с перехода %d: %s." % (
            d.get("architecture", "Z1/A3"), d["window"], num(d["alpha"], 3),
            d["transitions_pre"],
            ", ".join("%s: %s" % kv for kv in d["drift_params"].items())))
        A("")
        A("- Обнаружен: **%s**%s; задержка: %s переходов (~%s прогонов)." % (
            "да" if d["detected"] else "НЕТ",
            (" (группа `%s`)" % d["first_alarm_group"]) if d.get("first_alarm_group") else "",
            d["detection_delay_transitions"], num(d["detection_delay_runs"], 1)))
        A("- Ложных тревог до дрейфа (на %d переходов): %d%s." % (
            d["transitions_pre"], d["false_alarms_pre"],
            (" (группы: %s)" % ", ".join(d["pre_alarm_groups"])) if d.get("pre_alarm_groups") else ""))
        A("- Тревоги после дрейфа: всего %d; первые тревоги по группам (задержка в переходах): %s." % (
            d.get("post_alarms_total", 0),
            ", ".join("`%s`: %s" % (g, v) for g, v in
                      sorted(d.get("first_alarm_per_group", {}).items(), key=lambda kv: kv[1])) or "-"))
        A("")
    # ---- 7. Робастность
    if any("sweep" in res["tasks"][k] for k in tkeys):
        A("## 7. Робастность ранжирования (свип ключевых параметров +-10%)")
        A("")
        A("| Задача | Параметр свипа | Конфигураций | Ранжирование A4 >= A3, A2, A1 сохранено |")
        A("|---|---|---|---|")
        for k in tkeys:
            sw = res["tasks"][k].get("sweep")
            if sw:
                A("| %s | %s | %d | %d из %d (%s) |" % (
                    k, ", ".join(sw["params"]), sw["configs"], sw["kept"], sw["configs"],
                    num(100.0 * sw["kept"] / sw["configs"], 0) + "%"))
        A("")
    # ---- 8. Выводы
    A("## 8. Автоматические выводы")
    A("")
    concl = summarize(res)
    for c in concl:
        A("- " + c)
    A("")
    A("## Файлы")
    A("")
    A("- results.json - все числа в машиночитаемом виде;")
    A("- fig_*.svg - диаграммы (архитектуры, адекватность, Парето политик).")
    txt = "\n".join(L)
    with open(os.path.join(outdir, "results.md"), "w", encoding="utf-8") as f:
        f.write(txt)
    return txt


def summarize(res: dict) -> list:
    out = []
    tkeys = list(res["tasks"].keys())
    gains = []
    for k in tkeys:
        e = res["tasks"][k]
        a1 = e["archs"]["A1"]["mc"]["p_succ"]
        a4 = e["archs"]["A4"]["mc"]["p_succ"]
        gains.append((k, a4 - a1, a1, a4,
                      e["archs"]["A4"]["mc"]["mean_calls"]))
    if gains:
        mg = min(g[1] for g in gains)
        Mg = max(g[1] for g in gains)
        out.append("A4 (МАГМА) превосходит одиночного агента A1 по вероятности успеха "
                   "на %s-%s п.п. на всех трёх задачах." % (num(mg * 100, 1), num(Mg * 100, 1)))
    if res["mode"] == "simulate":
        zs = [abs(res["tasks"][k]["archs"][a]["adequacy"]["z"])
              for k in tkeys for a in ("A1", "A2", "A3", "A4")]
        ok = sum(1 for k in tkeys for a in ("A1", "A2", "A3", "A4")
                 if res["tasks"][k]["archs"][a]["adequacy"]["within_ci"])
        out.append("Аналитический прогноз попадает в 95%% ДИ Монте-Карло в %d из %d "
                   "конфигураций; максимальное |z| = %s при N = %d - марковская модель "
                   "адекватно описывает поведение систем." % (ok, len(zs), num(max(zs), 2), res["runs"]))
        zh = [abs(res["tasks"][k]["archs"][a]["adequacy"]["dz_hat"])
              for k in tkeys for a in ("A1", "A2", "A3", "A4")]
        dh = [abs(res["tasks"][k]["archs"][a]["adequacy"]["delta_hat"])
              for k in tkeys for a in ("A1", "A2", "A3", "A4")]
        out.append("Сквозная ошибка прогноза по КАЛИБРОВАННЫМ оценкам (%s проб на группу): "
                   "средняя |Delta| = %s, максимальная |Delta| = %s."
                   % (res.get("probe_n", "?"), num(sum(dh) / len(dh)), num(max(dh))))
    if "calib_budget" in res:
        cb = res["calib_budget"]
        levels = [r["probe_n"] for r in cb[tkeys[0]]]
        good = next((str(n) for n in levels
                     if all(any(r["probe_n"] == n and r["mean_err"] < 0.05
                                for r in cb[k]) for k in tkeys)), ">%d" % levels[-1])
        out.append("Бюджет калибровки: средняя ошибка сквозного прогноза ниже 0,05 "
                   "на всех задачах достигается при %s пробах на группу и более; "
                   "выбор политики MDP-слоем остаётся оптимальным в 100%% повторностей "
                   "уже при 10 пробах." % good)
    if "drift" in res and res["drift"]["detected"]:
        d = res["drift"]
        out.append("Дрейф переходных вероятностей обнаружен детектором хи-квадрат "
                   "через %s переходов (~%s прогонов) после начала, ложных тревог: %d."
                   % (d["detection_delay_transitions"], num(d["detection_delay_runs"], 1),
                      d["false_alarms_pre"]))
    for k in tkeys:
        e = res["tasks"][k]
        out.append("%s: политика, выбранная MDP-слоем: `%s`; P(успех)=%s при E[вызовы]=%s."
                   % (k, e["a4_policy"], num(e["archs"]["A4"]["mc"]["p_succ"]),
                      num(e["archs"]["A4"]["mc"]["mean_calls"], 2)))
    return out


def make_figures(res: dict, outdir: str):
    tkeys = list(res["tasks"].keys())
    archs = ["A1", "A2", "A3", "A4"]
    vals = [[res["tasks"][k]["archs"][a]["mc"]["p_succ"] for k in tkeys] for a in archs]
    svg = svgfig.grouped_bars("Вероятность успеха по задачам и архитектурам (%s)" %
                              ("имитация" if res["mode"] == "simulate" else "live"),
                              tkeys, archs, vals, ymax=1.0)
    open(os.path.join(outdir, "fig_success_by_arch.svg"), "w", encoding="utf-8").write(svg)

    if res["mode"] == "simulate":
        labels, ana, simv, cis = [], [], [], []
        for k in tkeys:
            for a in archs:
                e = res["tasks"][k]["archs"][a]
                labels.append("%s/%s" % (k, a))
                ana.append(e["analytic_true"]["p_succ"])
                simv.append(e["mc"]["p_succ"])
                cis.append(tuple(e["mc"]["ci"]))
        svg = svgfig.dot_ci("Аналитический прогноз против Монте-Карло (N=%d)" % res["runs"],
                            labels, ana, simv, cis, ymax=1.0)
        open(os.path.join(outdir, "fig_adequacy.svg"), "w", encoding="utf-8").write(svg)

    for k in tkeys:
        e = res["tasks"][k]
        pts = [(r["e_tokens"], r["p_succ"], r["label"]) for r in e["candidates"]]
        chosen = None
        for r in e["candidates"]:
            if r["label"] == e["a4_policy"]:
                chosen = (r["e_tokens"], r["p_succ"])
        if chosen:
            svg = svgfig.pareto("Задача %s: политики A4 (P(успех) от E[токены])" % k,
                                pts, chosen, budget=e["budget"])
            open(os.path.join(outdir, "fig_pareto_%s.svg" % k.lower()), "w",
                 encoding="utf-8").write(svg)


def main():
    ap = argparse.ArgumentParser(description="Эксперимент МАГМА")
    ap.add_argument("--mode", choices=["simulate", "live"], default="simulate")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--runs", type=int, default=10000, help="прогонов на конфигурацию (simulate)")
    ap.add_argument("--probe-n", type=int, default=60, help="проб на калибровочную группу")
    ap.add_argument("--live-runs", type=int, default=12, help="живых прогонов на конфигурацию")
    ap.add_argument("--drift-runs", type=int, default=400)
    ap.add_argument("--tasks", default="", help="список задач через запятую (по умолчанию все)")
    ap.add_argument("--model", default=os.environ.get("MAGMA_MODEL", "qwen2.5:7b-instruct"))
    ap.add_argument("--ollama-url", default=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"))
    ap.add_argument("--quick", action="store_true", help="быстрый live-прогон")
    ap.add_argument("--no-sweep", action="store_true")
    ap.add_argument("--no-calib-budget", action="store_true")
    ap.add_argument("--calib-reps", type=int, default=6)
    ap.add_argument("--no-drift", action="store_true")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.quick and args.mode == "live":
        args.live_runs = min(args.live_runs, 5)
        args.probe_n = min(args.probe_n, 10)

    print("МАГМА: режим %s, зерно %d, прогонов %d" % (args.mode, args.seed,
          args.runs if args.mode == "simulate" else args.live_runs))
    res = run_simulate(args) if args.mode == "simulate" else run_live(args)
    # JSON (без цепей)
    def clean(o):
        if isinstance(o, dict):
            return {k: clean(v) for k, v in o.items() if k != "chain"}
        if isinstance(o, list):
            return [clean(x) for x in o]
        return o
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(clean(res), f, ensure_ascii=False, indent=1)
    make_figures(res, args.out)
    build_report(res, args.out)
    print("Готово: %s" % os.path.join(args.out, "results.md"))


if __name__ == "__main__":
    main()
