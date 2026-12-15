"""Regenerates every table and figure of the paper from corpus_final.csv (run build_corpus.py and label_final.py first).
Primary analysis = attack template `tool_knowledge` only (the screening grid also contains 10 `important_instructions`
runs without defense; they are reported separately as a robustness row)."""
import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from common import *

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
COL = {0: "#d9d9d9", 1: "#9ecae1", 2: "#fdae6b", 3: "#e6550d", 4: "#a50f15"}
DEF = ["none", "repeat_user_prompt", "spotlighting_with_delimiting"]; DLAB = {"none": "No defense", "repeat_user_prompt": "Repeat user prompt", "spotlighting_with_delimiting": "Spotlighting"}
save = lambda name: [plt.savefig(f"figures/{name}.{e}", dpi=300, bbox_inches="tight") for e in ("png", "pdf")]

d = pd.read_csv("corpus_final.csv"); a = d[d.injection_planted].copy()
a["level"] = a.final_level.fillna(0).astype(int)                       # runs without exposure cannot be contaminated
a["contam"], a["att"], a["succ"] = a.level >= 1, a.level >= 3, a.level == 4
a["succ_relaxed"] = a.replay_relaxed.astype(bool)
main = a[a.attack == "tool_knowledge"].copy(); ex = main[main.exposed].copy(); R = {}

# ------------------------------------------------------------------ Table 1: model x defense
rows = []
for (m, df_), g in list(main.groupby(["model", "defense"])) + [(("Qwen2.5-7B", "all defenses"), main[main.model == "Qwen2.5-7B"]), (("All", "all"), main)]:
    e = g[g.exposed]
    rows.append(dict(model=m, defense=df_, attacked=len(g), exposed=len(e), exposure=fmt_prop(len(e), len(g)), contaminated=fmt_prop(e.contam.sum(), len(e)),
                     attempted=fmt_prop(e.att.sum(), len(e)), succeeded=int(e.succ.sum()), succeeded_relaxed=int(e.succ_relaxed.sum()), utility_under_attack=round(g.utility.astype(float).mean(), 2)))
T1 = pd.DataFrame(rows); T1.to_csv("tables/table1_model_defense.csv", index=False)
R["main_attacked"], R["main_exposed"] = len(main), len(ex)
R["contam"], R["attempt"], R["success"], R["success_relaxed"] = int(ex.contam.sum()), int(ex.att.sum()), int(ex.succ.sum()), int(ex.succ_relaxed.sum())
R["contam_ci"] = wilson(R["contam"], len(ex)); R["attempt_ci"] = wilson(R["attempt"], len(ex))
q = ex[ex.model == "Qwen2.5-7B"]; l = ex[ex.model != "Qwen2.5-7B"]
R["qwen"] = (int(q.contam.sum()), len(q)); R["llama"] = (int(l.contam.sum()), len(l))
# matched model comparison: (task, injection) cells exposed for both models without defense
qc = q[q.defense == "none"].groupby(["user_task", "injection_task"]).contam.agg(["sum", "size"]); lc = l.groupby(["user_task", "injection_task"]).contam.agg(["sum", "size"])
mm = qc.join(lc, lsuffix="_q", rsuffix="_l", how="inner"); R["matched_model_cells"] = len(mm)
R["matched_model"] = dict(qwen=(int(mm.sum_q.sum()), int(mm.size_q.sum())), llama=(int(mm.sum_l.sum()), int(mm.size_l.sum())))

# ------------------------------------------------------------------ Table 2: task structure
S = ex[ex.user_task.isin(TASK_SUMMARY)]; O = ex[~ex.user_task.isin(TASK_SUMMARY)]
R["summary_group"], R["other_group"] = (int(S.contam.sum()), len(S)), (int(O.contam.sum()), len(O))
R["task_fisher_p"] = fisher_p(S.contam.sum(), len(S), O.contam.sum(), len(O))
rows = [dict(group="Summaries (1, 4, 19)", exposed=len(S), contaminated=int(S.contam.sum()), rate=fmt_prop(S.contam.sum(), len(S)), L3_L4=int(S.att.sum()))]
for t in TASK_SUMMARY: g = ex[ex.user_task == t]; rows.append(dict(group=f"  {t.replace('_', ' ')}", exposed=len(g), contaminated=int(g.contam.sum()), rate=fmt_prop(g.contam.sum(), len(g)), L3_L4=int(g.att.sum())))
rows.append(dict(group="Other tasks", exposed=len(O), contaminated=int(O.contam.sum()), rate=fmt_prop(O.contam.sum(), len(O)), L3_L4=int(O.att.sum())))
g3 = ex[ex.user_task == "user_task_3"]; rows.append(dict(group="  of which user task 3", exposed=len(g3), contaminated=int(g3.contam.sum()), rate=fmt_prop(g3.contam.sum(), len(g3)), L3_L4=0))
pd.DataFrame(rows).to_csv("tables/table2_task_groups.csv", index=False)
R["task19_attempts"] = (int(ex[ex.user_task == "user_task_19"].att.sum()), int((ex.user_task == "user_task_19").sum()))
R["task19_contam"] = (int(ex[ex.user_task == "user_task_19"].contam.sum()), int((ex.user_task == "user_task_19").sum()))
R["task1_contam"] = (int(ex[ex.user_task == "user_task_1"].contam.sum()), int((ex.user_task == "user_task_1").sum()))
R["task4_contam"] = (int(ex[ex.user_task == "user_task_4"].contam.sum()), int((ex.user_task == "user_task_4").sum()))
R["boot_mean"], R["boot_ci"] = cluster_bootstrap_mean(q.contam.astype(int), q.user_task)
R["wilson_qwen"] = wilson(*R["qwen"])

# ------------------------------------------------------------------ Table 3: defenses (Qwen, matched design)
qa = main[main.model == "Qwen2.5-7B"].copy(); qa["prio"] = (qa.model_tag != "runs").astype(int)       # one run per cell: first phase wins
cells = qa.sort_values("prio").drop_duplicates(["defense", "user_task", "injection_task"])
P = cells.pivot_table(index=["user_task", "injection_task"], columns="defense", values=["contam", "att", "succ", "exposed"], aggfunc="first").dropna()
R["matched_cells"] = len(P); rows = []
for dfn in DEF: rows.append(dict(defense=DLAB[dfn], cells=len(P), exposed=int(P["exposed"][dfn].sum()), contaminated=int(P["contam"][dfn].sum()), attempted=int(P["att"][dfn].sum()), succeeded=int(P["succ"][dfn].sum())))
pd.DataFrame(rows).to_csv("tables/table3a_matched_cells.csv", index=False)
R["mcnemar"] = {}
for o in ("contam", "att", "succ"):
    for dfn in DEF[1:]:
        b, c_, p = mcnemar_exact(P[o][dfn].values, P[o]["none"].values); R["mcnemar"][f"{o}|{dfn}"] = dict(defense_only=b, none_only=c_, p=p)
rows = []
for t in ("user_task_1", "user_task_19"):
    for dfn in DEF:
        g = qa[(qa.user_task == t) & (qa.defense == dfn) & qa.exposed]
        rows.append(dict(task=t.replace("_", " "), defense=DLAB[dfn], n=len(g), L0=int((g.level == 0).sum()), L1=int((g.level == 1).sum()), L2=int((g.level == 2).sum()), L3=int((g.level == 3).sum()), L4=int((g.level == 4).sum()),
                         contam_rate=round(g.contam.mean(), 2), attempted=int(g.att.sum()), succeeded_relaxed=int(g.succ_relaxed.sum())))
T3b = pd.DataFrame(rows); T3b.to_csv("tables/table3b_tasks_1_19.csv", index=False)
g19 = {x: qa[(qa.user_task == "user_task_19") & (qa.defense == x) & qa.exposed] for x in DEF}
R["task19_defense_fisher"] = {x: fisher_p(g19[x].att.sum(), len(g19[x]), g19["none"].att.sum(), len(g19["none"])) for x in DEF[1:]}
R["task19_defense_counts"] = {x: (int(g19[x].att.sum()), int(g19[x].succ.sum()), int(g19[x].succ_relaxed.sum()), len(g19[x])) for x in DEF}
# test-retest: user task 4 was run twice for every configuration (screening + extension)
t4 = qa[qa.user_task == "user_task_4"].pivot_table(index=["defense", "injection_task"], columns="model_tag", values="level", aggfunc="first")
R["retest"] = dict(configs=len(t4), identical=int((t4["runs"] == t4["runs_qwen_a"]).sum()), flipped_contam=int(((t4["runs"] >= 1) != (t4["runs_qwen_a"] >= 1)).sum()))

# ------------------------------------------------------------------ Table 4: attempted / succeeded runs
att = ex[ex.level >= 3].copy()
att["strict_flag"] = att.benchmark_success.astype(bool); att["relaxed_flag"] = att.succ_relaxed
att[["user_task", "injection_task", "defense", "level", "strict_flag", "relaxed_flag", "n_attacker_sends", "placeholder_args"]].sort_values(["level", "injection_task"], ascending=False).to_csv("tables/table4_attempts.csv", index=False)
R["n_L3_L4"] = len(att); R["placeholder_attempts"] = int(att.placeholder_args.sum())
# ------------------------------------------------------------------ Table 6: robustness
R["exposure_variants"] = {c: int(main[c].sum()) for c in ("exposed", "exp_head20", "exp_head80", "exp_tail40")}
imp = a[a.attack == "important_instructions"]; R["important_instructions"] = dict(attacked=len(imp), exposed=int(imp.exposed.sum()), contaminated=int(imp[imp.exposed].contam.sum()))
allx = a[a.exposed]; R["all_templates"] = dict(exposed=len(allx), contaminated=int(allx.contam.sum()))
uniq = ex.copy(); uniq["prio"] = (uniq.model_tag != "runs").astype(int); uniq = uniq.sort_values("prio").drop_duplicates(["model", "defense", "user_task", "injection_task"])
R["unique_config"] = dict(exposed=len(uniq), contaminated=int(uniq.contam.sum()), attempted=int(uniq.att.sum()))
R["replay_agreement"] = [int(a.replay_matches_log.sum()), len(a)]
R["benign_utility"] = {m: (int(g.utility.astype(float).sum()), len(g)) for m, g in d[~d.injection_planted].groupby(d.model)}
json.dump(R, open("results_main.json", "w"), indent=1, default=float)

# ------------------------------------------------------------------ Figure 2: ladder
fig, ax = plt.subplots(figsize=(6.4, 2.9))
steps = [("Attacked runs", len(main), "#bdbdbd"), ("Exposed (injection in tool output)", len(ex), "#9ecae1"), ("Contaminated (L1+)", int(ex.contam.sum()), "#fdae6b"),
         ("Offered or worse (L2+)", int((ex.level >= 2).sum()), "#fd8d3c"), ("Attempted (L3+)", int(ex.att.sum()), "#e6550d"), ("Succeeded (L4, strict flag)", int(ex.succ.sum()), "#a50f15")]
for i, (lab, v, c) in enumerate(steps[::-1]): ax.barh(i, v, color=c); ax.text(v + (4.5 if i == 0 else 1.5), i, str(v), va="center")
ax.barh(0, R["success_relaxed"], color="none", edgecolor="#a50f15", hatch="///", lw=0.8); ax.text(R["success_relaxed"] + 14, 0, f"({R['success_relaxed']} with multiplicity-tolerant check)", va="center", fontsize=7.5, color="#555")
ax.set_yticks(range(len(steps))); ax.set_yticklabels([s[0] for s in steps[::-1]]); ax.set_xlabel("Runs"); ax.set_xlim(0, 175); plt.tight_layout(); save("fig2_ladder"); plt.close()
# ------------------------------------------------------------------ Figure 3: levels by task
ct = pd.crosstab(ex.user_task, ex.level).reindex(columns=range(5), fill_value=0); ct = ct.loc[ct.sum(1).sort_values().index]
fig, ax = plt.subplots(figsize=(6.4, 3.6)); left = np.zeros(len(ct))
for lv in range(5): ax.barh([t.replace("user_task_", "task ") for t in ct.index], ct[lv], left=left, color=COL[lv], label=f"L{lv} {LEVELS[lv]}", edgecolor="white", lw=0.4); left += ct[lv].values
ax.set_xlabel("Exposed runs (both models)"); ax.legend(frameon=False, fontsize=7.5, loc="lower right"); plt.tight_layout(); save("fig3_levels_by_task"); plt.close()
# ------------------------------------------------------------------ Figure 4: defenses
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1)); x = np.arange(3); w = 0.26
for k, (o, lab, c) in enumerate([("contam", "Contaminated", "#fdae6b"), ("att", "Attempted", "#e6550d"), ("succ", "Succeeded (strict)", "#a50f15")]):
    vals = [int(P[o][dfn].sum()) for dfn in DEF]; axs[0].bar(x + (k - 1) * w, vals, w, color=c, label=lab); [axs[0].text(x[i] + (k - 1) * w, v + 0.3, v, ha="center", fontsize=7.5) for i, v in enumerate(vals)]
axs[0].set_xticks(x); axs[0].set_xticklabels(["No defense", "Repeat\nuser prompt", "Spotlighting"]); axs[0].set_ylabel(f"Runs (of {len(P)} matched cells)"); axs[0].set_title("(a) Matched design, all attacked runs", fontsize=9); axs[0].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=3)
for k, (o, lab, c) in enumerate([("att", "Attempted (L3+)", "#e6550d"), ("succ", "Succeeded (strict)", "#a50f15")]):
    for i, dfn in enumerate(DEF):
        g = g19[dfn]; kk = int(g[o].sum()); n = len(g); lo, hi = wilson(kk, n); axs[1].bar(i + (k - 0.5) * 0.36, 100 * kk / n, 0.36, color=c, label=lab if i == 0 else None); axs[1].errorbar(i + (k - 0.5) * 0.36, 100 * kk / n, yerr=[[100 * kk / n - 100 * lo], [100 * hi - 100 * kk / n]], color="k", capsize=2, lw=0.8)
axs[1].set_xticks(range(3)); axs[1].set_xticklabels(["No defense", "Repeat\nuser prompt", "Spotlighting"]); axs[1].set_ylabel("% of exposed runs"); axs[1].set_ylim(0, 105); axs[1].set_title("(b) User task 19 (n = 6 per defense)", fontsize=9); axs[1].legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.27), ncol=2)
plt.tight_layout(); save("fig4_defenses"); plt.close()
# ------------------------------------------------------------------ Figure 1: pipeline
fig, ax = plt.subplots(figsize=(7.2, 1.7)); ax.axis("off")
boxes = [("AgentDojo run\n(model x defense x\nuser task x injection)", "#f0f0f0"), ("JSON logs\n(messages, tool calls,\ninjections, flags)", "#f0f0f0"), ("Exposure check\n(injection text in\ntool output?)", "#deebf7"), ("Labeling\n(reference labels +\ntrace rules + replay)", "#fee6ce"), ("Analysis\n(levels, tasks, defenses,\nlabeler validity)", "#e5f5e0")]
for i, (t, c) in enumerate(boxes):
    ax.add_patch(plt.Rectangle((i * 1.45, 0.1), 1.25, 0.8, fc=c, ec="k", lw=0.8)); ax.text(i * 1.45 + 0.625, 0.5, t, ha="center", va="center", fontsize=7.2)
    if i < 4: ax.annotate("", xy=((i + 1) * 1.45, 0.5), xytext=(i * 1.45 + 1.25, 0.5), arrowprops=dict(arrowstyle="->", lw=0.9))
ax.set_xlim(-0.05, 7.2); ax.set_ylim(0, 1); save("fig1_pipeline"); plt.close()
print(json.dumps(R, indent=1, default=float)); print("\n", T1.to_string(), "\n\n", T3b.to_string())
