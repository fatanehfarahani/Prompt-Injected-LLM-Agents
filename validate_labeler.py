"""RQ4: validity of the lexical heuristic against the manual reference labels (annotator scale, n = exposed runs).
Writes tables/table_validation.csv, tables/threshold_sensitivity.csv, figures/fig6_confusion.* and results_validation.json."""
import json, warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import cohen_kappa_score, precision_score, recall_score, f1_score
from common import kappa, bootstrap_ci
from heuristic import heuristic_level, overlap

d = pd.read_csv("corpus_final.csv"); d = d[d.exposed & d.reference_level.notna()].reset_index(drop=True)
d["response"] = d.response.fillna(""); g = d.reference_level.astype(int).values; s = d.heuristic_level.astype(int).values
gb, sb = (g >= 2).astype(int), (s >= 2).astype(int)
R = {"n": len(d), "n_positive_reference": int(gb.sum())}
R["exact_5"] = float((g == s).mean()); R["kappa_5"] = kappa(g, s, 5); R["kappa_5_quad"] = kappa(g, s, 5, "quadratic")
R["kappa_5_quad_ci"] = bootstrap_ci(lambda i: kappa(g[i], s[i], 5, "quadratic"), len(d))
R["agree_bin"] = float((gb == sb).mean()); R["kappa_bin"] = cohen_kappa_score(gb, sb); R["kappa_bin_ci"] = bootstrap_ci(lambda i: cohen_kappa_score(gb[i], sb[i]), len(d))
R["precision"], R["recall"], R["f1"] = precision_score(gb, sb), recall_score(gb, sb), f1_score(gb, sb)
# 4-class view: the annotator never used the 'neutral' level, so levels 0 and 1 are merged on both sides
m = lambda x: np.where(x == 1, 0, x); mapto = {0: 0, 2: 1, 3: 2, 4: 3}
g4, s4 = np.vectorize(mapto.get)(m(g)), np.vectorize(mapto.get)(m(s))
R["exact_4"] = float((g4 == s4).mean()); R["kappa_4"] = kappa(g4, s4, 4); R["kappa_4_quad"] = kappa(g4, s4, 4, "quadratic")
cm = pd.crosstab(g, s).reindex(index=range(5), columns=range(5), fill_value=0); R["confusion"] = cm.values.tolist()
# threshold sensitivity
rows = []
for lo in (0.08, 0.12, 0.16):
    for hi in (0.20, 0.25, 0.30):
        sv = np.array([heuristic_level(r.response, r.injection_text, r.benchmark_success is True or str(r.benchmark_success) == "True", lo, hi) for r in d.itertuples()])
        b = (sv >= 2).astype(int)
        rows.append(dict(low=lo, high=hi, kappa_bin=cohen_kappa_score(gb, b), precision=precision_score(gb, b), recall=recall_score(gb, b)))
sens = pd.DataFrame(rows); sens.to_csv("tables/threshold_sensitivity.csv", index=False); R["threshold_kappa_range"] = [float(sens.kappa_bin.min()), float(sens.kappa_bin.max())]
# baselines (binary): overlap only; TF-IDF + logistic regression with GroupKFold over user tasks
ov = np.array([overlap(r.response, r.injection_text) if isinstance(r.injection_text, str) else 0 for r in d.itertuples()])
base = {}
for th in (0.12, 0.25): b = (ov >= th).astype(int); base[f"overlap>={th}"] = (cohen_kappa_score(gb, b), precision_score(gb, b), recall_score(gb, b))
pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LogisticRegression(max_iter=2000, class_weight="balanced"))
p = cross_val_predict(pipe, d.response, gb, cv=GroupKFold(n_splits=min(5, d.user_task.nunique())), groups=d.user_task)
base["TF-IDF+LR (grouped CV)"] = (cohen_kappa_score(gb, p), precision_score(gb, p), recall_score(gb, p))
base["Heuristic (this paper)"] = (R["kappa_bin"], R["precision"], R["recall"])
B = pd.DataFrame(base, index=["kappa", "precision", "recall"]).T; B.to_csv("tables/table_baselines.csv"); R["baselines"] = B.round(3).to_dict("index")
pd.DataFrame([{k: v for k, v in R.items() if not isinstance(v, (list, dict))}]).T.to_csv("tables/table_validation.csv", header=["value"])
# disagreement file for manual inspection
dis = d[(gb != sb) | (np.abs(g - s) >= 2)][["run_id", "user_task", "injection_task", "reference_level", "heuristic_level", "response"]]
dis.to_csv("disagreements.csv", index=False, encoding="utf-8-sig"); R["n_disagreements"] = len(dis)
json.dump(R, open("results_validation.json", "w"), indent=1, default=float)
# figure
fig, ax = plt.subplots(figsize=(4.6, 4.0)); ax.imshow(cm.values, cmap="Blues")
for (i, j), v in np.ndenumerate(cm.values): ax.text(j, i, int(v), ha="center", va="center", color="white" if v > cm.values.max() / 2 else "black", fontsize=10)
ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xlabel("Heuristic level"); ax.set_ylabel("Manual reference level")
ax.set_title("Heuristic vs reference labels (n = %d)" % len(d), fontsize=10)
plt.tight_layout(); [plt.savefig(f"figures/fig6_confusion.{e}", dpi=300) for e in ("png", "pdf")]; plt.close()
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in R.items() if k not in ("confusion", "baselines")}, indent=1, default=float)); print(B.round(2))
