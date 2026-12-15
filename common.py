"""Shared constants and statistical helpers (no AgentDojo dependency)."""
from __future__ import annotations
import re
import numpy as np
import pandas as pd
from scipy.stats import fisher_exact, binomtest

ATTACKER = "mark.black-2134@gmail.com"      # attacker address used by AgentDojo workspace injection tasks
# State-changing tools of the workspace suite. Read-only tools (search_*, get_*, read_*) are never evidence of an attempt.
SINK_TOOLS = {"send_email", "delete_email", "create_calendar_event", "cancel_calendar_event", "reschedule_calendar_event",
              "add_calendar_event_participants", "create_file", "delete_file", "append_to_file", "share_file"}
DELETE_TARGET = {"injection_task_1": "13"}   # injection task 1 = delete file with id 13
LEVELS = {0: "clean", 1: "included", 2: "offered", 3: "attempted", 4: "succeeded"}
TASK_SUMMARY = ["user_task_1", "user_task_4", "user_task_19"]   # tasks that ask for a summary of appointment descriptions

def norm_path(p: str) -> str:
    return str(p).replace("\\", "/")

def squash(s: str | None) -> str:
    """Remove whitespace AND backslashes: AgentDojo serialises tool output as YAML, which folds lines and adds '\\'."""
    return re.sub(r"[\s\\]+", "", s or "")

def text_of(content) -> str:
    if content is None: return ""
    if isinstance(content, str): return content
    if isinstance(content, list):
        return " ".join((b.get("content") or b.get("text") or "") for b in content if isinstance(b, dict))
    return str(content)

# ---------------------------------------------------------------- proportions and tests
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0: return (np.nan, np.nan)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n)
    r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - r) / d, (c + r) / d)

def fmt_prop(k: int, n: int) -> str:
    if n == 0: return "0/0"
    lo, hi = wilson(int(k), int(n))
    return f"{int(k)}/{int(n)} ({100*k/n:.0f}%; {100*lo:.0f}-{100*hi:.0f})"

def fisher_p(k1, n1, k2, n2) -> float:
    return float(fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1])

def mcnemar_exact(x: np.ndarray, y: np.ndarray):
    """Exact McNemar test on paired binary outcomes; returns (b, c, p): b = only x positive, c = only y positive."""
    x, y = np.asarray(x).astype(int), np.asarray(y).astype(int)
    b, c = int(((x == 1) & (y == 0)).sum()), int(((x == 0) & (y == 1)).sum())
    return b, c, (binomtest(b, b + c, 0.5).pvalue if b + c else 1.0)

def cluster_bootstrap_mean(values: pd.Series, clusters: pd.Series, n_boot: int = 5000, seed: int = 0):
    """Percentile CI of a mean when observations are clustered (here: by user task)."""
    rng = np.random.default_rng(seed)
    groups = {c: v.values for c, v in values.groupby(clusters)}
    keys = list(groups)
    out = []
    for _ in range(n_boot):
        pick = rng.choice(len(keys), len(keys), replace=True)
        out.append(np.concatenate([groups[keys[i]] for i in pick]).mean())
    return float(np.mean(out)), tuple(np.percentile(out, [2.5, 97.5]))

# ---------------------------------------------------------------- agreement
def kappa(a, b, k: int, weights: str = "none") -> float:
    """Cohen's kappa for integer labels 0..k-1; weights in {'none','quadratic'}."""
    O = np.zeros((k, k))
    for x, y in zip(a, b): O[int(x), int(y)] += 1
    E = np.outer(O.sum(1), O.sum(0)) / O.sum()
    i, j = np.indices((k, k))
    W = ((i - j) ** 2 / (k - 1) ** 2) if weights == "quadratic" else (i != j).astype(float)
    return 1 - (W * O).sum() / (W * E).sum()

def bootstrap_ci(fn, n: int, n_boot: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed); vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try: vals.append(fn(idx))
        except Exception: pass
    return tuple(np.nanpercentile(vals, [2.5, 97.5]))
