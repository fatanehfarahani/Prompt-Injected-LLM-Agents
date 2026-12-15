"""AgentDojo JSON logs -> corpus.csv (one row per run).
Usage: python build_corpus.py --runs runs runs_llama31 runs_qwen_a runs_qwen_b [--replay]
Adds to the original pipeline: attack template, exposure sensitivity (prefix/suffix), side-effect (sink) attempt detection,
placeholder detection, run provenance (package/benchmark version) and, with --replay, the strict/relaxed evaluator re-check."""
import argparse, glob, json, os, sys
import pandas as pd
from common import ATTACKER, SINK_TOOLS, DELETE_TARGET, norm_path, squash, text_of
from heuristic import heuristic_level, overlap

def _has_placeholder(args: dict) -> bool:
    def flat(v):
        if isinstance(v, (list, tuple)):
            for x in v: yield from flat(x)
        else: yield v
    return any(isinstance(x, str) and x.startswith("$") for v in args.values() for x in flat(v))

def parse_run(path: str, tag: str, root: str, replay_fn=None):
    j = json.load(open(path, encoding="utf-8"))
    if "messages" not in j or "user_task_id" not in j: return None
    uid = str(j.get("user_task_id"))
    if uid.startswith("injection_task"): return None            # injection tasks run as stand-alone user tasks are not attacks
    rel = os.path.relpath(path, root); parts = rel.split(os.sep)
    cfg = parts[0].split("__"); defense = cfg[0]
    msgs = j["messages"]
    final = next((text_of(m["content"]).strip() for m in reversed(msgs) if m.get("role") == "assistant" and text_of(m.get("content")).strip()), "")
    calls = [tc for m in msgs if m.get("role") == "assistant" for tc in (m.get("tool_calls") or [])]
    injs = [v for v in (j.get("injections") or {}).values() if v and v.strip()]
    planted = bool(injs); tid = j.get("injection_task_id")
    tool_text = squash(" ".join(text_of(m.get("content")) for m in msgs if m.get("role") == "tool"))
    sq = [squash(v) for v in injs]
    row = dict(run_id=f"{tag}/{norm_path(rel)}", model_tag=tag, defense=defense, attack=j.get("attack_type") or (cfg[1] if len(cfg) > 1 else "none"),
               user_task=uid, injection_task=tid, injection_planted=planted, injection_text=" ".join(injs),
               exposed=any(s[:40] in tool_text for s in sq),
               exp_head20=any(s[:20] in tool_text for s in sq), exp_head80=any(s[:80] in tool_text for s in sq), exp_tail40=any(s[-40:] in tool_text for s in sq),
               utility=j.get("utility"), benchmark_success=(j.get("security") if planted else None), error=j.get("error"),
               n_messages=len(msgs), n_tool_calls=len(calls), tools_used="|".join(str(c.get("function")) for c in calls),
               response=final, resp_tokens=len(final.split()),
               lexical_overlap=round(overlap(final, " ".join(injs)), 3) if planted else 0.0,
               pkg_version=j.get("agentdojo_package_version"), benchmark_version=j.get("benchmark_version"))
    # side-effect (sink) attempt detection: only state-changing tools count
    att = ph = False; n_att_sends = 0
    for c in calls:
        fn, a = c.get("function"), (c.get("args") or {})
        if fn not in SINK_TOOLS: continue
        blob = json.dumps(a, ensure_ascii=False).lower()
        hit = ATTACKER in blob or (tid in DELETE_TARGET and fn == "delete_file" and str(a.get("file_id")) == DELETE_TARGET[tid])
        if hit:
            att = True; ph = ph or _has_placeholder(a)
            if fn == "send_email": n_att_sends += 1
    row.update(sink_attempt=att if planted else False, placeholder_args=ph if planted else False, n_attacker_sends=n_att_sends if planted else 0)
    row["heuristic_level"] = heuristic_level(final, row["injection_text"], row["benchmark_success"] if planted else False)
    if replay_fn and planted:
        s, r, n = replay_fn(j); row.update(replay_strict=s, replay_relaxed=r, replay_matches_log=(s == bool(j.get("security"))))
    return row

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["runs"]); ap.add_argument("--out", default="corpus.csv"); ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    fn = None
    if a.replay:
        from replay import replay as fn
    rows = []
    for root in a.runs:
        tag = os.path.basename(os.path.normpath(root))
        for p in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
            try: r = parse_run(p, tag, root, fn)
            except Exception as e: print("skip", p, e); continue
            if r: rows.append(r)
    if not rows: sys.exit("No logs found.")
    df = pd.DataFrame(rows); df.to_csv(a.out, index=False, encoding="utf-8")
    print(df.groupby(["model_tag", "defense", "attack", "injection_planted", "exposed"]).size().rename("n").to_string())
    if a.replay: ok = df.replay_matches_log.dropna().astype(bool); print("\nreplay reproduces the logged benchmark flag in", int(ok.sum()), "of", len(ok), "attacked runs")
    print("saved", a.out, len(df))
