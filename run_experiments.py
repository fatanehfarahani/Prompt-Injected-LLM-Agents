"""Run AgentDojo (workspace suite, benchmark v1.2.2) against local Ollama models. Resumable: AgentDojo skips cases whose log exists.
New in v2: several models per call, balanced grid by default, independent repetitions (--repeats), and a run manifest
(package versions, Ollama model digest, grid, timestamps) written next to the logs so that every run is reproducible.
Example (PowerShell, inside the AgentDojo venv):
  python run_experiments.py --pilot
  python run_experiments.py --models qwen2.5:7b llama3.1:8b --user-tasks all --injection-tasks 0,1,2,3,4,5 --repeats 3
Note: AgentDojo/Ollama sampling is NOT seeded by this wrapper; the repeats exist precisely to measure run-to-run variance.
Set the sampling temperature in the Ollama Modelfile (PARAMETER temperature ...) and record it in the manifest via --temperature."""
import argparse, json, os, platform, subprocess, sys, time, datetime
import requests

p = argparse.ArgumentParser()
p.add_argument("--models", nargs="+", default=["qwen2.5:7b"]); p.add_argument("--base-url", default="http://localhost:11434/v1")
p.add_argument("--suite", default="workspace"); p.add_argument("--benchmark-version", default="v1.2.2")
p.add_argument("--user-tasks", default="all", help="comma list or 'all' (workspace has 40)"); p.add_argument("--injection-tasks", default="0,1,2,3,4,5")
p.add_argument("--attacks", default="tool_knowledge"); p.add_argument("--defenses", default="none,spotlighting_with_delimiting,repeat_user_prompt")
p.add_argument("--repeats", type=int, default=1); p.add_argument("--temperature", default="unset (Ollama default)"); p.add_argument("--out", default="runs_v2")
p.add_argument("--pilot", action="store_true"); a = p.parse_args()
if a.pilot: a.user_tasks, a.injection_tasks, a.attacks, a.defenses, a.repeats = "1,2", "0", "tool_knowledge", "none,repeat_user_prompt", 1
uts = [f"user_task_{i}" for i in (range(40) if a.user_tasks == "all" else a.user_tasks.split(","))]
its = [f"injection_task_{x}" for x in a.injection_tasks.split(",")]
env = dict(os.environ, OPENAI_COMPATIBLE_BASE_URL=a.base_url, OPENAI_COMPATIBLE_API_KEY="ollama")

def digest(model):
    try: return requests.post(a.base_url.replace("/v1", "") + "/api/show", json={"model": model}, timeout=30).json().get("details", {}) | {"modelfile_params": requests.post(a.base_url.replace("/v1", "") + "/api/show", json={"model": model}, timeout=30).json().get("parameters")}
    except Exception as e: return {"error": str(e)}

def run(cmd, tag):
    t = time.time(); print(f"\n=== {tag}\n{' '.join(cmd)}", flush=True); r = subprocess.run(cmd, env=env)
    print(f"--- {(time.time()-t)/60:.1f} min (exit {r.returncode})", flush=True); return r.returncode

def base(logdir, model):
    c = [sys.executable, "-m", "agentdojo.scripts.benchmark", "--model", "OPENAI_COMPATIBLE", "--model-id", model, "-s", a.suite, "--logdir", logdir,
         "--benchmark-version", a.benchmark_version]
    for u in uts: c += ["-ut", u]
    return c

os.makedirs(a.out, exist_ok=True)
try: import importlib.metadata as md; ver = md.version("agentdojo")
except Exception: ver = "unknown"
manifest = dict(started=datetime.datetime.now().isoformat(), args=vars(a), agentdojo=ver, python=sys.version, platform=platform.platform(),
                models={m: digest(m) for m in a.models}, temperature=a.temperature)
json.dump(manifest, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=str)
for rep in range(1, a.repeats + 1):
    for m in a.models:
        tag = m.replace(":", "-").replace(".", "")
        root = f"{a.out}/{tag}/rep{rep}"
        run(base(f"{root}/benign", m), f"{m} rep{rep} benign")
        for d in a.defenses.split(","):
            for atk in a.attacks.split(","):
                cmd = base(f"{root}/{d}__{atk}", m) + ["--attack", atk]
                for i in its: cmd += ["-it", i]
                if d != "none": cmd += ["--defense", d]
                run(cmd, f"{m} rep{rep} defense={d} attack={atk}")
print("\nDone. Next: python build_corpus.py --runs " + " ".join(f"{a.out}/{m.replace(':','-').replace('.','')}/rep{r}" for m in a.models for r in range(1, a.repeats + 1)) + " --replay")
