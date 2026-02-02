from __future__ import annotations

import json
import statistics
from pathlib import Path
from bench.runner_msft import run_task_with_msft

ROOT = Path(__file__).resolve().parents[1]
TASKS_FILE = ROOT / "evals" / "tasks.json"
OUTDIR = ROOT / "results"

def _p95(vals: list[int]) -> int | None:
    if not vals:
        return None
    vals = sorted(vals)
    if len(vals) == 1:
        return vals[0]
    idx = int(0.95 * (len(vals) - 1))
    return vals[idx]

def _tool_call_accuracy(tasks: list[dict], runs: list[dict]) -> float:
    total = 0
    good = 0
    run_map = {r["task_id"]: r for r in runs}
    for t in tasks:
        required = set(t.get("required_tools", []))
        if not required:
            continue
        total += 1
        called = set(c["tool"] for c in run_map[t["id"]]["tool_calls"])
        if required.issubset(called):
            good += 1
    return round(good / max(1, total), 3)

def main(mode: str = "dry"):
    OUTDIR.mkdir(exist_ok=True)
    tasks = json.loads(TASKS_FILE.read_text())

    runs = [run_task_with_msft(t, mode=mode) for t in tasks]
    successes = [r for r in runs if r["success"]]
    lat = [r["latency_ms"] for r in successes]

    summary = {
        "framework": "microsoft-agent-framework",
        "mode": mode,
        "num_tasks": len(runs),
        "success_rate": round(len(successes) / max(1, len(runs)), 3),
        "avg_latency_ms": int(statistics.mean(lat)) if lat else None,
        "p95_latency_ms": _p95(lat),
        "tool_call_accuracy": _tool_call_accuracy(tasks, runs),
    }

    (OUTDIR / "results.json").write_text(json.dumps({"summary": summary, "runs": runs}, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else "dry"
    main(mode)
