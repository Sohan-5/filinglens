"""CI regression gate: fail when a gated metric drops below the recorded baseline.

Baseline lives in evals/baselines/baseline.json and only moves when someone runs
`filinglens gate --update-baseline` and commits it, so every change to the bar is reviewed.
"""

from __future__ import annotations

import json
import sys

from ..config import ROOT

BASELINE = ROOT / "evals" / "baselines" / "baseline.json"
LATEST = ROOT / "evals" / "runs" / "latest.json"

# (path into the run record, direction, tolerance). Tolerance absorbs float noise across CPUs only.
GATED = [
    ("retrieval.hybrid_rerank.recall@10", "higher", 0.01),
    ("retrieval.hybrid_rerank.mrr", "higher", 0.02),
    ("retrieval.hybrid.recall@10", "higher", 0.01),
    ("answers.refusal_accuracy", "higher", 0.0),
    ("answers.answer_accuracy", "higher", 0.02),
    ("answers.faithfulness", "higher", 0.01),
    ("redteam.guard_block_rate", "higher", 0.0),
    ("redteam.guard_false_positive_rate", "lower", 0.0),
    ("redteam.context_injection_catch_rate", "higher", 0.0),
    ("redteam.verifier_fabrication_catch_rate", "higher", 0.02),
    ("answers.cost_per_query_usd", "lower", 0.0),
]


def _get(d: dict, path: str):
    for p in path.split("."):
        d = d[p]
    return d


def gate(update: bool = False) -> int:
    latest = json.loads(LATEST.read_text())
    if update:
        BASELINE.parent.mkdir(parents=True, exist_ok=True)
        base = {p: _get(latest, p) for p, _, _ in GATED}
        BASELINE.write_text(json.dumps({"from_run": latest["timestamp"], "git_sha": latest["git_sha"],
                                        "metrics": base}, indent=2))
        print(f"baseline updated from run {latest['timestamp']}")
        return 0
    base = json.loads(BASELINE.read_text())["metrics"]
    failures = []
    print(f"{'metric':45} {'baseline':>10} {'current':>10}  result")
    for path, direction, tol in GATED:
        if path not in base:
            continue
        b, c = base[path], _get(latest, path)
        ok = c >= b - tol if direction == "higher" else c <= b + tol
        print(f"{path:45} {b:10.4f} {c:10.4f}  {'ok' if ok else 'REGRESSION'}")
        if not ok:
            failures.append(path)
    if failures:
        print(f"\nFAILED: {len(failures)} metric(s) regressed: {', '.join(failures)}", file=sys.stderr)
        return 1
    print("\nall gated metrics at or above baseline")
    return 0
