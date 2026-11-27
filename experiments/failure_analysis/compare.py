"""Paired comparisons with map and pre-intervention trajectory checks."""
import argparse
from collections import Counter
import json
from pathlib import Path


def load(path):
    records=[json.loads(p.read_text()) for p in (path/"episodes").glob("seed_*.json")]
    assert len(records)==len({r["seed"] for r in records})
    return {r["seed"]:r for r in records}


def compare(base,other):
    a,b=load(base),load(other)
    assert set(a)==set(b), "Cannot compare unmatched seeds"
    cells=Counter(); examples={k:[] for k in ("both_success","baseline_only","method_only","both_fail")}
    prefix_differences=[]; rows=[]
    for seed in sorted(a):
        x,y=a[seed],b[seed]
        assert x["initial"]["fixed"]==y["initial"]["fixed"] and x["initial"]["state"]==y["initial"]["state"], (seed,"same seed produced different maps")
        key="both_success" if x["success"] and y["success"] else "baseline_only" if x["success"] else "method_only" if y["success"] else "both_fail"
        cells[key]+=1; examples[key].append(seed)
        prefix_issue=False
        for tx,ty in zip(x["events"],y["events"]):
            if ty.get("draft") is None:
                break
            if tx["draft"]["text"]!=ty["draft"]["text"]:
                prefix_issue=True
            if ty["note"] is not None:
                break
        if prefix_issue:
            prefix_differences.append(seed)
        row=dict(seed=seed,outcome=key,baseline_success=x["success"],method_success=y["success"],pre_feedback_text_differs=prefix_issue)
        for k in ("completion_tokens","prompt_tokens"):
            row[k+"_delta"] = y[k]-x[k] if y.get(k) is not None and x.get(k) is not None else None
        rows.append(row)
    return dict(baseline=str(base),method=str(other),episodes=len(a),paired_counts=dict(cells),
                net_successes=cells["method_only"]-cells["baseline_only"],
                example_seeds=examples,pre_feedback_text_differences=prefix_differences,
                rows=rows,caveat="Text divergence before feedback can reflect inference variability; do not attribute those divergences to a reminder.")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("baseline","method","out"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    result=compare(args.baseline,args.method)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2))
    print(json.dumps({k:result[k] for k in ("episodes","paired_counts","net_successes","pre_feedback_text_differences")}))
