"""Evaluate the Task 8 chain on data/gym_test.json with a live Ollama model.

Modes:
  logic-lm-rag   Logic-LM chain, context = top-k retrieved KB clauses (Task 8)
  logic-lm-full  Logic-LM chain, context = the whole KB (no retrieval)
  logic-lm-none  Logic-LM chain, context = predicate list only
  direct         the LLM answers true/false from the whole KB, no solver

    python eval.py --mode all
"""

import argparse
import json
import time
from pathlib import Path

from logic_lm_lc.chain import DEFAULT_MODEL, build_chain, build_direct_chain, default_llm

ROOT = Path(__file__).resolve().parent
MODES = ["logic-lm-rag", "logic-lm-full", "logic-lm-none", "direct"]


def run_mode(mode, data, llm, k):
    if mode == "direct":
        chain = build_direct_chain(llm)
    else:
        chain = build_chain(llm, context_mode=mode.removeprefix("logic-lm-"), k=k)
    rows = []
    for item in data:
        t0 = time.time()
        if mode == "direct":
            pred, extra = chain.invoke(item["question"]), {}
        else:
            res = chain.invoke(item["question"])
            pred = res.answer
            extra = {"goal": res.goal, "rounds": res.rounds, "errors": res.errors,
                     "trace": res.trace, "context": res.context}
        rows.append({"id": item["id"], "hops": item["hops"], "question": item["question"],
                     "gold_query": item["gold_query"], "gold": item["answer"],
                     "predicted": pred, "correct": pred is item["answer"],
                     "executed": pred is not None, "seconds": round(time.time() - t0, 2), **extra})
        print(f"  {item['id']:7} gold={str(item['answer']):5} pred={str(pred):5} "
              f"{'ok ' if rows[-1]['correct'] else 'BAD'} {extra.get('goal', '')}")
    return rows


def summarize(rows):
    n = len(rows)
    acc = sum(r["correct"] for r in rows) / n
    exe = sum(r["executed"] for r in rows) / n
    exe_rows = [r for r in rows if r["executed"]]
    exe_acc = sum(r["correct"] for r in exe_rows) / len(exe_rows) if exe_rows else 0.0
    goal_match = [r for r in rows if "goal" in r]
    exact = (sum(r["goal"].replace(" ", "") == r["gold_query"].replace(" ", "") for r in goal_match)
             / n if goal_match else None)
    return {"n": n, "accuracy": acc, "exe_rate": exe, "exe_acc": exe_acc, "goal_exact": exact,
            "refined": sum(r.get("rounds", 0) > 0 for r in rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", default="all", choices=MODES + ["all"])
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()

    data = json.loads((ROOT / "data" / "gym_test.json").read_text())[: a.limit]
    llm = default_llm(a.model)
    out_dir = ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    table = {}
    for mode in MODES if a.mode == "all" else [a.mode]:
        print(f"== {mode} ({a.model})")
        rows = run_mode(mode, data, llm, a.k)
        table[mode] = summarize(rows)
        (out_dir / f"{mode}_{a.model.replace(':', '_')}.json").write_text(
            json.dumps({"summary": table[mode], "rows": rows}, indent=2))

    print(f"\n{'mode':15} {'acc':>6} {'exe':>6} {'exe_acc':>8} {'goal=gold':>10} {'refined':>8}")
    for mode, s in table.items():
        ge = "-" if s["goal_exact"] is None else f"{s['goal_exact']:.0%}"
        print(f"{mode:15} {s['accuracy']:6.0%} {s['exe_rate']:6.0%} {s['exe_acc']:8.0%} {ge:>10} {s['refined']:8}")
    (out_dir / f"summary_{a.model.replace(':', '_')}.json").write_text(json.dumps(table, indent=2))


if __name__ == "__main__":
    main()
