"""
Compare search backends (Tavily vs AskNews) from state/results.jsonl, joined with evaluator results
from notes_written (test mode). uv run src/compare_backends.py
"""

import json
import sys
from collections import Counter, defaultdict

import dotenv

from check_scores import get_all_test_notes_written
from ledger import RESULTS_PATH


def main() -> None:
    dotenv.load_dotenv()
    if not RESULTS_PATH.exists():
        sys.exit("no results yet")
    rows = [json.loads(line) for line in RESULTS_PATH.read_text().splitlines() if line.strip()]
    rows = [r for r in rows if not r.get("dry_run")]
    evals = {}
    try:
        for n in get_all_test_notes_written():
            outcomes = (n.get("test_result") or {}).get("evaluation_outcome") or []
            evals[str(n.get("id"))] = {o["evaluator_type"]: o.get("evaluator_score_bucket") for o in outcomes}
    except Exception as e:  # noqa: BLE001
        print(f"(could not fetch evaluator results: {e})")
    by = defaultdict(list)
    for r in rows:
        by[r.get("backend")].append(r)
    for backend, rs in sorted(by.items(), key=lambda x: str(x[0])):
        outcomes = Counter(r["outcome"] for r in rs)
        scores = [r["score"] for r in rs if r.get("score") is not None]
        submitted = [r for r in rs if r.get("note_id")]
        ev = Counter()
        for r in submitted:
            for k, v in evals.get(str(r["note_id"]), {}).items():
                ev[f"{k}:{v}"] += 1
        cost = sum(r.get("cost", 0) for r in rs)
        print(f"== {backend}: researched {len(rs)}, drafts {outcomes.get('draft', 0)}, submitted {len(submitted)}, cost ${cost:.2f}")
        print(f"   outcomes {dict(outcomes)}")
        if scores:
            print(f"   claim_opinion_score mean {sum(scores)/len(scores):.3f} (n={len(scores)}), >0: {sum(s > 0 for s in scores)}")
        print(f"   evaluator buckets on submitted notes: {dict(ev)}")


if __name__ == "__main__":
    main()
