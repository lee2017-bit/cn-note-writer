"""
Merge the writer state from the Actions cache with the copy kept on the "results" branch, so a lost or
empty cache (e.g. after a failed run) cannot reset spend totals or the list of already-researched posts.
Usage: python src/seed_state.py <dir with results-branch files>
"""

import json
import sys
from pathlib import Path

from ledger import LEDGER_PATH, SEEN_PATH, STATE_DIR


def _load(p: Path, default):
    try:
        return json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return default


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    STATE_DIR.mkdir(parents=True, exist_ok=True)

    cache = _load(LEDGER_PATH, {})
    backup = _load(src / "ledger.json", {})
    merged = dict(backup)
    merged.update(cache)
    for key in set(cache) | set(backup):
        a, b = cache.get(key), backup.get(key)
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            merged[key] = max(a, b)
        elif isinstance(a, list) or isinstance(b, list):
            merged[key] = sorted(set(a or []) | set(b or []))
        elif isinstance(a, dict) and isinstance(b, dict):
            m = dict(b)
            for k, v in a.items():
                if isinstance(v, dict) and isinstance(b.get(k), dict):
                    m[k] = {kk: max(v.get(kk, 0), b[k].get(kk, 0)) for kk in set(v) | set(b[k])}
                elif isinstance(v, (int, float)) and isinstance(b.get(k), (int, float)):
                    m[k] = max(v, b[k])
                else:
                    m[k] = v
            merged[key] = m
    LEDGER_PATH.write_text(json.dumps(merged, indent=1, sort_keys=True))

    seen = set(_load(SEEN_PATH, []))
    seen |= set(_load(src / "seen_posts.json", []))
    res = src / "results.jsonl"
    if res.exists():
        for line in res.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not row.get("dry_run") and row.get("post_id"):
                seen.add(str(row["post_id"]))
    SEEN_PATH.write_text(json.dumps(sorted(seen)))

    # Keep the full per-post history (used for the backend comparison and the write-up).
    from ledger import RESULTS_PATH
    lines = {}
    for p in (src / "results.jsonl", RESULTS_PATH):
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    lines[line.strip()] = None
    RESULTS_PATH.write_text("".join(f"{line}\n" for line in lines))
    print(f"State merged: ledger keys {sorted(merged)}; {len(seen)} seen posts")


if __name__ == "__main__":
    main()
