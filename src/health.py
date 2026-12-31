"""
Health check after each run. Prints rating counts for the log and writes one line per problem
("cause<TAB>message") to the file given as argv[1]; the workflow opens one GitHub issue per cause per day.

It exists because the writer had failed three times while its runs looked successful or nobody was told:
12/15 (test notes instead of waiting for quota), 12/17 (lost login, 8 h) and 12/21-22 (drafts without a link, 39 h);
12/26 added a fourth (the provider's JSON mode broke every answer, 7 h).
Causes that clear by themselves or are normal (daily spend cap, low scores, date gate) never alert.
"""

import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import List, Tuple

from ledger import RESULTS_PATH, Ledger

WEEK0 = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)


def _recent_drafts(rows: List[dict], n: int = 40) -> List[dict]:
    live = [r for r in rows if not r.get("test_mode") and not r.get("dry_run")]
    return [r for r in live if r.get("outcome") == "draft" or r.get("format_fail")][-n:]


def find_problems(ledger: Ledger, rows: List[dict], now: datetime) -> List[Tuple[str, str]]:
    out: List[Tuple[str, str]] = []
    d = ledger.data
    if d.get("grok_total", 0) >= ledger.llm_total_cap:
        out.append(("total LLM cap", f"LLM spending reached the total cap (${ledger.llm_total_cap}); the writer has stopped."))
    if d.get("x_total", 0) >= ledger.x_total_cap:
        out.append(("total X cap", f"The estimated X API spending reached the cap (${ledger.x_total_cap}); the writer has stopped."))

    # With a rolling 24 h quota, 24 h without a note means the quota is open and unused.
    times = sorted(datetime.fromisoformat(t) for t in d.get("live_times", []))
    if times and now - times[-1] > timedelta(hours=24):
        out.append(("no note for 24 h", f"The last live note was sent at {times[-1]:%m-%d %H:%M} UTC."))

    # Slots stay open for hours although posts come in: twice (12/23, 12/26) something had quietly stopped the drafts.
    used = sum(now - t <= timedelta(hours=24) for t in times)
    # X sometimes cuts the daily limit to 5 or 2; then long gaps are normal.
    if times and timedelta(hours=10) < now - times[-1] <= timedelta(hours=24) and used <= 0.7 * d.get("daily_limit", 10):
        out.append(("no note for 10 h", f"Last live note {times[-1]:%m-%d %H:%M} UTC, only {used} in 24 h."))

    last = [r for r in rows if not r.get("test_mode") and not r.get("dry_run")][-12:]
    broken = sum(r.get("outcome") == "error" for r in last)
    if len(last) == 12 and broken >= 5:
        out.append(("model answers", f"{broken} of the last 12 posts ended in an error of the model or its service."))

    drafts = _recent_drafts(rows)
    bad = [r for r in drafts if r.get("format_fail")]
    if len(drafts) >= 12 and len(bad) / len(drafts) > 0.25:
        out.append(("format failures", f"{len(bad)} of the last {len(drafts)} drafts were discarded for their format "
                                       f"(last: {bad[-1]['format_fail']})."))
    ok = [r for r in drafts if not r.get("format_fail")][-8:]
    if len(ok) == 8 and all(r.get("score") is None for r in ok):
        out.append(("evaluate_note", "evaluate_note returned no score for the last 8 drafts, so none can be sent."))

    start = WEEK0 + timedelta(days=7 * int((now - WEEK0).total_seconds() // (7 * 86400)))
    left = (start + timedelta(days=7) - now).total_seconds() / 86400
    done = sum(t >= start for t in times)
    pace = sum(now - t <= timedelta(hours=48) for t in times) / 2
    if left <= 4 and done < 35 and done + pace * left < 36:
        out.append(("weekly minimum", f"{done} live notes this week, {left:.1f} days left, {pace:.1f} a day in the last "
                                      f"48 h: the week may end below 35."))
    return out


def rating_line(path: str) -> str:
    try:
        notes = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return "ratings: not available"
    notes = sorted(notes, key=lambda n: -int(n["id"]))
    st = [n.get("status") for n in notes]
    good, bad = "currently_rated_helpful", "currently_rated_not_helpful"
    rated = [s for s in st if s in (good, bad)]
    return (f"ratings: helpful {st.count(good)}, not helpful {st.count(bad)} of {len(st)}; last 20 notes: "
            f"{st[:20].count(good)} helpful, {st[:20].count(bad)} not helpful; not helpful in the last 5 / 10 rated: "
            f"{rated[:5].count(bad)} / {rated[:10].count(bad)}")


def main() -> None:
    rows = []
    if RESULTS_PATH.exists():
        rows = [json.loads(line) for line in RESULTS_PATH.read_text().splitlines() if line.strip()]
    problems = find_problems(Ledger(), rows, datetime.now(timezone.utc))
    print(rating_line(os.getenv("LIVE_NOTES", "live_notes.json")))
    print(f"health: {problems or 'ok'}")
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text("".join(f"{c}\t{m}\n" for c, m in problems))


if __name__ == "__main__":
    main()
