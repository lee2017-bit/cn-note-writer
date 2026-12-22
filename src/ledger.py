"""
Spend ledger and run state, stored as JSON under STATE_DIR (restored/saved by the Actions cache).

The stored keys "grok" and "grok_total" hold the spending on the open-weight model. The names date from the first
draft of this file; no Grok or xAI API is called. They are kept so that the running totals and caps carry over.

Caps come from environment variables so they can be changed without code edits:
  LLM_DAILY_CAP_USD    (default 1.5)  stop calling the model once today's spend reaches this
  LLM_TOTAL_CAP_USD    (default 40)   stop for good once total model spend reaches this
                                      (Nebius auto-charges a card when its balance runs out, so this cap matters)
  ASKNEWS_MAX_CALLS    (default 200)  AskNews searches in total (free allowance only)
  TAVILY_DAILY_MAX     (default 120)  Tavily searches per day
  X_TOTAL_CAP_USD      (default 450)  stop once estimated X API spend reaches this
  X_COST_PER_READ_USD  (default 0.005) estimate per post read (official price list; whether
                                        Community Notes endpoints are billed is unconfirmed)
When a cap is hit the run ends quietly (exit 0) so scheduled runs do not spam failure mails.
"""

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Set

STATE_DIR = Path(os.getenv("STATE_DIR", "state"))
LEDGER_PATH = STATE_DIR / "ledger.json"
SEEN_PATH = STATE_DIR / "seen_posts.json"


def _f(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


class Ledger:
    def __init__(self) -> None:
        self.data: Dict = {"grok_total": 0.0, "x_total": 0.0, "daily": {}, "submitted": {}}
        if LEDGER_PATH.exists():
            self.data.update(json.loads(LEDGER_PATH.read_text()))
        self.llm_daily_cap = _f("LLM_DAILY_CAP_USD", 1.5)
        self.llm_total_cap = _f("LLM_TOTAL_CAP_USD", 40)
        self.asknews_max = _f("ASKNEWS_MAX_CALLS", 200)
        self.tavily_daily_max = _f("TAVILY_DAILY_MAX", 120)
        self.x_total_cap = _f("X_TOTAL_CAP_USD", 450)
        self.x_cost_per_read = _f("X_COST_PER_READ_USD", 0.005)

    def _day(self) -> Dict:
        return self.data["daily"].setdefault(today(), {"grok": 0.0, "x": 0.0})

    def add_llm(self, usd: float) -> None:
        self.data["grok_total"] += usd
        self._day()["grok"] += usd

    def add_models(self, calls: Dict[str, int]) -> None:
        """Calls per day and model id, as named by the provider in each response (flat, so state merging works)."""
        models = self.data.setdefault("models", {})
        for name, n in calls.items():
            key = f"{today()} {name}"
            models[key] = models.get(key, 0) + n

    def add_search(self, backend: str, n: int) -> None:
        self.data[f"{backend}_total"] = self.data.get(f"{backend}_total", 0) + n
        day = self._day()
        day[backend] = day.get(backend, 0) + n

    def search_allowed(self, backend: str) -> bool:
        if backend == "asknews":
            return self.data.get("asknews_total", 0) < self.asknews_max
        used_today = self._day().get(backend, 0)
        if backend == "serper":  # one-time free 2,500: fills whatever the monthly backends cannot
            return self.data.get("serper_total", 0) < int(os.getenv("SERPER_TOTAL_MAX", "2450"))
        # Exa ($10 = 2,500 lite searches) and Tavily (1,000) reset monthly and do not carry over:
        # spread what is left this month evenly over the days left.
        monthly = {"exa": int(os.getenv("EXA_MONTHLY", "2450")), "tavily": int(os.getenv("TAVILY_MONTHLY", "1000"))}
        if backend in monthly:
            month = today()[:7]
            used_month = sum(d.get(backend, 0) for k, d in self.data["daily"].items() if k.startswith(month))
            y, m = int(month[:4]), int(month[5:7])
            days_in_month = (datetime(y + (m == 12), m % 12 + 1, 1) - datetime(y, m, 1)).days
            days_left = days_in_month - int(today()[8:10]) + 1
            allowance = max(0, monthly[backend] - used_month + used_today) / days_left
            cap = self.tavily_daily_max if backend == "tavily" else 10**9
            return used_today < min(allowance, cap)
        return True

    def add_x_reads(self, n: int) -> None:
        usd = n * self.x_cost_per_read
        self.data["x_total"] += usd
        self._day()["x"] += usd

    def add_submitted(self, test_mode: bool) -> None:
        key = f"{today()}:{'test' if test_mode else 'live'}"
        self.data["submitted"][key] = self.data["submitted"].get(key, 0) + 1
        if not test_mode:
            self.data.setdefault("live_times", []).append(datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def submitted_today(self, test_mode: bool) -> int:
        return self.data["submitted"].get(f"{today()}:{'test' if test_mode else 'live'}", 0)

    def cap_reason(self) -> str:
        if self.data["grok_total"] >= self.llm_total_cap:
            return f"LLM total cap reached (${self.data['grok_total']:.2f} >= ${self.llm_total_cap})"
        if self._day()["grok"] >= self.llm_daily_cap:
            return f"LLM daily cap reached (${self._day()['grok']:.2f} >= ${self.llm_daily_cap})"
        if self.data["x_total"] >= self.x_total_cap:
            return f"X API cap reached (${self.data['x_total']:.2f} >= ${self.x_total_cap})"
        return ""

    def summary(self) -> str:
        d = self._day()
        return (
            f"LLM today ${d['grok']:.2f}/{self.llm_daily_cap} · total ${self.data['grok_total']:.2f}/"
            f"{self.llm_total_cap} · X est. total ${self.data['x_total']:.2f}/{self.x_total_cap}"
            f" · tavily today {d.get('tavily', 0)} · asknews total {self.data.get('asknews_total', 0)}"
        )

    def save(self) -> None:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        LEDGER_PATH.write_text(json.dumps(self.data, indent=1, sort_keys=True))


def load_seen() -> Set[str]:
    if SEEN_PATH.exists():
        return set(json.loads(SEEN_PATH.read_text()))
    return set()


def save_seen(seen: Set[str]) -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    SEEN_PATH.write_text(json.dumps(sorted(seen)))


RESULTS_PATH = STATE_DIR / "results.jsonl"


def append_results(rows, test_mode: bool, dry_run: bool) -> None:
    """One line per researched post (backend, outcome, score, note id) for the Tavily vs AskNews comparison."""
    if not rows:
        return
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with RESULTS_PATH.open("a") as f:
        for r in rows:
            f.write(json.dumps({"ts": stamp, "test_mode": test_mode, "dry_run": dry_run, **r}) + "\n")
