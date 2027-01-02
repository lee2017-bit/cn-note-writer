"""
One run of the note writer:
  fetch eligible posts -> skip seen / sensitive -> research and draft with an open-weight model ->
  check text and links -> score with evaluate_note -> submit the ones that pass, within quota and spend caps.

Everything here is a rule applied to all posts.
"""

import argparse
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from typing import Dict, List

import dotenv

from cnapi.evaluate_note import evaluate_note, get_quota
from cnapi.get_api_eligible_posts import get_posts_eligible_for_notes
from cnapi.submit_note import submit_note
from cnapi.xurl_util import check_xurl_ready
from data_models import NoteResult, PostWithContext
from guard import check_note_text, extract_urls, sensitive_reason
from ledger import Ledger, append_results, load_seen, save_seen
from language import mismatch
from media import image_arm
import research
from note_writer import llm_util
from note_writer.write_note import research_post_and_write_note, rewrite_note


_lock = threading.Lock()


def _xurl_error_details(exc: Exception) -> str:
    if isinstance(exc, subprocess.CalledProcessError):
        return ((exc.stdout or "") + (exc.stderr or "")).strip() or str(exc)
    return str(exc)


def _check_setup() -> None:
    if not os.getenv("NEBIUS_API_KEY"):
        sys.exit("NEBIUS_API_KEY is not set.")
    if not any(os.getenv(f"{b.upper()}_API_KEY") for b in research.SEARCH_ORDER):
        sys.exit(f"Set the API key of at least one search service in SEARCH_ORDER ({', '.join(research.SEARCH_ORDER)}).")
    xurl_problem = check_xurl_ready()
    if xurl_problem:
        sys.exit(xurl_problem)


class Run:
    def __init__(self, test_mode: bool, dry_run: bool, submit_budget: int, min_score: float, check_links: bool):
        self.test_mode = test_mode
        self.dry_run = dry_run
        self.submit_budget = submit_budget
        self.min_score = min_score
        self.week_short = False  # set in main() for live runs
        self.check_links = check_links
        self.ledger = Ledger()
        self.seen = load_seen()
        self.counts: Dict[str, int] = {}
        self.results: List[Dict] = []

    def count(self, key: str) -> None:
        with _lock:
            self.counts[key] = self.counts.get(key, 0) + 1

    def _tag_result(self, post_id: str, **fields) -> None:
        with _lock:
            for r in self.results:
                if r["post_id"] == post_id:
                    r.update(fields)

    def process(self, pwc: PostWithContext) -> None:
        post_id = pwc.post.post_id
        # The log is public: it identifies the post by its id and never repeats its text or links.
        log: List[str] = [f"--- Post {post_id}",
                          f"POST lang={pwc.post.lang} chars={len(pwc.post.text)} links={len(pwc.post.links)} "
                          f"media={len(pwc.post.media)} alt_text={sum(1 for m in pwc.post.media if m.alt_text)}"]
        try:
            with _lock:
                if self.submit_budget <= 0:
                    self.counts["skipped_budget_full"] = self.counts.get("skipped_budget_full", 0) + 1
                    return
                cap = self.ledger.cap_reason()
                if cap:
                    self.counts["skipped_spend_cap"] = self.counts.get("skipped_spend_cap", 0) + 1
                    return
                if not research.available_backends():  # before marking the post seen, so it is not lost
                    self.counts["skipped_search_budget"] = self.counts.get("skipped_search_budget", 0) + 1
                    return
                if not self.test_mode and not old_post_ok(_age_h(pwc), self.submit_budget, self.week_short):
                    self.counts["skipped_old_post"] = self.counts.get("skipped_old_post", 0) + 1
                    log.append(f"SKIPPED old post ({_age_h(pwc):.1f}h, {self.submit_budget} slots left)")
                    return  # not marked seen: it may still be used if slots open up
                if not self.test_mode and not request_rule_ok(pwc, self.submit_budget, self.week_short):
                    self.counts["skipped_no_request"] = self.counts.get("skipped_no_request", 0) + 1
                    log.append(f"SKIPPED no note request with a reason ({self.submit_budget} slots left)")
                    return  # not marked seen, for the same reason
                self.seen.add(post_id)
            arm = image_arm(post_id, pwc.post.media)
            result: NoteResult = research_post_and_write_note(pwc, read_images=arm == "image")
            with _lock:
                self.ledger.add_llm(result.cost_usd)
                pm = pwc.post.public_metrics or {}
                self.results.append({"post_id": post_id, "backend": result.backend,
                                     "outcome": result.refusal or ("error" if result.error else "draft"),
                                     "cost": round(result.cost_usd, 4),
                                     # Post features, to compare later with the notes' ratings (no effect on runs)
                                     "post_created": pwc.post.created_at.isoformat(),
                                     "post_age_h": round((datetime.now(timezone.utc) - pwc.post.created_at)
                                                         .total_seconds() / 3600, 2),
                                     "lang": pwc.post.lang,
                                     "media": len(pwc.post.media), "links": len(pwc.post.links),
                                     "arm": arm, "images_read": result.images_read, "media_origin": result.media_origin,
                                     "note_requests": len(pwc.note_request_suggestions or []),
                                     "suggested_sources": sum(int(x.get("count", 1) or 1) for x in
                                                              (pwc.suggested_source_links_with_counts or [])),
                                     "replies": pm.get("reply_count"), "quotes": pm.get("quote_count"),
                                     "reposts": pm.get("retweet_count"), "likes": pm.get("like_count"),
                                     "views": pm.get("impression_count")})
            log.append(f"backend {result.backend} searches {result.search_calls} cost ${result.cost_usd:.3f}"
                       + (f" arm {arm} images {result.images_read}" if arm else ""))
            if arm:
                self.count(f"arm:{arm}")

            if result.error:
                self.count("error")
                log.append(f"ERROR {result.error[:300]}")
                if result.error.startswith(("LLM error", "LLM timeout")) or "ConnectionError" in result.error \
                        or "Max retries" in result.error:
                    with _lock:  # the model was unavailable, not the post: try it again, at most twice
                        tries = self.ledger.data.setdefault("retries", {})
                        tries[post_id] = tries.get(post_id, 0) + 1
                        if tries[post_id] <= 2:
                            self.seen.discard(post_id)
                        for old in sorted(tries)[:-200]:
                            tries.pop(old)
                return
            if result.refusal:
                self.count(f"refusal:{result.refusal.split(':')[0]}")
                log.append(f"REFUSAL {result.refusal}")
                if result.refusal.startswith("NO CITABLE SOURCE"):
                    self._tag_result(post_id, format_fail="no source", raw_output=result.raw_output)
                return

            note = result.note
            log.append(f"DRAFT {note.note_text!r} tags={[t.value for t in note.misleading_tags]} date_check={result.date_check}")
            self.count(f"date_check:{result.date_check}")
            alt = result.alt_note_text
            problem = check_note_text(note.note_text, check_links=self.check_links)
            if problem and alt and not check_note_text(alt, check_links=self.check_links):
                log.append(f"DRAFT failed ({problem}); using the alternative version {alt!r}")
                note.note_text, alt, problem = alt, None, None
            if problem:
                self.count("rejected:text_or_link")
                self._tag_result(post_id, format_fail=problem[:80])
                log.append(f"REJECTED {problem}")
                return

            score = evaluate_note(post_id, note.note_text)
            log.append(f"claim_opinion_score={score}")
            if alt and not check_note_text(alt, check_links=False):
                alt_score = evaluate_note(post_id, alt)
                log.append(f"ALT {alt!r} score={alt_score}")
                if alt_score is not None and (score is None or alt_score > score):
                    note.note_text, score = alt, alt_score
            if score is not None and score <= self.min_score:
                # One rewrite attempt, keeping the same sources.
                try:
                    new_text, c = rewrite_note(result.context_description or "", note.note_text)
                    with _lock:
                        self.ledger.add_llm(c)
                    if new_text and set(extract_urls(new_text)) <= set(extract_urls(note.note_text)) \
                            and not mismatch(pwc.post.lang, pwc.post.text, new_text) \
                            and not check_note_text(new_text, check_links=False):
                        new_score = evaluate_note(post_id, new_text)
                        log.append(f"REWRITE {new_text!r} score={new_score}")
                        if new_score is not None and new_score > score:
                            note.note_text, score = new_text, new_score
                except Exception as e:  # noqa: BLE001
                    log.append(f"rewrite failed: {e}")
            with _lock:
                for r in self.results:
                    if r["post_id"] == post_id:
                        r.update({"score": score, "note": note.note_text})
            if score is None or score <= self.min_score:
                self.count("rejected:score")
                log.append(f"REJECTED score <= {self.min_score}")
                return

            with _lock:
                if self.submit_budget <= 0:
                    self.counts["skipped_budget_full"] = self.counts.get("skipped_budget_full", 0) + 1
                    return
                self.submit_budget -= 1

            if self.dry_run:
                self.count("would_submit")
                log.append("DRY RUN (not submitted)")
                return
            try:
                resp = submit_note(note=note, test_mode=self.test_mode)
                self.count("submitted")
                with _lock:
                    self.ledger.add_submitted(self.test_mode)
                nid = resp.get('data', {}).get('note_id') or resp.get('data', {}).get('id')
                log.append(f"SUBMITTED note {nid}")
                with _lock:
                    for r in self.results:
                        if r["post_id"] == post_id:
                            r["note_id"] = nid
            except Exception as e:  # noqa: BLE001
                with _lock:
                    self.submit_budget += 1
                detail = _xurl_error_details(e)
                age_h = (datetime.now(timezone.utc) - pwc.post.created_at).total_seconds() / 3600
                if "reached limit" in detail:
                    self.count("submit_403_ai_note_limit")
                    log.append(f"SUBMIT 403 AI-note limit (post age {age_h:.1f}h)")
                else:
                    self.count("submit_error")
                    log.append(f"SUBMIT ERROR (post age {age_h:.1f}h) {detail[:300]}")
        finally:
            print("\n".join(log), flush=True)


def _age_h(pwc: PostWithContext) -> float:
    return (datetime.now(timezone.utc) - pwc.post.created_at).total_seconds() / 3600


def old_post_ok(age_h: float, free_slots: int, week_short: bool) -> bool:
    """Notes on posts of 12 h or more became helpful half as often as on newer ones (3.3% against 6.9% of the
    contest teams' notes, Dec 12-22), so such posts only get slots that would probably stay empty."""
    if age_h < float(os.getenv("OLD_POST_HOURS", "12")) or week_short:
        return True
    return age_h < float(os.getenv("MAX_POST_HOURS", "24")) and free_slots >= int(os.getenv("OLD_POST_FREE_SLOTS", "4"))


def request_rule_ok(pwc: PostWithContext, free_slots: int, week_short: bool) -> bool:
    """Where a reader had asked for a note and said why, other writers' notes became helpful on 23% of the posts, against
    10% without such a request (724 posts, Dec 19-30). So the last slots of the day are kept for those posts."""
    return bool(pwc.note_request_suggestions) or week_short or free_slots >= int(os.getenv("REQUEST_FREE_SLOTS", "3"))


def media_rule_ok(pwc: PostWithContext, week_short: bool) -> bool:
    """During the image experiment (src/media.py) the few daily slots go to posts with photos or videos, so that both
    halves get more notes. Other posts are used only when the week may end below 35 notes. MEDIA_ONLY=0 ends this."""
    return bool(pwc.post.media) or week_short or os.getenv("MEDIA_ONLY", "1") != "1"


WEEK0 = datetime(2026, 12, 12, 12, 0, tzinfo=timezone.utc)  # Dec 11 AoE: scoring weeks start here


def _live_since(ledger, start: datetime) -> int:
    """Live notes submitted since `start`: whole UTC days after start's date from the daily counts, and
    for start's own date only submissions at/after `start` (from recorded times; none recorded = 0)."""
    day0 = start.strftime("%Y-%m-%d")
    whole = sum(v for k, v in ledger.data.get("submitted", {}).items() if k.endswith(":live") and k[:10] > day0)
    same_day = sum(1 for t in ledger.data.get("live_times", []) if t[:10] == day0 and t >= start.isoformat()[:19])
    return whole + same_day


def _week_state(ledger):
    """(week number from 0, live notes so far this week, days left in it)"""
    now = datetime.now(timezone.utc)
    week = int((now - WEEK0).total_seconds() // (7 * 86400))
    start = WEEK0 + timedelta(days=7 * week)
    return week, _live_since(ledger, start), (start + timedelta(days=7) - now).total_seconds() / 86400


def _week_short(ledger) -> bool:
    """Two days or less left and still under the 35 notes a scoring week needs."""
    _, done, days_left = _week_state(ledger)
    return done < int(os.getenv("WEEKLY_MIN", "35")) and days_left <= 2


def _last_live(ledger):
    times = ledger.data.get("live_times", [])
    if times:
        return datetime.fromisoformat(max(times))
    days = [k[:10] for k, v in ledger.data.get("submitted", {}).items() if k.endswith(":live") and v > 0]
    return datetime.fromisoformat(max(days) + "T23:59:59+00:00") if days else None


def _adaptive_threshold(ledger, remaining_quota: int, base: float, daily_limit: int = 10) -> float:
    """Evaluate-threshold rule for live notes.
    - Penalty (X cut the daily limit below 10 because of recent CRNH notes): prefer quality, since a new
      CRNH prolongs the penalty; only the last 1.5 days of a week that is still short of 35 use the base.
    - Otherwise: base until the weekly minimum is safe, then raise as the remaining quota shrinks."""
    week, done, days_left = _week_state(ledger)
    days_left = max(days_left, 0.25)
    weekly_min = int(os.getenv("WEEKLY_MIN", "35"))
    need_per_day = (int(os.getenv("WEEKLY_TARGET", "38")) - done) / days_left
    if daily_limit < 10:
        if done < weekly_min and days_left <= 1.5:
            thr, why = base, "penalty, but week short of 35 near its end"
        else:
            thr, why = max(base, float(os.getenv("THRESHOLD_PENALTY", "-0.3"))), "penalty (daily limit cut)"
    elif done < weekly_min or need_per_day >= 5:
        thr, why = base, "weekly minimum first"
    elif remaining_quota >= 7:
        thr, why = base, "quota open"
    elif remaining_quota >= 4:
        thr, why = max(base, float(os.getenv("THRESHOLD_MID", "-0.4"))), "quota half used"
    else:
        thr, why = max(base, float(os.getenv("THRESHOLD_HIGH", "-0.4"))), "quota nearly used"
    print(f"Adaptive threshold: week {week + 1} live notes {done}, {days_left:.1f} days left, daily limit "
          f"{daily_limit}, remaining quota {remaining_quota} -> score > {thr} ({why})")
    return thr


def main() -> None:
    dotenv.load_dotenv()
    p = argparse.ArgumentParser(description="Run the note writer once.")
    p.add_argument("--num-posts", type=int, default=int(os.getenv("NUM_POSTS", 50)), help="posts per feed page")
    p.add_argument("--pages", type=int, default=int(os.getenv("FEED_PAGES", 1)), help="feed pages to read")
    p.add_argument("--max-process", type=int, default=int(os.getenv("MAX_PROCESS", 20)), help="max posts researched this run")
    p.add_argument("--max-submit", type=int, default=int(os.getenv("MAX_SUBMIT", 10)), help="max notes submitted this run")
    p.add_argument("--concurrency", type=int, default=int(os.getenv("CONCURRENCY", 4)))
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--no-link-check", action="store_true")
    args = p.parse_args()

    _check_setup()
    # TEST_MODE: "true" / "false" / "auto". In auto mode, switch to live notes as soon as X reports
    # that this writer has been admitted (GET /2/notes/quota -> can_write_notes).
    mode = os.getenv("TEST_MODE", "auto").strip().lower()
    quota = None
    if mode == "auto":
        quota = get_quota() or {}
        test_mode = not bool(quota.get("can_write_notes"))
        admitted_before = any(k.endswith(":live") and v > 0 for k, v in Ledger().data.get("submitted", {}).items())
        if test_mode and admitted_before:
            # After admission, can_write_notes=False means today's rolling quota is used up, not
            # "not admitted": do not fall back to test notes (they spend searches for nothing).
            print(f"Quota used up (admitted earlier; can_write_notes=False): {quota}. Waiting for quota.")
            last = _last_live(Ledger())
            if last and (datetime.now(timezone.utc) - last).total_seconds() > 26 * 3600:
                # The rolling 24h quota should have reopened by now: flag it (quota cut or eligibility issue).
                sys.exit(f"ALERT: can_write_notes=False for over 26h since the last live note ({last.isoformat()})")
            return
        print(f"Admission check: can_write_notes={quota.get('can_write_notes')} -> test_mode={test_mode}")
    else:
        test_mode = mode != "false"
    # Live notes use a stricter evaluate threshold than admission test notes.
    min_score = float(os.getenv("MIN_CLAIM_OPINION_LIVE" if not test_mode else "MIN_CLAIM_OPINION",
                                "-0.7" if not test_mode else "-1.5"))
    print(f"Submission threshold: claim_opinion_score > {min_score}")

    run = Run(test_mode, args.dry_run, args.max_submit, min_score, not args.no_link_check)
    def _budget_ok(b: str) -> bool:  # ledger counts saved runs; USAGE counts this run
        day = run.ledger._day()
        saved = dict(day)
        day[b] = day.get(b, 0) + research.USAGE.get(b, 0)
        ok = run.ledger.search_allowed(b)
        day.clear()
        day.update(saved)
        return ok
    research.BUDGET_OK = _budget_ok
    cap = run.ledger.cap_reason()
    if cap:
        print(f"Stopping: {cap}. {run.ledger.summary()}")
        return

    # Daily limits: live mode follows X's rolling quota (capped at 65 by the contest);
    # test mode uses our own cap so admission testing cannot run away.
    if test_mode:
        left = int(os.getenv("TEST_MAX_PER_DAY", 80)) - run.ledger.submitted_today(True)
    else:
        quota = quota or get_quota() or {}
        left = int(quota.get("remaining_quota", 0)) if quota.get("can_write_notes") else 0
        left = min(left, int(os.getenv("LIVE_MAX_PER_DAY", 65)) - run.ledger.submitted_today(False))
        print(f"Quota: {quota}")
        run.ledger.data["daily_limit"] = int(quota.get("daily_writing_limit") or 10)  # for src/health.py
    run.submit_budget = max(0, min(run.submit_budget, left))
    if not test_mode and os.getenv("ADAPTIVE_THRESHOLD", "1") == "1":
        run.min_score = _adaptive_threshold(run.ledger, left, run.min_score,
                                            int((quota or {}).get("daily_writing_limit", 10) or 10))
    run.week_short = not test_mode and _week_short(run.ledger)
    if run.submit_budget == 0:
        print(f"No submissions left today (test_mode={test_mode}). {run.ledger.summary()}")
        run.ledger.save()
        return

    print(f"Fetching up to {args.num_posts} x {args.pages} eligible posts (test_mode={test_mode})")
    try:
        posts = get_posts_eligible_for_notes(max_results=args.num_posts, test_mode=test_mode, max_pages=args.pages)
    except subprocess.CalledProcessError as e:
        sys.exit(f"Could not fetch posts eligible for notes: {_xurl_error_details(e)}")
    run.ledger.add_x_reads(len(posts))

    candidates: List[PostWithContext] = []
    new_positions = []
    for pos, pwc in enumerate(posts, 1):
        if pwc.post.post_id not in run.seen:
            new_positions.append(pos)
        if pwc.post.post_id in run.seen:
            run.count("skipped_seen")
            continue
        reason = sensitive_reason(
            " ".join(filter(None, [pwc.post.text,
                                   pwc.quoted_post.text if pwc.quoted_post else "",
                                   pwc.in_reply_to_post.text if pwc.in_reply_to_post else ""])),
            pwc.post.possibly_sensitive,
        )
        if reason:
            run.count("skipped_sensitive")
            run.seen.add(pwc.post.post_id)
            continue
        if not test_mode and not old_post_ok(_age_h(pwc), run.submit_budget, run.week_short):
            run.count("skipped_old_post")  # not marked seen: it may still be used if slots open up
            continue
        if not test_mode and not media_rule_ok(pwc, run.week_short):
            run.count("skipped_no_media")  # not marked seen, for the same reason
            continue
        if not test_mode and not request_rule_ok(pwc, run.submit_budget, run.week_short):
            run.count("skipped_no_request")  # not marked seen: a request may still come, or slots open up
            continue
        candidates.append(pwc)
    # Posts with a reasoned note request first, then newest first: fresh posts pass far more often and other AI
    # writers fill them quickly (403 "number of AI API notes on this post has reached limit").
    candidates.sort(key=lambda p: (bool(p.note_request_suggestions), int(p.post.post_id)), reverse=True)
    candidates = candidates[: args.max_process]
    print(f"New posts at feed positions {new_positions} (of {len(posts)})")
    if new_positions and max(new_positions) > len(posts) // 2:
        run.count("new_post_in_lower_half_of_feed")
    if posts and len(new_positions) == len(posts):
        run.count("feed_saturated")  # every fetched post was new: older new posts may have been missed
    print(f"{len(posts)} fetched, {len(candidates)} to research, submit budget {run.submit_budget}")

    try:
        if args.concurrency > 1:
            with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
                list(ex.map(run.process, candidates))
        else:
            for pwc in candidates:
                run.process(pwc)
    finally:
        for b, n in research.USAGE.items():
            run.ledger.add_search(b, n)
        for b in research.EXHAUSTED:
            run.count(f"search_quota_exhausted:{b}")
        print(f"Search calls this run: {research.USAGE} exhausted={sorted(research.EXHAUSTED)}")
        run.ledger.add_models(llm_util.SERVED)
        print(f"Model calls this run (id named in the responses): {dict(llm_util.SERVED)}")
        run.ledger.save()
        if not args.dry_run:
            save_seen(run.seen)
        append_results(run.results, test_mode, args.dry_run)

    summary = f"Counts: {dict(sorted(run.counts.items()))}\n{run.ledger.summary()}"
    print("\n" + summary)
    step_summary = os.getenv("GITHUB_STEP_SUMMARY")
    if step_summary:
        with open(step_summary, "a") as f:
            f.write(f"### Note writer run (test_mode={test_mode}, dry_run={args.dry_run})\n```\n{summary}\n```\n")


if __name__ == "__main__":
    main()
