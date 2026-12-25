"""
Image-reading trial, drafts only (starts December 25, 2026; ends by itself after 48 h or $1).

Input: posts with photos or videos that the writer has just refused. The same model sees the images and goes through
the same steps as the writer (triage, search, draft, checks, evaluate_note). Results go to state/shadow.jsonl.
Nothing here can send a note: this file does not import the submit call. The trial runs as its own process after the
writer, searches with Serper only, and stops early on any limit, so it takes no quota, search or note slot from the writer.
Usage: python src/shadow_media.py <queue.json>
"""

import base64
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Dict, List, Optional

import requests

import research
from cnapi.evaluate_note import evaluate_note
from data_models import Media, PostWithContext
from guard import check_note_text, extract_urls
from language import mismatch
from ledger import STATE_DIR, Ledger
from note_writer import llm_util
from note_writer import write_note as wn

OUT = STATE_DIR / "shadow.jsonl"
CAP_USD = float(os.getenv("SHADOW_CAP_USD", "1.0"))
HOURS = float(os.getenv("SHADOW_HOURS", "48"))
SEARCH_MAX = int(os.getenv("SHADOW_SEARCH_MAX", "300"))
MAX_POSTS = int(os.getenv("SHADOW_MAX_POSTS", "8"))
MIN_SCORE = -0.7

VISION_TRIAGE = f"""You screen X posts with attached images for a Community Notes writer. You see the post and its images
(for a video, only one preview frame). Answer with a JSON object only:
{{"seen": "<what the image shows, with visible text, logos, handles, dates or watermarks; one or two sentences>",
  "decision": "RESEARCH" | "{wn.NO_NOTE_NEEDED}" | "{wn.SKIP_SENSITIVE}" | "{wn.NOT_ENOUGH_EVIDENCE}",
  "claim": "<the most important checkable claim the post makes, in words or through the image, one sentence>",
  "queries": ["<web search query 1>", "<optional query 2>"]}}
- "RESEARCH": the post presents something that a search could confirm or refute: an event, place, date, quote,
  screenshot, chart, product or record. Typical problems: old or unrelated footage presented as new, quotes or
  screenshots that were never published, AI-made or edited pictures, staged or comedy clips presented as real,
  wrong numbers in a graphic.
- Queries: describe the scene in the words a news report or fact-check would use (what happens, where, visible names or
  text); add "fact check" or "original video" when the origin of the media is the question. Do not repeat the post's
  framing.
- "{wn.NO_NOTE_NEEDED}": jokes, memes, fan art, opinions, reactions, questions, or an image that plainly matches the post.
- "{wn.SKIP_SENSITIVE}": suicide/self-harm, sexual content, minors, graphic violence or casualties of an ongoing tragedy,
  a private (non-public) individual, or medical treatment decisions.
- "{wn.NOT_ENOUGH_EVIDENCE}": neither the text nor the image gives anything to search for.
- Never identify a person from the face alone; use a name only if the post or visible text gives it."""

VISION_RULES = """
Images: the post's images are shown to you (for a video, one preview frame only). Add one more key to the JSON object:
"media_origin": true if the note's point is that the media shows another event, place or time than the post says, else false.
- You may say what visible text, logos, dates or watermarks in the image say.
- Say that the media shows another event, place or time only if an evidence page clearly describes this same scene. A
  page about a similar topic is not enough.
- Say that media is AI-made, edited or staged only if an evidence page says so about this item, or the image itself
  carries a visible label that says so. Never judge this from its looks.
- Do not name a person from the face alone.
- If the correction would not change what a reader takes from the post, choose "NO NOTE NEEDED"."""

_now = threading.local()


def image_urls(media: List[Media]) -> List[str]:
    out = []
    for m in media:
        url = m.url if m.media_type == "photo" else m.preview_image_url
        if url:
            out.append(url + "?name=small" if "/media/" in url and "?" not in url else url)
    return out[:2]


def load_image(url: str) -> Optional[str]:
    """The picture as a data URL, or None."""
    try:
        r = requests.get(url, timeout=20)
        kind = r.headers.get("Content-Type", "").split(";")[0]
        if r.status_code == 200 and kind in ("image/jpeg", "image/png", "image/webp") and len(r.content) < 4_000_000:
            return f"data:{kind};base64,{base64.b64encode(r.content).decode()}"
    except requests.RequestException:
        pass
    return None


def _chat_with_images(system: str, user: str, max_tokens: int = 1500):
    """Stands in for chat_json in this process: the triage and writing calls also get the post's images."""
    if system in (VISION_TRIAGE, WRITE_WITH_IMAGES):
        user = [{"type": "text", "text": user}] + [{"type": "image_url", "image_url": {"url": u}} for u in _now.images]
        max_tokens = max(max_tokens, 3000)
    out, cost = llm_util.chat_json(system, user, max_tokens=max_tokens)
    _now.replies.append(out)
    return out, cost


WRITE_WITH_IMAGES = wn.WRITE_SYSTEM + VISION_RULES
_describe, _stale = wn._get_post_with_context_description_for_prompt, wn._stale_source


def _describe_with_images(pwc: PostWithContext) -> str:
    return _describe(pwc).replace("that you cannot see.", "shown to you here (for a video, one preview frame).")


def _stale_unless_media_origin(out: Dict, *args, **kw) -> str:
    """An old source is right when the point is that the footage is old or from elsewhere."""
    return "" if out.get("media_origin") is True else _stale(out, *args, **kw)


def patch_writer() -> None:
    """Only in this process: the writer's own run has already ended."""
    wn.TRIAGE_SYSTEM, wn.WRITE_SYSTEM, wn.chat_json = VISION_TRIAGE, WRITE_WITH_IMAGES, _chat_with_images
    wn._get_post_with_context_description_for_prompt, wn._stale_source = _describe_with_images, _stale_unless_media_origin


def one(item: Dict) -> Dict:
    pwc = PostWithContext(**item["post"])
    post = pwc.post
    row = {"post_id": post.post_id, "live": item["refusal"], "lang": post.lang, "kinds": [m.media_type for m in post.media],
           "views": post.public_metrics.get("impression_count"), "cost": 0.0,
           "age_h": round((datetime.now(timezone.utc) - post.created_at).total_seconds() / 3600, 1)}
    _now.images = [i for i in map(load_image, image_urls(post.media)) if i]
    _now.replies = []
    row["images"] = len(_now.images)
    if not _now.images:
        return {**row, "outcome": "NO IMAGE"}
    r = wn.research_post_and_write_note(pwc)
    first = (_now.replies or [{}])[0]
    row.update(cost=round(r.cost_usd, 5), searches=r.search_calls, seen=str(first.get("seen") or "")[:200],
               outcome=r.refusal or (f"error: {r.error[:120]}" if r.error else "draft"))
    if not r.note:
        return row
    row["media_origin"] = any(x.get("media_origin") is True for x in _now.replies)
    note, alt = r.note.note_text, r.alt_note_text
    problem = check_note_text(note)
    if problem and alt and not check_note_text(alt):
        note, alt, problem = alt, None, None
    if problem:
        return {**row, "note": note, "format_fail": problem[:80]}
    score = evaluate_note(post.post_id, note)
    if alt and not check_note_text(alt, check_links=False):
        s = evaluate_note(post.post_id, alt)
        if s is not None and (score is None or s > score):
            note, score = alt, s
    if score is not None and score <= MIN_SCORE:
        try:
            new, c = wn.rewrite_note(r.context_description or "", note)
            row["cost"] = round(row["cost"] + c, 5)
            if new and set(extract_urls(new)) <= set(extract_urls(note)) and not mismatch(post.lang, post.text, new) \
                    and not check_note_text(new, check_links=False):
                s = evaluate_note(post.post_id, new)
                if s is not None and s > score:
                    note, score = new, s
        except Exception as e:  # noqa: BLE001
            print(f"[{post.post_id}] rewrite failed: {e}")
    return {**row, "note": note, "score": score, "passed": score is not None and score > MIN_SCORE}


def stop_reason(rows: List[Dict], ledger: Ledger, now: datetime) -> str:
    if rows and now - datetime.fromisoformat(rows[0]["ts"]) >= timedelta(hours=HOURS):
        return f"{HOURS:.0f} h are over"
    if sum(r.get("cost", 0) for r in rows) >= CAP_USD:
        return f"${CAP_USD} are spent"
    if sum(r.get("searches") or 0 for r in rows) >= SEARCH_MAX:
        return f"{SEARCH_MAX} searches are used"
    if ledger._day()["grok"] >= ledger.llm_daily_cap * 0.8 or ledger.data["grok_total"] >= ledger.llm_total_cap * 0.9:
        return "the rest of the model budget belongs to the writer"
    return ""


def main() -> None:
    queue = json.loads(open(sys.argv[1]).read()) if len(sys.argv) > 1 and os.path.exists(sys.argv[1]) else []
    rows = [json.loads(line) for line in OUT.read_text().splitlines() if line.strip()] if OUT.exists() else []
    ledger, now = Ledger(), datetime.now(timezone.utc)
    why = stop_reason(rows, ledger, now)
    known = {r["post_id"] for r in rows}
    queue = [q for q in queue if q["post"]["post"]["post_id"] not in known][:MAX_POSTS]
    if why or not queue:
        print(f"Image trial: nothing to do ({why or 'no refused posts with media'}); {len(rows)} posts so far")
        return
    research.SEARCH_ORDER = ["serper"]
    research.BUDGET_OK = ledger.search_allowed
    patch_writer()
    new, stamp = [], now.isoformat(timespec="seconds")
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with OUT.open("a") as f, ThreadPoolExecutor(4) as ex:
        for done in as_completed([ex.submit(_safe, q) for q in queue]):  # one line at a time, so a timeout loses little
            new.append(done.result())
            f.write(json.dumps({"ts": stamp, **new[-1]}, ensure_ascii=False) + "\n")
            f.flush()
    ledger.add_llm(sum(r.get("cost", 0) for r in new))
    ledger.add_models(llm_util.SERVED)
    for b, n in research.USAGE.items():
        ledger.add_search(b, n)
    ledger.save()
    total = sum(r.get("cost", 0) for r in rows + new)
    print(f"Image trial (never submits): {len(new)} posts, outcomes {[r['outcome'].split(':')[0] for r in new]}, "
          f"passed {sum(bool(r.get('passed')) for r in new)}; so far {len(rows) + len(new)} posts, "
          f"{sum(bool(r.get('passed')) for r in rows + new)} passed, ${total:.3f} of ${CAP_USD}")


def _safe(item: Dict) -> Dict:
    try:
        return one(item)
    except Exception as e:  # noqa: BLE001
        return {"post_id": item["post"]["post"]["post_id"], "live": item["refusal"], "outcome": f"error: {str(e)[:120]}", "cost": 0.0}


if __name__ == "__main__":
    main()
