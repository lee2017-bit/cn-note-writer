"""
Two-step writer on an open-weight model (bonus-eligible):
  1. triage: is there a specific checkable claim? sensitive? -> up to 2 search queries
  2. web search + Wikipedia + fetch top pages -> decide and write the note; the model names its sources by
     number and the code adds the links, only to pages it actually fetched.
"""

import json
import os
import re
from datetime import datetime, timezone
from typing import Dict, List

from data_models import MisleadingTag, NoteResult, PostWithContext, ProposedMisleadingNote
from guard import extract_urls
from language import lang_name, mismatch
from media import load_images
from note_writer.llm_util import chat_json
from research import available_backends, fetch_page_text, search, trust_score, trusted_search, wikipedia_search

NO_NOTE_NEEDED = "NO NOTE NEEDED"
NOT_ENOUGH_EVIDENCE = "NOT ENOUGH EVIDENCE"
SKIP_SENSITIVE = "SKIP SENSITIVE"
TAGS = [t.value for t in MisleadingTag]

TRIAGE_SYSTEM = f"""You screen X posts for a Community Notes writer. Answer with a JSON object only:
{{"decision": "RESEARCH" | "{NO_NOTE_NEEDED}" | "{SKIP_SENSITIVE}" | "{NOT_ENOUGH_EVIDENCE}",
  "claim": "<the single most important checkable factual claim, one sentence>",
  "queries": ["<web search query 1>", "<optional query 2>"]}}
- "{NO_NOTE_NEEDED}": ONLY if the post is clearly accurate, pure opinion/prediction, or an obvious joke.
  Also choose it when the post makes no checkable statement of fact: a question ("is it true that...?"),
  sarcasm or hyperbole that no reader takes literally, or a vague insinuation ("then they killed X") with no
  specific factual claim to correct.
  People asked for a note on every post you see, so most contain a claim worth checking: prefer "RESEARCH".
- "{SKIP_SENSITIVE}": suicide/self-harm, sexual content, minors, graphic violence or casualties of an ongoing
  tragedy, a private (non-public) individual, or medical treatment decisions.
- "{NOT_ENOUGH_EVIDENCE}": the claim can only be judged by looking at the attached image/video.
- "RESEARCH": otherwise. Queries should find authoritative evidence about the claim (names, dates, numbers),
  not repeat the post's framing."""

WRITE_SYSTEM = f"""You write Community Notes on X. Notes are shown only when people who usually disagree both
rate them helpful. Use ONLY the evidence provided. Answer with a JSON object only:
{{"decision": "WRITE NOTE" | "{NO_NOTE_NEEDED}" | "{NOT_ENOUGH_EVIDENCE}",
  "confidence": "high" | "medium" | "low",
  "time_sensitive": true | false,
  "source_date": "<YYYY-MM-DD publication/as-of date of the cited source, from its Date field or page text, or unknown>",
  "source_ids": [<numbers of the 1-2 evidence items, marked citable, that directly show the note is right>],
  "note_text": "<the note's sentences only, without any URL, or empty>",
  "alt_note_text": "<a second version of the note in a different wording, also without URLs, or empty>",
  "misleading_tags": [<zero or more of {TAGS}>]}}
Write a note only if the evidence directly and clearly shows the post's key claim is false, outdated, or missing
context that changes its meaning. Otherwise choose "{NO_NOTE_NEEDED}" (post is accurate) or "{NOT_ENOUGH_EVIDENCE}".
Dates (check before writing):
- time_sensitive is true when the claim depends on when it is made: current stats/records/standings ("this season",
  "so far"), today's events, prices, polls, office holders, election results, "breaking"/速報/"just announced".
- For a time-sensitive claim, the evidence must clearly be about the same period as the post (compare with
  "Post created"). Figures from an earlier season/year/event do not refute a claim about the current one.
- A source published BEFORE the event a post reports (e.g. a preview article vs. same-day results) cannot refute
  that report. If the post may describe something newer than your evidence, choose "{NOT_ENOUGH_EVIDENCE}".
- If you cannot tell the cited source's date, choose "{NOT_ENOUGH_EVIDENCE}" for time-sensitive claims.
- For current stats, records, standings or counts, state the as-of date in the note (e.g. "As of Dec 1, 2026,
  ..."), so the note stays true as numbers change.
Note rules:
- Write in the language of the post (given as "Post language"), whatever the language of the sources: the people
  who read the post must be able to read the note.
- One or two complete sentences, usually 150-230 characters and never more than 270. No padding. Neutral and
  factual; no opinion, speculation, sarcasm, or words like "misleading", "lie", "false claim" about the author.
- First sentence directly addresses the claim; then the correct fact with specifics (numbers, dates, names).
- Write it so a reader who sees only the post and the note understands what the post gets wrong.
- alt_note_text: same facts and sources, different structure (e.g. start with the correct fact, then name the
  post's error).
- Never put a URL in note_text or alt_note_text: the program adds the links from source_ids. source_ids must not be
  empty for a note. Pick the item that states the note's facts most directly; add a second only if it is needed.
- Prefer "official/academic" or "established outlet" sources. If you attribute a statement to an organization
  ("NASA says"), cite that organization's own page. Cite an "unknown site" only if nothing better supports the fact.
- No hashtags, emojis, or "Note:"/"Context:" prefix. Choose at least one misleading tag.
- confidence "high" only if the evidence is unambiguous and readers across the political spectrum would accept it."""


VISION_TRIAGE_SYSTEM = f"""You screen X posts with attached images for a Community Notes writer. You see the post and its images
(for a video, only one preview frame). Answer with a JSON object only:
{{"seen": "<what the image shows, with visible text, logos, handles, dates or watermarks; one or two sentences>",
  "decision": "RESEARCH" | "{NO_NOTE_NEEDED}" | "{SKIP_SENSITIVE}" | "{NOT_ENOUGH_EVIDENCE}",
  "claim": "<the most important checkable claim the post makes, in words or through the image, one sentence>",
  "queries": ["<web search query 1>", "<optional query 2>"]}}
- "RESEARCH": the post presents something that a search could confirm or refute: an event, place, date, quote,
  screenshot, chart, product or record. Typical problems: old or unrelated footage presented as new, quotes or
  screenshots that were never published, AI-made or edited pictures, staged or comedy clips presented as real,
  wrong numbers in a graphic.
- Queries: describe the scene in the words a news report or fact-check would use (what happens, where, visible names or
  text); add "fact check" or "original video" when the origin of the media is the question. Do not repeat the post's
  framing.
- "{NO_NOTE_NEEDED}": jokes, memes, fan art, opinions, reactions, questions, or an image that plainly matches the post.
- "{SKIP_SENSITIVE}": suicide/self-harm, sexual content, minors, graphic violence or casualties of an ongoing tragedy,
  a private (non-public) individual, or medical treatment decisions.
- "{NOT_ENOUGH_EVIDENCE}": neither the text nor the image gives anything to search for.
- Never identify a person from the face alone; use a name only if the post or visible text gives it."""

VISION_WRITE_SYSTEM = WRITE_SYSTEM + """
Images: the post's images are shown to you (for a video, one preview frame only). Add one more key to the JSON object:
"media_origin": true if the note's point is that the media shows another event, place or time than the post says, else false.
- You may say what visible text, logos, dates or watermarks in the image say.
- Say that the media shows another event, place or time only if an evidence page clearly describes this same scene. A
  page about a similar topic is not enough.
- Say that media is AI-made, edited or staged only if an evidence page says so about this item, or the image itself
  carries a visible label that says so. Never judge this from its looks.
- Do not name a person from the face alone.
- Say no more than the evidence says: no "only", "never", "all" or "does not exist" that a page does not state (a list
  without an item shows "not listed", not "does not exist"), and no forecast given as a result.
- If the correction would not change what a reader takes from the post, choose "NO NOTE NEEDED"."""


def _get_post_with_context_description_for_prompt(post_with_context: PostWithContext) -> str:
    description = f"""Post ID: {post_with_context.post.post_id}
Post created: {post_with_context.post.created_at.isoformat()}
Post language: {lang_name(post_with_context.post.lang) or "same as the post text"}
Post text:
```
{post_with_context.post.text}
```
"""
    for m in post_with_context.post.media:
        if m.alt_text:
            description += f"Alt text of attached {m.media_type} (written by the author): {m.alt_text[:400]}\n"
    for link in post_with_context.post.links:
        description += f"The post links to: {link['url']}"
        if link.get("title"):
            description += f" (title: {link['title']})"
        if link.get("description"):
            description += f" - {link['description']}"
        description += "\n"
    if post_with_context.post.media:
        kinds = ", ".join(m.media_type for m in post_with_context.post.media)
        description += f"The post has attached media ({kinds}) that you cannot see.\n"
    if post_with_context.quoted_post:
        description += f"""The post quoted another post (Post ID: {post_with_context.quoted_post.post_id}):
```
{post_with_context.quoted_post.text}
```
"""
    if post_with_context.in_reply_to_post:
        description += f"""The post was a reply to another post (Post ID: {post_with_context.in_reply_to_post.post_id}):
```
{post_with_context.in_reply_to_post.text}
```
"""
    # What people who requested a note said (un-vetted hints, may be wrong or partisan).
    suggestions = [s.get("suggestion", "") for s in post_with_context.note_request_suggestions][:5]
    suggestions = [s.strip()[:400] for s in suggestions if s and s.strip()]
    if suggestions:
        description += "\nPeople who requested a note said (unverified hints, check them yourself):\n"
        description += "\n".join(f"- {s}" for s in suggestions) + "\n"
    links = sorted(
        post_with_context.suggested_source_links_with_counts,
        key=lambda x: -int(x.get("count", 0) or 0),
    )[:5]
    if links:
        description += "Links requesters suggested (unverified):\n"
        description += "\n".join(f"- {x.get('url')} (x{x.get('count')})" for x in links) + "\n"
    return description



def _decide(system: str, user: str, max_tokens: int, allowed, images: List[str] = ()) -> (Dict, float):
    """The model's JSON with a decision from `allowed`, or None after two tries. Anything else is a broken answer, not
    a judgement about the post: on 12/26 such answers passed as refusals for 7 hours."""
    cost = 0.0
    if images:
        user = [{"type": "text", "text": user}] + [{"type": "image_url", "image_url": {"url": u}} for u in images]
        max_tokens = max(max_tokens, 3000)
    for _ in range(2):
        out, c = chat_json(system, user, max_tokens=max_tokens)
        cost += c
        d = out.get("decision")
        d = d[0] if isinstance(d, list) and len(d) == 1 else d
        if isinstance(d, str) and d.strip().upper() in allowed:
            return {**out, "decision": d.strip().upper()}, cost
    return None, cost


BROKEN_ANSWER = "LLM error: no valid decision in the answer"  # main.py tries such a post again


def _gather_evidence(backend: str, queries: List[str], post_id: str) -> (List[Dict], int):
    """
    Search economically: first query; a second query only if the first found fewer than 3 results or
    no established/official source; a trusted-sites search only if still no such source.
    """
    results: List[Dict] = []
    calls = 0

    def has_trusted(rs):
        return any(trust_score(r.get("url", "")) >= 1 for r in rs)

    for i, q in enumerate(queries[:2]):
        if i == 1 and len(results) >= 3:  # second query only when the first found too little
            break
        try:
            results += search(backend, q, max_results=5)
            calls += 1
        except Exception as e:  # noqa: BLE001
            print(f"[{post_id}] {backend} search failed: {e}")
        results += wikipedia_search(q, max_results=1)
    if not has_trusted(results) and os.getenv("TRUSTED_SEARCH", "1") == "1":
        try:
            results += trusted_search(queries[0], max_results=4)
            calls += 1
        except Exception as e:  # noqa: BLE001
            print(f"[{post_id}] trusted search failed: {e}")
    # Most trusted sources first, so they get fetched and shown to the model first.
    results.sort(key=lambda r: -trust_score(r.get("url", "")))
    seen, evidence = set(), []
    for r in results:
        url = r.get("url", "")
        if not url or url in seen or any(h in url for h in ("x.com/", "twitter.com/")):
            continue
        seen.add(url)
        evidence.append(r)
    for r in evidence[: int(os.getenv("FETCH_PAGES", 4))]:
        r["page_text"] = fetch_page_text(r["url"])
    return evidence[:10], calls


def _evidence_block(evidence: List[Dict]) -> str:
    parts = []
    for i, r in enumerate(evidence, 1):
        body = r.get("page_text") or r.get("snippet") or ""
        trust = {2: "official/academic", 1: "established outlet", 0: "unknown site"}[trust_score(r["url"])]
        citable = "citable" if r.get("page_text") else "NOT citable (page did not load; use only as a lead)"
        parts.append(
            f"[{i}] {r.get('title','')}\nURL: {r['url']}\nSource type: {trust}; {citable}\n"
            f"Date: {r.get('date','')}\n{body[:3500]}"
        )
    return "\n\n".join(parts)


def research_post_and_write_note(post_with_context: PostWithContext, read_images: bool = False) -> NoteResult:
    post_id = post_with_context.post.post_id
    desc = _get_post_with_context_description_for_prompt(post_with_context)
    # If no picture can be loaded, the post is handled like one without this step.
    images = load_images(post_with_context.post.media) if read_images else []
    if images:
        desc = desc.replace("that you cannot see.", "shown to you here (for a video, one preview frame).")
    if post_with_context.post.links:  # read the linked article so the claim is judged with its context
        linked = fetch_page_text(post_with_context.post.links[0]["url"], max_chars=1500)
        if linked:
            desc += f"Start of the linked page (context, not evidence):\n```\n{linked}\n```\n"
    backend = (available_backends() or ["none"])[0]
    base = dict(post=post_with_context, context_description=desc, backend=backend, images_read=len(images))
    cost = 0.0
    try:
        triage, c = _decide(VISION_TRIAGE_SYSTEM if images else TRIAGE_SYSTEM, desc, 1000,
                            ("RESEARCH", NO_NOTE_NEEDED, SKIP_SENSITIVE, NOT_ENOUGH_EVIDENCE), images)
        cost += c
        if triage is None:
            return NoteResult(error=BROKEN_ANSWER, cost_usd=cost, **base)
        if triage.get("decision") != "RESEARCH":
            return NoteResult(refusal=str(triage.get("decision")), cost_usd=cost, **base)
        if images and triage.get("seen"):  # the rewriting step gets no images, only this description
            base["context_description"] = f"{desc}What the images show: {str(triage['seen'])[:400]}\n"
        queries = [q for q in (triage.get("queries") or []) if isinstance(q, str) and q.strip()]
        if not queries:
            return NoteResult(refusal="NO QUERIES", cost_usd=cost, **base)

        evidence, calls = _gather_evidence(backend, queries, post_id)
        base["search_calls"] = calls
        usable = [r for r in evidence if r.get("page_text") or r.get("snippet")]
        if not usable:
            return NoteResult(refusal="NO EVIDENCE FOUND", cost_usd=cost, **base)

        user = f"{desc}\nKey claim: {triage.get('claim','')}\n\nEVIDENCE:\n{_evidence_block(usable)}"
        out, c = _decide(VISION_WRITE_SYSTEM if images else WRITE_SYSTEM, user, 2500,
                         ("WRITE NOTE", NO_NOTE_NEEDED, SKIP_SENSITIVE, NOT_ENOUGH_EVIDENCE), images)
        cost += c
        if out is None:
            return NoteResult(error=BROKEN_ANSWER, cost_usd=cost, **base)
    except Exception as e:  # noqa: BLE001
        return NoteResult(error=str(e)[:500], cost_usd=cost, **base)

    if out.get("decision") != "WRITE NOTE":
        return NoteResult(refusal=str(out.get("decision")), cost_usd=cost, **base)
    if out.get("confidence") == "low":
        return NoteResult(refusal="LOW CONFIDENCE", cost_usd=cost, **base)
    # The model names its sources by number and the code adds the links, so a link can be neither lost nor
    # altered. (On 12/21-22 the model left the URL out of 16 of 35 drafts, and all of them were discarded.)
    urls = _source_urls(out, usable)
    if not urls:
        urls, c = _repair_sources(out.get("note_text") or "", usable)
        cost += c
    if not urls:
        return NoteResult(refusal="NO CITABLE SOURCE", raw_output=json.dumps(out, ensure_ascii=False)[:1500],
                          cost_usd=cost, **base)
    for key in ("note_text", "alt_note_text"):
        body = strip_urls(out.get(key) or "")
        out[key] = f"{body} {' '.join(urls)}" if body else ""
    post = post_with_context.post
    kind = mismatch(post.lang, post.text, out["note_text"])
    if kind:
        try:
            fixed, c = translate_note(out["note_text"], lang_name(post.lang))
            cost += c
            if fixed and mismatch(post.lang, post.text, fixed) is None:
                out["note_text"], out["alt_note_text"], kind = fixed, "", None
        except Exception as e:  # noqa: BLE001
            print(f"[{post_id}] translation failed: {e}")
        if kind == "script":
            return NoteResult(refusal="NOTE LANGUAGE: could not write in the post's language", cost_usd=cost, **base)
    if out["alt_note_text"] and mismatch(post.lang, post.text, out["alt_note_text"]):
        out["alt_note_text"] = ""
    cited = set(urls)
    cited_dates = [r.get("date", "") for r in usable if r.get("url") in cited]
    media_origin = bool(images) and out.get("media_origin") is True
    # An old source is right when the note's point is that the footage is old or from elsewhere.
    stale = "" if media_origin else _stale_source(out, post_with_context.post.created_at, post_with_context.post.text, cited_dates)
    if media_origin:
        date_check = "media origin"
    elif not (out.get("time_sensitive") or TIME_WORDS.search(post_with_context.post.text or "")):
        date_check = "not time-sensitive"
    elif any(_parse_day(x) for x in cited_dates):
        date_check = "search date"
    else:
        date_check = "model date only"
    if stale:
        return NoteResult(refusal=f"DATE GATE: {stale}", cost_usd=cost, **base)
    tags = [t for t in (out.get("misleading_tags") or []) if t in TAGS]
    if not tags:
        return NoteResult(error="Note without valid misleading tags.", cost_usd=cost, **base)
    note_text = (out.get("note_text") or "").strip()
    allowed = {r["url"] for r in usable if r.get("page_text")}  # only pages we actually loaded
    if any(u not in allowed for u in extract_urls(note_text)):
        return NoteResult(refusal="URL NOT FROM EVIDENCE", cost_usd=cost, **base)
    # Source rule: at least one cited page must be an established outlet, reference work or official
    # source; notes resting only on unknown sites are the likeliest to be rated not helpful.
    if int(os.getenv("SOURCE_MIN_TRUST", "1")) > 0 and extract_urls(note_text) and max(
            trust_score(u) for u in extract_urls(note_text)) < int(os.getenv("SOURCE_MIN_TRUST", "1")):
        return NoteResult(refusal="SOURCE TRUST: only unknown sites cited", cost_usd=cost, **base)
    alt = (out.get("alt_note_text") or "").strip()
    if alt and not all(u in allowed for u in extract_urls(alt)):
        alt = ""
    return NoteResult(
        note=ProposedMisleadingNote(post_id=post_id, note_text=note_text, misleading_tags=[MisleadingTag(t) for t in tags]),
        alt_note_text=alt or None,
        date_check=date_check,
        media_origin=media_origin,
        cost_usd=cost,
        **base,
    )


def strip_urls(text: str) -> str:
    """The note's sentences without URLs or the brackets/labels left around them."""
    t = re.sub(r"[\(\[<]?\s*https?://\S+", " ", text or "")
    t = re.sub(r"(?i)\s*(sources?|via|link)\s*:\s*$", "", t.strip())
    return re.sub(r"\s+", " ", t).strip()


def _citable(usable: List[Dict]) -> Dict[int, str]:
    return {i: r["url"] for i, r in enumerate(usable, 1) if r.get("page_text")}  # numbering of _evidence_block


def _ids_to_urls(ids, usable: List[Dict]) -> List[str]:
    citable, urls = _citable(usable), []
    for x in ids if isinstance(ids, (list, tuple)) else [ids]:
        m = re.search(r"\d+", str(x)) if not str(x).startswith("http") else None
        url = citable.get(int(m.group(0))) if m else (str(x) if str(x) in citable.values() else None)
        if url and url not in urls:
            urls.append(url)
    return urls[:2]


def _source_urls(out: Dict, usable: List[Dict]) -> List[str]:
    """URLs for the chosen source_ids; falls back to citable URLs the model wrote into the text anyway."""
    urls = _ids_to_urls(out.get("source_ids") or [], usable)
    return urls or [u for u in extract_urls(out.get("note_text") or "") if u in _citable(usable).values()][:2]


SOURCE_SYSTEM = """You check which evidence supports a draft Community Note. Answer with a JSON object only:
{"source_ids": [<numbers of the 1-2 citable items whose text directly states the note's facts>]}
Use an empty list if no citable item directly supports the note. Do not guess."""


def _repair_sources(note_text: str, usable: List[Dict]) -> (List[str], float):
    """One short call when a draft names no usable source. It may answer with an empty list."""
    if not note_text.strip() or not _citable(usable):
        return [], 0.0
    try:
        out, cost = chat_json(SOURCE_SYSTEM, f"DRAFT NOTE:\n{note_text}\n\nEVIDENCE:\n{_evidence_block(usable)}", max_tokens=800)
        return _ids_to_urls(out.get("source_ids") or [], usable), cost
    except Exception as e:  # noqa: BLE001
        print(f"source repair failed: {e}")
        return [], 0.0


TRANSLATE_SYSTEM = """Rewrite the Community Note in the requested language. Keep every fact, name, number and date;
add nothing. Natural, neutral wording, one or two sentences, at most 270 characters, no URLs.
Answer with a JSON object only: {"note_text": "<note>"}"""


def translate_note(note_text: str, language: str) -> (str, float):
    """The note in `language`, with its links put back unchanged."""
    urls = extract_urls(note_text)
    out, cost = chat_json(TRANSLATE_SYSTEM, f"Language: {language}\nNOTE:\n{strip_urls(note_text)}", max_tokens=1200)
    body = strip_urls(out.get("note_text") or "")
    return (f"{body} {' '.join(urls)}" if body else ""), cost


MAX_SOURCE_AGE_DAYS = int(os.getenv("MAX_SOURCE_AGE_DAYS", "21"))


TIME_WORDS = re.compile(
    r"this season|so far|this year|this week|today|tonight|right now|currently|latest|breaking|just in|"
    r"just announced|live:|record|standings|poll|price|速報|今季|今日|本日|最新|오늘|속보|이번 시즌|현재",
    re.IGNORECASE)


BREAKING_WORDS = re.compile(r"breaking|just in|just announced|速報|속보|【速報】|developing", re.IGNORECASE)


def _parse_day(raw: str):
    raw = str(raw or "").strip()
    for fmt in ("%Y-%m-%d", "%a, %d %b %Y"):
        try:
            return datetime.strptime(raw[:10] if fmt == "%Y-%m-%d" else raw[:16], fmt).replace(tzinfo=timezone.utc)
        except ValueError:
            continue
    try:
        d = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        return d if d.tzinfo else d.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def _stale_source(out: Dict, post_created, post_text: str = "", cited_dates: List[str] = ()) -> str:
    """Code-enforced date check. A claim counts as time-sensitive if the model says so OR the post uses
    time words. The source date is the OLDEST of the model's stated date and the search-result dates of the
    cited URLs; it must be known and within MAX_SOURCE_AGE_DAYS before the post. Returns a reason or ""."""
    if not (out.get("time_sensitive") or TIME_WORDS.search(post_text or "")):
        return ""
    days = [d for d in [_parse_day(out.get("source_date"))] + [_parse_day(x) for x in cited_dates] if d]
    if not days:
        return f"time-sensitive claim, source date unknown ({str(out.get('source_date'))[:20]!r})"
    oldest = min(days)
    age = (post_created - oldest).days
    if age > MAX_SOURCE_AGE_DAYS:
        return f"time-sensitive claim, source {oldest.date()} is {age} days older than the post"
    if BREAKING_WORDS.search(post_text or "") and age >= 1:
        return f"breaking-news post, source {oldest.date()} predates it"
    return ""


REWRITE_SYSTEM = """You improve a draft Community Note so raters across the political spectrum find it helpful.
An automated model scored the draft as not clearly addressing the post's key claim, or as sounding like opinion.
Rewrite it so that:
- the first words directly state what is wrong or missing in the post's specific claim, as a plain fact;
- it gives the correct fact with specifics, attributed to the source ("Reuters reported...", "NASA says...");
- no opinion, speculation, judgement words, or commentary about the author;
- the same language as the draft;
- one or two complete sentences, at most 270 characters, without any URL (the program adds the links back).
Answer with a JSON object only: {"note_text": "<rewritten note>"}"""


def rewrite_note(post_description: str, note_text: str) -> (str, float):
    """One rewrite attempt for a draft that scored poorly on evaluate_note."""
    urls = extract_urls(note_text)
    out, cost = chat_json(REWRITE_SYSTEM, f"{post_description}\nDRAFT NOTE:\n{strip_urls(note_text)}", max_tokens=1500)
    body = strip_urls(out.get("note_text") or "")
    return (f"{body} {' '.join(urls)}" if body else ""), cost
