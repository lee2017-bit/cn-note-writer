"""
Checks every draft must pass before it is submitted. These apply to the pipeline as a whole;
no human looks at or picks individual notes.

- skip posts flagged possibly_sensitive or matching sensitive topics
- note length, at least one URL, no hashtags/emojis
- every URL in the note must load (HTTP 200) and not be an X/Twitter link
"""

import re
from typing import List, Optional, Tuple

import requests

URL_RE = re.compile(r"https?://[^\s\"<>]+")

# Topics where an automated note is too risky. Matched case-insensitively on post text.
# Kept deliberately broad: skipping a post only costs one candidate.
SENSITIVE_PATTERNS = [
    r"\bsuicid", r"\bself[- ]harm", r"\bchild (abuse|porn)", r"\bcsam\b", r"\bminor[s]? (nude|sex)",
    r"\brape[ds]?\b", r"\bsexual assault", r"\bnude[s]?\b", r"\bporn",
    r"\bbehead", r"\bgore\b", r"\bdeath toll", r"\bcasualt(y|ies)\b", r"\bmass shooting",
    r"\bterror(ist|ism) attack", r"\bmissing (child|person|girl|boy)",
    r"\bdoxx?", r"\bhome address\b",
    r"\bdosage\b", r"\bstop taking (your )?med",
]
_SENSITIVE_RE = re.compile("|".join(SENSITIVE_PATTERNS), re.IGNORECASE)

BLOCKED_URL_HOSTS = ("x.com", "twitter.com", "t.co", "grok.com")

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; note-writer-link-check/1.0)"}


def sensitive_reason(text: str, possibly_sensitive: bool) -> Optional[str]:
    if possibly_sensitive:
        return "possibly_sensitive flag"
    m = _SENSITIVE_RE.search(text or "")
    if m:
        return f"sensitive topic ({m.group(0)!r})"
    return None


def _trim_url(url: str) -> str:
    """Drop sentence punctuation after a URL but keep balanced brackets, e.g. .../wiki/Mercury_(planet)."""
    while url and (url[-1] in ".,;:!?'" or (url[-1] == ")" and url.count(")") > url.count("("))
                   or (url[-1] == "]" and url.count("]") > url.count("["))):
        url = url[:-1]
    return url


def extract_urls(note_text: str) -> List[str]:
    return [_trim_url(u) for u in URL_RE.findall(note_text or "")]


def _host(url: str) -> str:
    return re.sub(r"^https?://", "", url).split("/")[0].split(":")[0].lower()


def check_url(url: str, timeout: float = 15.0) -> Tuple[bool, str]:
    host = _host(url)
    if any(host == h or host.endswith("." + h) for h in BLOCKED_URL_HOSTS):
        return False, f"X/Twitter link not accepted as a source: {url}"
    try:
        r = requests.get(url, headers=_HEADERS, timeout=timeout, allow_redirects=True, stream=True)
        status = r.status_code
        r.close()
    except requests.RequestException as e:
        return False, f"unreachable {url}: {type(e).__name__}"
    if status != 200:
        return False, f"HTTP {status} for {url}"
    return True, "ok"


def x_length(text: str) -> int:
    """Length as X counts it for notes: each URL counts as one character (contest page: "URLs don't count";
    X's own writer: "counting each source URL as a single character")."""
    return len(re.sub(r"https?://\S+", "x", text or ""))


def check_note_text(note_text: str, check_links: bool = True) -> Optional[str]:
    """Return None if the note passes, else the reason it fails."""
    text = (note_text or "").strip()
    if not text:
        return "empty note"
    if x_length(text) > 280:
        return f"too long ({x_length(text)} chars, each URL counted as 1)"
    if "#" in text:
        return "contains a hashtag"
    if re.search(r"[\U0001F300-\U0001FAFF☀-➿]", text):
        return "contains an emoji"
    if re.match(r"(?i)^\s*(community )?note\s*:", text):
        return "starts with a 'Note:' label"
    urls = extract_urls(text)
    if not urls:
        return "no source URL"
    if check_links:
        for url in urls:
            ok, why = check_url(url)
            if not ok:
                return why
    return None
