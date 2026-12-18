"""
Evidence gathering with retrieval-only tools (no closed-model research APIs, per the bonus-prize rules):
  - Tavily search (raw results only; include_answer is off)
  - AskNews news search (article title/url/date/summary text)
  - our own page fetch (plain HTTP GET, HTML stripped)
Backend is chosen per post: SEARCH_BACKEND = tavily | asknews | ab (ab = split by post id, for comparison).
"""

import hashlib
import html
import os
import re
from typing import Dict, List

import requests

_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; note-writer-research/1.0)"}


FORCE: Dict[str, str] = {}  # post_id -> backend, set when the preferred backend is out of budget


def backend_for(post_id: str) -> str:
    if post_id in FORCE:
        return FORCE[post_id]
    mode = os.getenv("SEARCH_BACKEND", "tavily").strip().lower()
    if mode in ("tavily", "asknews"):
        return mode
    return "tavily" if int(hashlib.sha1(post_id.encode()).hexdigest(), 16) % 2 == 0 else "asknews"


def tavily_search(query: str, max_results: int = 5, include_domains: List[str] = None) -> List[Dict]:
    resp = requests.post(
        "https://api.tavily.com/search",
        headers={"Authorization": f"Bearer {os.getenv('TAVILY_API_KEY', '')}", "Content-Type": "application/json"},
        json={
            "query": query[:380],
            "search_depth": "basic",  # 1 credit
            "max_results": max_results,
            "include_answer": False,  # no LLM-written answer
            "include_raw_content": False,
            **({"include_domains": include_domains} if include_domains else {}),
        },
        timeout=60,
    )
    resp.raise_for_status()
    return [
        {"url": r.get("url", ""), "title": r.get("title", ""), "snippet": (r.get("content") or "")[:1200],
         "date": r.get("published_date", "")}
        for r in resp.json().get("results", [])
    ]


_asknews_sdk = None


def asknews_search(query: str, max_results: int = 5) -> List[Dict]:
    global _asknews_sdk
    if _asknews_sdk is None:
        from asknews_sdk import AskNewsSDK

        _asknews_sdk = AskNewsSDK(api_key=os.getenv("ASKNEWS_API_KEY"), scopes=["news"])
    # "latest news" = last 48 h, 1 credit per search; "news knowledge" (archive) costs 5 credits.
    strategy = os.getenv("ASKNEWS_STRATEGY", "latest news")
    resp = _asknews_sdk.news.search_news(
        query=query[:380], n_articles=max_results, return_type="dicts", method="nl", strategy=strategy,
        languages=[os.getenv("ASKNEWS_LANG", "en")],
    )
    out = []
    for a in (resp.as_dicts or []):
        d = a if isinstance(a, dict) else a.model_dump()
        out.append({
            "url": str(d.get("article_url") or d.get("url") or ""),
            "title": d.get("eng_title") or d.get("title") or "",
            "snippet": (d.get("summary") or "")[:1200],
            "date": str(d.get("pub_date") or ""),
        })
    return out


# User-generated, AI-generated or social sites rarely persuade raters across perspectives.
LOW_QUALITY_HOSTS = (
    "quora.com", "reddit.com", "pinterest.", "facebook.com", "instagram.com", "tiktok.com", "medium.com",
    "factpage.ai", "x.com", "twitter.com", "threads.net", "threads.com", "linkedin.com", "substack.com", "blogspot.",
    "mediamass.net", "pulsapi.com", "desperateminds.com", "compoundladder.com",
    "bsky.app", "t.me", "tumblr.com", "vk.com", "weibo.com", "youtube.com", "youtu.be",
)


def _ok_source(url: str) -> bool:
    host = re.sub(r"^https?://", "", url).split("/")[0].lower()
    return not any(h in host for h in LOW_QUALITY_HOSTS)


TRUSTED_SUFFIXES = (".gov", ".mil", ".edu", ".int", ".gov.uk", ".ac.uk", ".gc.ca", ".gov.au", ".europa.eu")
TRUSTED_HOSTS = (
    "wikipedia.org", "who.int", "un.org", "nasa.gov", "noaa.gov", "cdc.gov", "nih.gov", "census.gov",
    "reuters.com", "apnews.com", "bbc.com", "bbc.co.uk", "npr.org", "pbs.org", "nytimes.com", "washingtonpost.com",
    "wsj.com", "ft.com", "theguardian.com", "economist.com", "bloomberg.com", "cnbc.com", "cnn.com", "foxnews.com",
    "abcnews.go.com", "cbsnews.com", "nbcnews.com", "aljazeera.com", "dw.com", "france24.com", "politico.com",
    "factcheck.org", "politifact.com", "snopes.com", "fullfact.org", "afp.com", "britannica.com", "nature.com",
    "science.org", "scientificamerican.com", "nationalgeographic.com", "smithsonianmag.com", "britannica.com",
    "worldbank.org", "imf.org", "oecd.org", "statista.com", "ourworldindata.org", "pewresearch.org",
    # Major non-English outlets and wire services (the feed is multilingual)
    "nhk.or.jp", "asahi.com", "yomiuri.co.jp", "mainichi.jp", "nikkei.com", "jiji.com", "kyodonews.net",
    "sankei.com", "tokyo-np.co.jp", "elpais.com", "elmundo.es", "rtve.es", "efe.com", "lemonde.fr",
    "lefigaro.fr", "francetvinfo.fr", "spiegel.de", "zeit.de", "tagesschau.de", "faz.net", "corriere.it",
    "repubblica.it", "ansa.it", "folha.uol.com.br", "g1.globo.com", "estadao.com.br", "clarin.com",
    "lanacion.com.ar", "eluniversal.com.mx", "yna.co.kr", "kbs.co.kr", "chosun.com", "joongang.co.kr",
    "hani.co.kr", "scmp.com", "straitstimes.com", "thehindu.com", "abc.net.au", "cbc.ca", "dpa.com",
    "aa.com.tr", "bbc.com", "espn.com", "skysports.com", "uefa.com", "fifa.com", "nba.com", "nfl.com",
)


def trust_score(url: str) -> int:
    """2 = official/academic, 1 = established outlet or reference work, 0 = unknown."""
    host = re.sub(r"^https?://", "", url).split("/")[0].lower()
    if host.endswith(TRUSTED_SUFFIXES) or host.endswith((".gov.kr", ".go.kr", ".go.jp", ".gob.es", ".gob.mx",
                                                          ".gouv.fr", ".gov.br", ".bund.de", ".gov.in")):
        return 2
    if any(host == h or host.endswith("." + h) for h in TRUSTED_HOSTS):
        return 1
    return 0


def serper_search(query: str, max_results: int = 5) -> List[Dict]:
    """Google results via serper.dev (title, link, snippet only; no generated answer)."""
    resp = requests.post("https://google.serper.dev/search",
                         headers={"X-API-KEY": os.getenv("SERPER_API_KEY", ""), "Content-Type": "application/json"},
                         json={"q": query[:380], "num": max_results}, timeout=30)
    resp.raise_for_status()
    return [{"url": r.get("link", ""), "title": r.get("title", ""), "snippet": (r.get("snippet") or "")[:1200],
             "date": r.get("date", "")} for r in resp.json().get("organic", [])]


def exa_search(query: str, max_results: int = 5, include_domains: List[str] = None) -> List[Dict]:
    """Exa search, URLs/titles/dates only (no contents, no answer endpoint)."""
    resp = requests.post("https://api.exa.ai/search",
                         headers={"x-api-key": os.getenv("EXA_API_KEY", ""), "Content-Type": "application/json"},
                         json={"query": query[:380], "type": "lite", "numResults": max_results,
                               **({"includeDomains": include_domains} if include_domains else {})}, timeout=30)
    resp.raise_for_status()
    return [{"url": r.get("url", ""), "title": r.get("title") or "", "snippet": "",
             "date": r.get("publishedDate") or ""} for r in resp.json().get("results", [])]


# Search chain: the first backend that has a key, is not exhausted and is within its daily budget is used.
SEARCH_ORDER = [b.strip() for b in os.getenv("SEARCH_ORDER", "exa,tavily,serper").split(",") if b.strip()]
EXHAUSTED: set = set()          # backends that answered with a quota/auth error in this run
USAGE: Dict[str, int] = {}      # calls per backend in this run
FAILS: Dict[str, int] = {}      # consecutive failures per backend
BUDGET_OK = lambda backend: True  # noqa: E731  (set by main.py from the ledger)
_FUNCS = {"serper": serper_search, "exa": exa_search, "tavily": tavily_search, "asknews": asknews_search}


def available_backends() -> List[str]:
    return [b for b in SEARCH_ORDER
            if os.getenv(f"{b.upper()}_API_KEY") and b not in EXHAUSTED and BUDGET_OK(b)]


def search(backend: str, query: str, max_results: int = 5) -> List[Dict]:
    """`backend` is kept for compatibility; the chain in SEARCH_ORDER decides. Raises if none is usable."""
    last = None
    for b in available_backends():
        try:
            results = _FUNCS[b](query, max_results + 3)
        except requests.HTTPError as e:
            code = e.response.status_code if e.response is not None else 0
            if code in (401, 402, 403, 429, 432, 433):
                EXHAUSTED.add(b)
                print(f"search backend {b} unavailable (HTTP {code}); trying the next one")
            last = e
            continue
        except Exception as e:  # noqa: BLE001
            last = e
            FAILS[b] = FAILS.get(b, 0) + 1
            if FAILS[b] >= 3:
                EXHAUSTED.add(b)
            continue
        FAILS[b] = 0
        USAGE[b] = USAGE.get(b, 0) + 1
        return [r for r in results if _ok_source(r.get("url", ""))][:max_results]
    raise RuntimeError(f"no search backend available ({last})")


def wikipedia_search(query: str, max_results: int = 2) -> List[Dict]:
    """Free fallback for settled facts."""
    try:
        r = requests.get(
            "https://en.wikipedia.org/w/api.php",
            params={"action": "query", "list": "search", "srsearch": query[:200], "format": "json", "srlimit": max_results},
            headers={"User-Agent": "cn-note-writer/1.0 (automated research; python-requests)"}, timeout=20,
        )
        hits = r.json().get("query", {}).get("search", [])
    except Exception:  # noqa: BLE001
        return []
    return [
        {"url": "https://en.wikipedia.org/wiki/" + h["title"].replace(" ", "_"), "title": h["title"],
         "snippet": re.sub(r"<[^>]+>", "", h.get("snippet", "")), "date": ""}
        for h in hits
    ]


def fetch_page_text(url: str, max_chars: int = 5000) -> str:
    """Plain GET; returns visible text or '' if the page does not load with HTTP 200."""
    try:
        r = requests.get(url, headers=_HEADERS, timeout=20)
    except requests.RequestException:
        return ""
    if r.status_code != 200 or "html" not in r.headers.get("Content-Type", "html"):
        return ""
    t = re.sub(r"(?is)<(script|style|noscript|svg|header|footer|nav)[^>]*>.*?</\1>", " ", r.text)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    t = html.unescape(re.sub(r"\s+", " ", t)).strip()
    return t[:max_chars]


def trusted_search(query: str, max_results: int = 5) -> List[Dict]:
    """Search limited to official, reference and established-news sites (Exa or Tavily domain filter)."""
    domains = list(dict.fromkeys(TRUSTED_HOSTS))[:60]
    for b in ("exa", "tavily"):
        if b in available_backends():
            try:
                rs = (exa_search if b == "exa" else tavily_search)(query, max_results, include_domains=domains)
            except requests.HTTPError as e:
                if e.response is not None and e.response.status_code in (401, 402, 403, 429, 432, 433):
                    EXHAUSTED.add(b)
                continue
            USAGE[b] = USAGE.get(b, 0) + 1
            return rs
    return []
