"""Offline tests for the draft format path: links, language, length, health check. Run: python -m pytest tests -q"""

import os
import sys
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import health  # noqa: E402
import main  # noqa: E402
import note_writer.write_note as wn  # noqa: E402
from data_models import NoteResult, Post, PostWithContext  # noqa: E402
from guard import check_note_text, extract_urls, x_length  # noqa: E402
from language import is_english, mismatch  # noqa: E402
from ledger import Ledger  # noqa: E402
from note_writer import llm_util  # noqa: E402

A = "https://en.wikipedia.org/wiki/Mercury_(planet)"
B = "https://www.reuters.com/world/some-story-2026-12-20/"
C = "https://blocked.example.com/page"
EVIDENCE = [
    {"url": A, "title": "a", "page_text": "text a", "date": "2026-12-20"},
    {"url": C, "title": "c", "snippet": "only a snippet", "page_text": "", "date": ""},
    {"url": B, "title": "b", "page_text": "text b", "date": "2026-12-20"},
]
NOTE = "The planet has no moons. NASA lists Mercury and Venus as the only planets in the solar system without one."


def run(monkeypatch, replies, text="Mercury has two moons", lang="en"):
    """Run the writer with stubbed model replies; returns (result, prompts sent)."""
    sent, queue = [], [{"decision": "RESEARCH", "claim": "c", "queries": ["q"]}] + list(replies)

    def fake(system, user, max_tokens=0):
        sent.append((system, user))
        return queue.pop(0), 0.001
    monkeypatch.setattr(wn, "chat_json", fake)
    monkeypatch.setattr(wn, "_gather_evidence", lambda *a: ([dict(e) for e in EVIDENCE], 1))
    post = Post(post_id="1", author_id="2", created_at=datetime(2026, 12, 21, tzinfo=timezone.utc), text=text, media=[], lang=lang)
    return wn.research_post_and_write_note(PostWithContext(post=post)), sent


def draft(**kw):
    return {"decision": "WRITE NOTE", "confidence": "high", "time_sensitive": False, "source_date": "2026-12-20",
            "source_ids": [1], "note_text": NOTE, "alt_note_text": "", "misleading_tags": ["factual_error"], **kw}


@pytest.mark.parametrize("ids,urls", [([1], [A]), (["[3]"], [B]), ([3, 1], [B, A]), ([1, 1], [A]), (3, [B]), ([1, 3, 1, 2], [A, B]), ([B], [B])])
def test_ids_become_links(monkeypatch, ids, urls):
    r, _ = run(monkeypatch, [draft(source_ids=ids, alt_note_text="Alt. " + NOTE)])
    assert r.note.note_text == f"{NOTE} {' '.join(urls)}" and extract_urls(r.note.note_text) == urls
    assert extract_urls(r.alt_note_text) == urls and check_note_text(r.note.note_text, check_links=False) is None


def test_model_writes_link_anyway(monkeypatch):
    r, _ = run(monkeypatch, [draft(source_ids=[], note_text=f"{NOTE} Source: {B}")])
    assert r.note.note_text == f"{NOTE} {B}"
    r, _ = run(monkeypatch, [draft(source_ids=[1], note_text=f"{NOTE} https://invented.example.com/x")])
    assert r.note.note_text == f"{NOTE} {A}"


def test_missing_source_is_repaired_or_refused(monkeypatch):
    r, sent = run(monkeypatch, [draft(source_ids=[]), {"source_ids": [3]}])
    assert extract_urls(r.note.note_text) == [B] and len(sent) == 3
    for ids in ([], [2], [9]):  # none / not citable / not existing
        r, _ = run(monkeypatch, [draft(source_ids=[2]), {"source_ids": ids}])
        assert r.refusal == "NO CITABLE SOURCE" and "source_ids" in r.raw_output


@pytest.mark.parametrize("bad", [None, False, "That is not enough evidence.", ["RESEARCH", "x"], "", "WRITE NOTE"])
def test_broken_decision_is_an_error_to_retry_not_a_refusal(monkeypatch, bad):
    sent = []
    monkeypatch.setattr(wn, "chat_json", lambda s, u, max_tokens=0: (sent.append(1), ({"decision": bad}, 0.001))[1])
    post = Post(post_id="1", author_id="2", created_at=datetime(2026, 12, 21, tzinfo=timezone.utc), text="x", media=[])
    r = wn.research_post_and_write_note(PostWithContext(post=post))
    assert r.refusal is None and r.error.startswith("LLM error") and len(sent) == 2 and r.cost_usd == pytest.approx(0.002)


def test_harmless_variants_of_a_decision_are_read(monkeypatch):
    r, _ = run(monkeypatch, [draft(decision="Write Note")])
    assert r.note
    r, _ = run(monkeypatch, [draft(decision=["No Note Needed"])])
    assert r.refusal == "NO NOTE NEEDED"


def test_request_has_no_json_mode(monkeypatch):
    seen = {}

    class Reply:
        status_code = 200

        def json(self):
            return {"model": "m", "usage": {}, "choices": [{"message": {"content": '{"a": 1}'}}]}
    monkeypatch.setattr(llm_util.requests, "post", lambda *a, **k: (seen.update(k["json"]), Reply())[1])
    llm_util.chat_json("s", "u")
    assert "response_format" not in seen


def test_date_gate_sees_appended_links(monkeypatch):
    r, _ = run(monkeypatch, [draft(time_sensitive=True, source_date="unknown")])
    assert r.note and r.date_check == "search date"
    monkeypatch.setitem(EVIDENCE[0], "date", "2026-03-01")
    r, _ = run(monkeypatch, [draft(time_sensitive=True, source_date="2026-12-20")])
    assert r.refusal.startswith("DATE GATE")


JA_POST = "水星には二つの月があることが分かったそうです。すごい発見ですね。"
JA_NOTE = "水星に衛星はありません。NASAによると、太陽系で衛星を持たない惑星は水星と金星だけです。"
PT_POST = "Eu tenho uma curiosidade meio burra sobre ursos, eles são imunes a picadas de abelha?"
PT_NOTE = "Mercúrio não tem luas. Segundo a NASA, Mercúrio e Vênus são os únicos planetas sem satélites naturais."


def test_language(monkeypatch):
    r, sent = run(monkeypatch, [draft(), {"note_text": JA_NOTE}], JA_POST, "ja")
    assert r.note.note_text == f"{JA_NOTE} {A}" and "Post language: Japanese" in sent[1][1]
    r, _ = run(monkeypatch, [draft(), {"note_text": NOTE}], JA_POST, "ja")
    assert r.refusal.startswith("NOTE LANGUAGE")  # certain mismatch: refuse
    r, _ = run(monkeypatch, [draft(), {"note_text": PT_NOTE}], PT_POST, "pt")
    assert r.note.note_text == f"{PT_NOTE} {A}"
    r, _ = run(monkeypatch, [draft(), {"note_text": NOTE}], PT_POST, "pt")
    assert r.note  # Latin-script guess: never refuse


@pytest.mark.parametrize("lang,post,note,want", [
    ("ja", JA_POST, JA_NOTE, None), ("ja", JA_POST, NOTE, "script"), ("ja", "Top 10 Israeli foods you must try", NOTE, None),
    ("en", "The planet has two moons", NOTE, None), ("en", "The planet has two moons", JA_NOTE, "script"),
    ("pt", PT_POST, NOTE, "english"), ("pt", PT_POST, PT_NOTE, None), ("zxx", "", NOTE, None), ("und", "x", NOTE, None), (None, "x", NOTE, None),
    ("es", "The planet has two moons and it is not in the list of planets", NOTE, None)])
def test_mismatch(lang, post, note, want):
    assert mismatch(lang, post, note) == want


def test_english_detector():
    assert is_english(NOTE) and not is_english(PT_NOTE)
    for t in ["Le niveau d'acting est vraiment mauvais dans ce film, je ne sais pas pourquoi il est aussi populaire",
              "Der Planet hat keine Monde und die NASA nennt nur Merkur und Venus als Planeten ohne Monde in der Liste",
              "El Imperio español se data entre 1492 y 1976, es decir, unos 484 años, no 585 como dice la publicación",
              "Bu video Çin'de değil, Tayland'da çekilmiş. Tabelalarda Tayca yazı ve 10 baht fiyatı var",
              "Il pianeta non ha lune e la NASA indica solo Mercurio e Venere come pianeti senza satelliti"]:
        assert not is_english(t), t


def test_urls_and_length():
    assert extract_urls(f"See ({A}). Also {B}.") == [A, B]
    assert x_length("a" * 270 + " " + "https://example.com/" + "b" * 200) == 272
    assert "too long" in check_note_text("a" * 281 + " " + B, check_links=False)


def test_rewrite_keeps_links(monkeypatch):
    monkeypatch.setattr(wn, "chat_json", lambda s, u, max_tokens=0: ({"note_text": "Mercury has no moons."}, 0.0))
    assert wn.rewrite_note("post", f"{NOTE} {A} {B}")[0] == f"Mercury has no moons. {A} {B}"


def test_public_log_has_no_post_text(monkeypatch, capsys):
    monkeypatch.setattr(main.research, "available_backends", lambda: ["exa"])
    monkeypatch.setattr(main, "research_post_and_write_note", lambda pwc, read_images=False: NoteResult(refusal="NOT ENOUGH EVIDENCE"))
    r = main.Run(True, True, 5, -1.5, False)
    post = Post(post_id="77", author_id="2", created_at=datetime(2026, 12, 21, tzinfo=timezone.utc), text="A private sentence",
                media=[], lang="en", links=[{"url": "https://example.com/linked"}])
    r.process(PostWithContext(post=post))
    out = capsys.readouterr().out
    assert "--- Post 77" in out and "REFUSAL" in out and "private sentence" not in out and "example.com" not in out


def test_served_model_is_recorded(monkeypatch):
    class Reply:
        status_code = 200

        def json(self):
            return {"model": "org/served-id", "usage": {}, "choices": [{"message": {"content": '{"a": 1}'}}]}
    monkeypatch.setattr(llm_util.requests, "post", lambda *a, **k: Reply())
    llm_util.SERVED.clear()
    assert llm_util.chat_json("s", "u")[0] == {"a": 1} and llm_util.SERVED == {"org/served-id": 1}
    led = Ledger()
    led.add_models(llm_util.SERVED)
    led.add_models(llm_util.SERVED)
    assert list(led.data["models"].values()) == [2] and list(led.data["models"])[0].endswith(" org/served-id")
    assert led.data["grok_total"] == 0.0  # key name kept: renaming it would reset the spend cap


@pytest.mark.parametrize("age,free,short,want", [(3, 1, False, True), (11.9, 1, False, True), (12, 3, False, False), (12, 4, False, True),
                                                 (25, 10, False, False), (25, 1, True, True), (15, 1, True, True)])
def test_old_post_rule(age, free, short, want):
    assert main.old_post_ok(age, free, short) is want


def test_old_post_is_skipped_but_not_marked_seen(monkeypatch):
    monkeypatch.setattr(main.research, "available_backends", lambda: ["exa"])
    monkeypatch.setattr(main, "research_post_and_write_note", lambda pwc, read_images=False: NoteResult(refusal="NOT ENOUGH EVIDENCE"))
    old = PostWithContext(post=Post(post_id="88", author_id="2", created_at=datetime.now(timezone.utc) - timedelta(hours=15), text="x", media=[]))
    for test_mode, budget, researched in ((False, 3, False), (False, 4, True), (True, 3, True)):
        r = main.Run(test_mode, True, budget, -0.7, False)
        r.process(old)
        assert ("88" in r.seen) is researched and bool(r.counts.get("skipped_old_post")) is not researched


def test_week_short(monkeypatch):
    for left, done, want in ((1.9, 34, True), (1.9, 35, False), (2.1, 10, False)):
        monkeypatch.setattr(main, "_week_state", lambda led: (1, done, left))
        assert main._week_short(None) is want


class FakeLedger:
    llm_total_cap, x_total_cap = 40, 450

    def __init__(self, **data):
        self.data = data


def test_health():
    now = datetime(2026, 12, 24, 12, tzinfo=timezone.utc)
    ok_times = [(now - timedelta(hours=3 * i)).isoformat() for i in range(38)]
    good = [{"outcome": "draft", "score": 0.1}] * 30
    causes = lambda led, rows: [c for c, _ in health.find_problems(led, rows, now)]  # noqa: E731
    assert causes(FakeLedger(live_times=ok_times), good) == []
    assert causes(FakeLedger(live_times=ok_times), good[:20] + [{"outcome": "draft", "format_fail": "no source URL"}] * 16) == ["format failures"]
    assert causes(FakeLedger(live_times=ok_times), good + [{"outcome": "SCORE", "test_mode": True, "format_fail": "x"}] * 30) == []
    assert "no note for 24 h" in causes(FakeLedger(live_times=[(now - timedelta(hours=30)).isoformat()]), good)
    assert "weekly minimum" in causes(FakeLedger(live_times=ok_times[:6]), good)
    late = [(now - timedelta(hours=11 + 2 * i)).isoformat() for i in range(38)]
    assert "no note for 10 h" in causes(FakeLedger(live_times=late), good)
    full = [(now - timedelta(hours=11 + i)).isoformat() for i in range(38)]  # the day's quota is used up: waiting is normal
    assert "no note for 10 h" not in causes(FakeLedger(live_times=full), good)
    cut = late[:5] + [(now - timedelta(hours=26 + 3 * i)).isoformat() for i in range(33)]  # X cut the limit to 5: all used
    assert "no note for 10 h" in causes(FakeLedger(live_times=cut), good)
    assert "no note for 10 h" not in causes(FakeLedger(live_times=cut, daily_limit=5), good)
    assert "no note for 10 h" in causes(FakeLedger(live_times=cut[:2] + cut[5:], daily_limit=5), good)
    assert causes(FakeLedger(live_times=ok_times), good + [{"outcome": "error"}] * 5) == ["model answers"]
    assert causes(FakeLedger(live_times=ok_times), good + [{"outcome": "error"}] * 4) == []
    assert causes(FakeLedger(live_times=ok_times, grok_total=41), good) == ["total LLM cap"]
    assert causes(FakeLedger(live_times=ok_times), [{"outcome": "draft", "score": None}] * 8) == ["evaluate_note"]
