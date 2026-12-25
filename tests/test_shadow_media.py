"""Offline tests for the image trial: it sees images, never submits, stops on its limits and leaves the writer alone."""

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone

import pytest

SRC = os.path.join(os.path.dirname(__file__), "..", "src")
sys.path.insert(0, SRC)
import main  # noqa: E402
import shadow_media as sm  # noqa: E402
from data_models import Media, NoteResult, Post, PostWithContext  # noqa: E402
from ledger import Ledger  # noqa: E402

URL = "https://www.reuters.com/fact-check/old-fire-video-2024/"
NOTE = "The video is from a 2022 fire at a fuel depot in Jeddah, Saudi Arabia, not from this week."


def post(kind="photo", **kw):
    m = Media(media_key="k", media_type=kind, url="https://pbs.twimg.com/media/A.jpg" if kind == "photo" else None,
              preview_image_url="https://pbs.twimg.com/ext_tw_video_thumb/1/B.jpg" if kind != "photo" else None)
    return PostWithContext(post=Post(post_id="9", author_id="1", created_at=datetime.now(timezone.utc) - timedelta(hours=2),
                                     text="BREAKING: huge fire right now", media=[m], lang="en", **kw))


def item(p):
    return {"refusal": "NOT ENOUGH EVIDENCE", "post": p.model_dump(mode="json")}


@pytest.fixture
def trial(monkeypatch):
    """The trial with a stubbed model, search and scoring. Returns the list of model calls."""
    calls = []
    saved = {k: getattr(sm.wn, k) for k in ("TRIAGE_SYSTEM", "WRITE_SYSTEM", "chat_json", "_stale_source",
                                            "_get_post_with_context_description_for_prompt")}
    replies = {"t": {"decision": "RESEARCH", "claim": "c", "queries": ["q"], "seen": "a fire"},
               "w": {"decision": "WRITE NOTE", "confidence": "high", "time_sensitive": True, "source_date": "2022-03-26", "source_ids": [1],
                     "note_text": NOTE, "alt_note_text": "", "misleading_tags": ["outdated_information"], "media_origin": True}}

    def model(system, user, max_tokens=0):
        calls.append((system, user))
        return dict(replies["t" if system == sm.VISION_TRIAGE else "w"]), 0.001
    monkeypatch.setattr(sm.llm_util, "chat_json", model)
    monkeypatch.setattr(sm.wn, "_gather_evidence", lambda *a: ([{"url": URL, "title": "t", "page_text": "x", "date": "2022-03-26"}], 1))
    monkeypatch.setattr(sm, "load_image", lambda u: "data:image/jpeg;base64,AA")
    monkeypatch.setattr(sm, "check_note_text", lambda t, check_links=True: None)
    monkeypatch.setattr(sm, "evaluate_note", lambda p, t: 0.5)
    sm.patch_writer()
    yield calls, replies
    for k, v in saved.items():
        setattr(sm.wn, k, v)


def test_images_reach_triage_and_writing(trial):
    calls, _ = trial
    r = sm.one(item(post()))
    assert r["passed"] and r["note"] == f"{NOTE} {URL}" and r["media_origin"] and r["images"] == 1
    assert len(calls) == 2
    for _, user in calls:
        assert [p["type"] for p in user] == ["text", "image_url"]
        assert "cannot see" not in user[0]["text"] and "shown to you here" in user[0]["text"]


def test_old_source_is_refused_unless_the_media_is_old(trial):
    _, replies = trial
    replies["w"]["media_origin"] = False
    assert sm.one(item(post()))["outcome"].startswith("DATE GATE")


def test_video_uses_the_preview_frame_and_no_image_means_no_call(trial, monkeypatch):
    calls, _ = trial
    assert sm.image_urls(post("video").post.media) == ["https://pbs.twimg.com/ext_tw_video_thumb/1/B.jpg"]
    assert sm.image_urls(post().post.media) == ["https://pbs.twimg.com/media/A.jpg?name=small"]
    monkeypatch.setattr(sm, "load_image", lambda u: None)
    assert sm.one(item(post()))["outcome"] == "NO IMAGE" and not calls


def test_no_way_to_submit():
    code = open(os.path.join(SRC, "shadow_media.py")).read()
    assert "submit_note" not in code and "/2/notes" not in code
    loaded = subprocess.run([sys.executable, "-c", "import sys, shadow_media; print('cnapi.submit_note' in sys.modules)"],
                            cwd=SRC, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": SRC})
    assert loaded.stdout.strip() == "False", loaded.stderr


def test_limits():
    now, led = datetime.now(timezone.utc), Ledger()
    row = lambda h, c=0.0, s=0: {"ts": (now - timedelta(hours=h)).isoformat(), "cost": c, "searches": s}  # noqa: E731
    assert sm.stop_reason([], led, now) == "" and sm.stop_reason([row(47, 0.99, 299)], led, now) == ""
    assert "48 h" in sm.stop_reason([row(48.1)], led, now)
    assert "$1.0" in sm.stop_reason([row(1, 0.6), row(1, 0.4)], led, now)
    assert "300" in sm.stop_reason([row(1, 0, 300)], led, now)
    led.add_llm(1.25)
    assert "belongs to the writer" in sm.stop_reason([], led, now)


def test_whole_run_records_rows_cost_and_model(trial, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(sm, "OUT", tmp_path / "shadow.jsonl")
    monkeypatch.setattr(sm, "STATE_DIR", tmp_path)
    monkeypatch.setattr("ledger.STATE_DIR", tmp_path)
    monkeypatch.setattr("ledger.LEDGER_PATH", tmp_path / "ledger.json")
    monkeypatch.setattr(sm.research, "SEARCH_ORDER", ["exa"])
    monkeypatch.setattr(sm.research, "BUDGET_OK", None)
    q = tmp_path / "q.json"
    q.write_text(json.dumps([item(post())]))
    monkeypatch.setattr(sys, "argv", ["x", str(q)])
    sm.main()
    sm.main()  # the same post is not tried twice
    rows = [json.loads(x) for x in (tmp_path / "shadow.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["passed"] and "BREAKING" not in json.dumps(rows) + capsys.readouterr().out
    assert json.loads((tmp_path / "ledger.json").read_text())["grok_total"] == pytest.approx(0.002)
    monkeypatch.setattr(sys, "argv", ["x", str(tmp_path / "missing.json")])
    sm.main()


def test_writer_hands_over_only_refused_media_posts(monkeypatch, tmp_path):
    monkeypatch.setattr(main.research, "available_backends", lambda: ["exa"])
    run = main.Run(False, True, 5, -0.7, False)
    for p, refusal in ((post(), "NOT ENOUGH EVIDENCE"), (post(), "SKIP SENSITIVE"), (post(), "DATE GATE: x")):
        monkeypatch.setattr(main, "research_post_and_write_note", lambda pwc, r=refusal: NoteResult(refusal=r))
        run.process(p)
    plain = post()
    plain.post.media = []
    monkeypatch.setattr(main, "research_post_and_write_note", lambda pwc: NoteResult(refusal="NOT ENOUGH EVIDENCE"))
    run.process(plain)
    assert [x["refusal"] for x in run.refused_media] == ["NOT ENOUGH EVIDENCE"]
    monkeypatch.setenv("SHADOW_QUEUE", str(tmp_path / "q.json"))
    main._write_shadow_queue(run.refused_media, False)
    assert PostWithContext(**json.loads((tmp_path / "q.json").read_text())[0]["post"]).post.post_id == "9"
    monkeypatch.setenv("SHADOW_QUEUE", str(tmp_path / "no" / "such" / "dir" / "q.json"))
    main._write_shadow_queue(run.refused_media, False)  # must not raise
