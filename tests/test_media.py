"""The image-reading experiment: a fixed split by post id, pictures only in the "image" half, all other checks unchanged."""

import os
import sys
from datetime import datetime, timedelta, timezone

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
import main  # noqa: E402
import media  # noqa: E402
import note_writer.write_note as wn  # noqa: E402
from data_models import Media, NoteResult, Post, PostWithContext  # noqa: E402

URL = "https://www.reuters.com/fact-check/old-fire-video-2024/"
NOTE = "The video is from a 2022 fire at a fuel depot in Jeddah, Saudi Arabia, not from this week."
TRIAGE = {"decision": "RESEARCH", "claim": "c", "queries": ["q"], "seen": "a fire at night"}
WRITE = {"decision": "WRITE NOTE", "confidence": "high", "time_sensitive": True, "source_date": "2022-03-26", "source_ids": [1],
         "note_text": NOTE, "alt_note_text": "", "misleading_tags": ["outdated_information"], "media_origin": True}


def post(kind="photo", pid="9"):
    m = Media(media_key="k", media_type=kind, url="https://pbs.twimg.com/media/A.jpg" if kind == "photo" else None,
              preview_image_url="https://pbs.twimg.com/ext_tw_video_thumb/1/B.jpg" if kind != "photo" else None)
    return PostWithContext(post=Post(post_id=pid, author_id="1", created_at=datetime.now(timezone.utc) - timedelta(hours=2),
                                     text="BREAKING: huge fire right now", media=[m], lang="en"))


@pytest.fixture
def model(monkeypatch):
    calls, write = [], dict(WRITE)

    def chat(system, user, max_tokens=0):
        calls.append((system, user))
        return dict(TRIAGE if system in (wn.TRIAGE_SYSTEM, wn.VISION_TRIAGE_SYSTEM) else write), 0.001
    monkeypatch.setattr(wn, "chat_json", chat)
    monkeypatch.setattr(wn, "_gather_evidence", lambda *a: ([{"url": URL, "title": "t", "page_text": "x", "date": "2022-03-26"}], 1))
    monkeypatch.setattr(media, "load_image", lambda u: "data:image/jpeg;base64,AA")
    return calls, write


def test_split_is_fixed_and_about_even():
    m = post().post.media
    ids = [str(2136000000000000000 + 7919 * i) for i in range(2000)]
    arms = [media.image_arm(i, m) for i in ids]
    assert arms == [media.image_arm(i, m) for i in ids] and 900 < arms.count("image") < 1100
    assert media.image_arm(ids[0], []) == ""


def test_switch_turns_the_images_off(monkeypatch):
    monkeypatch.setenv("IMAGE_ARM", "0")
    assert {media.image_arm(str(i), post().post.media) for i in range(50)} == {"text"}


def test_image_half_sees_the_pictures(model):
    calls, _ = model
    r = wn.research_post_and_write_note(post(), read_images=True)
    assert r.note.note_text == f"{NOTE} {URL}" and r.media_origin and r.images_read == 1 and r.date_check == "media origin"
    assert [c[0] for c in calls] == [wn.VISION_TRIAGE_SYSTEM, wn.VISION_WRITE_SYSTEM]
    for _, user in calls:
        assert [p["type"] for p in user] == ["text", "image_url"]
        assert "cannot see" not in user[0]["text"] and "shown to you here" in user[0]["text"]
    assert "a fire at night" in r.context_description  # the rewriting step reads this instead of the images


def test_text_half_and_unloadable_pictures_work_as_before(model, monkeypatch):
    calls, _ = model
    a = wn.research_post_and_write_note(post())
    monkeypatch.setattr(media, "load_image", lambda u: None)
    b = wn.research_post_and_write_note(post(), read_images=True)
    for r in (a, b):  # "media_origin" from a model that saw no picture never opens the date gate
        assert r.refusal.startswith("DATE GATE") and r.images_read == 0 and not r.media_origin
    assert {c[0] for c in calls} == {wn.TRIAGE_SYSTEM, wn.WRITE_SYSTEM} and all(isinstance(c[1], str) for c in calls)


def test_old_source_is_refused_unless_the_media_is_old(model):
    _, write = model
    write["media_origin"] = False
    assert wn.research_post_and_write_note(post(), read_images=True).refusal.startswith("DATE GATE")


def test_video_uses_the_preview_frame():
    assert media.image_urls(post("video").post.media) == ["https://pbs.twimg.com/ext_tw_video_thumb/1/B.jpg"]
    assert media.image_urls(post().post.media) == ["https://pbs.twimg.com/media/A.jpg?name=small"]


def test_half_is_recorded_and_log_has_no_post_content(monkeypatch, capsys):
    monkeypatch.setattr(main.research, "available_backends", lambda: ["exa"])
    run, asked = main.Run(False, True, 5, -0.7, False), {}

    def write(pwc, read_images=False):
        asked[pwc.post.post_id] = read_images
        return NoteResult(refusal="NOT ENOUGH EVIDENCE", images_read=int(read_images))
    monkeypatch.setattr(main, "research_post_and_write_note", write)
    for i in range(20):
        run.process(post(pid=str(i)))
    assert set(asked.values()) == {True, False}
    for r in run.results:
        assert (r["arm"] == "image") == asked[r["post_id"]] == bool(r["images_read"])
    assert run.counts["arm:image"] + run.counts["arm:text"] == 20
    assert "huge fire" not in capsys.readouterr().out + str(run.results)


def test_posts_without_media_wait_unless_the_week_is_short(monkeypatch):
    plain = post()
    plain.post.media = []
    assert main.media_rule_ok(post(), False) and main.media_rule_ok(post("video"), False)
    assert not main.media_rule_ok(plain, False) and main.media_rule_ok(plain, True)
    monkeypatch.setenv("MEDIA_ONLY", "0")
    assert main.media_rule_ok(plain, False)


def _live_run(monkeypatch, tmp_path, posts, short, slots=5):
    """main() in live mode with stubbed X calls; returns the ids it researched and the ids it marked as seen."""
    asked, seen = [], []
    for name, value in (("_check_setup", lambda: None), ("get_quota", lambda: {"can_write_notes": True, "remaining_quota": slots}),
                        ("get_posts_eligible_for_notes", lambda **kw: posts), ("_week_short", lambda led: short),
                        ("load_seen", lambda: set()), ("save_seen", lambda s: seen.extend(sorted(s))),
                        ("append_results", lambda *a: None)):
        monkeypatch.setattr(main, name, value)
    monkeypatch.setattr("ledger.LEDGER_PATH", tmp_path / "ledger.json")
    monkeypatch.setattr("ledger.STATE_DIR", tmp_path)
    monkeypatch.setattr(main.research, "available_backends", lambda: ["exa"])
    monkeypatch.setattr(main.research, "BUDGET_OK", None)
    monkeypatch.setenv("TEST_MODE", "auto")
    monkeypatch.setattr(sys, "argv", ["main.py", "--no-link-check"])

    def write(pwc, read_images=False):
        asked.append(pwc.post.post_id)
        return NoteResult(refusal="NOT ENOUGH EVIDENCE")
    monkeypatch.setattr(main, "research_post_and_write_note", write)
    monkeypatch.setenv("CONCURRENCY", "1")
    main.main()
    return asked, seen


@pytest.mark.parametrize("short,want", [(False, ["1"]), (True, ["1", "2"])])
def test_whole_run_leaves_posts_without_media_for_later(monkeypatch, tmp_path, capsys, short, want):
    a, b = post(pid="1"), post(pid="2")
    b.post.media = []
    asked, seen = _live_run(monkeypatch, tmp_path, [a, b], short)
    assert sorted(asked) == seen == want
    assert ("'skipped_no_media': 1" in capsys.readouterr().out) == (not short)


@pytest.mark.parametrize("slots,short,want", [(1, False, ["2"]), (2, False, ["2"]), (3, False, ["2", "3", "1"]), (1, True, ["2", "3", "1"])])
def test_posts_with_a_reasoned_request_come_first(monkeypatch, tmp_path, slots, short, want):
    posts = [post(pid=i) for i in ("1", "2", "3")]
    posts[1].note_request_suggestions = [{"suggestion_id": "s", "suggestion": "This video is from 2022"}]
    asked, seen = _live_run(monkeypatch, tmp_path, posts, short, slots)
    assert asked == want and seen == sorted(want)  # the posts left out are not marked as seen


def test_request_rule_follows_the_slots_within_a_run(monkeypatch, capsys):
    monkeypatch.setattr(main.research, "available_backends", lambda: ["exa"])
    monkeypatch.setattr(main, "research_post_and_write_note", lambda pwc, read_images=False: NoteResult(refusal="NO NOTE NEEDED"))
    run = main.Run(False, True, 3, -0.7, False)
    run.process(post(pid="1"))
    run.submit_budget = 2  # a note was sent meanwhile
    run.process(post(pid="2"))
    assert run.counts["skipped_no_request"] == 1 and "1" in run.seen and "2" not in run.seen
    assert "huge fire" not in capsys.readouterr().out
