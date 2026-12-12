import json
from typing import Any, Dict, Optional

from .xurl_util import run_xurl


def evaluate_note(post_id: str, note_text: str) -> Optional[float]:
    """
    POST /2/evaluate_note -> claim_opinion_score (higher = more likely to address the post's
    claims without opinion; organizers suggest requiring a positive score).
    Returns None if the endpoint fails, so the caller can decide what to do.
    https://docs.x.com/x-api/community-notes/evaluate-a-community-note
    """
    payload = {"post_id": post_id, "note_text": note_text}
    try:
        resp: Dict[str, Any] = run_xurl(["xurl", "-X", "POST", "/2/evaluate_note", "-d", json.dumps(payload)])
    except Exception as e:  # noqa: BLE001
        print(f"evaluate_note failed for post {post_id}: {e}")
        return None
    data = resp.get("data") or {}
    score = data.get("claim_opinion_score")
    return float(score) if score is not None else None


def get_quota() -> Optional[Dict[str, Any]]:
    """GET /2/notes/quota (non-test writing quota). None on failure."""
    try:
        return run_xurl(["xurl", "/2/notes/quota"]).get("data")
    except Exception as e:  # noqa: BLE001
        print(f"quota check failed: {e}")
        return None
