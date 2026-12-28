"""
Reading the post's pictures, and the experiment that measures whether it helps (from December 28, 2026).

Posts with photos or videos are split in two halves by a hash of the post id: in the "image" half the model sees the
pictures (for a video, the preview frame), in the "text" half it works as before. Nobody chooses posts or notes; the
half is recorded in results.jsonl so that the ratings of the two halves can be compared at the end.
"""

import base64
import hashlib
import os
from typing import List, Optional

import requests

from data_models import Media


def image_arm(post_id: str, media: List[Media]) -> str:
    """"image" or "text" for posts with media, "" for posts without."""
    if not media:
        return ""
    if os.getenv("IMAGE_ARM", "1") != "1":
        return "text"
    return "image" if hashlib.sha256(f"img1:{post_id}".encode()).digest()[0] % 2 == 0 else "text"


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


def load_images(media: List[Media]) -> List[str]:
    return [i for i in map(load_image, image_urls(media)) if i]
