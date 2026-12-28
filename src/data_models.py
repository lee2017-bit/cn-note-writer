from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel


class ProposedNote(BaseModel):
    post_id: str
    note_text: str
    trustworthy_sources: bool = True


class MisleadingTag(str, Enum):
    factual_error = "factual_error"
    manipulated_media = "manipulated_media"
    outdated_information = "outdated_information"
    missing_important_context = "missing_important_context"
    disputed_claim_as_fact = "disputed_claim_as_fact"
    misinterpreted_satire = "misinterpreted_satire"
    other = "other"


class ProposedMisleadingNote(ProposedNote):
    misleading_tags: List[MisleadingTag]


class Media(BaseModel):
    media_key: str
    media_type: str
    url: Optional[str] = None
    preview_image_url: Optional[str] = None
    height: Optional[int] = None
    width: Optional[int] = None
    duration_ms: Optional[int] = None
    view_count: Optional[int] = None
    alt_text: Optional[str] = None


class Post(BaseModel):
    post_id: str
    author_id: str
    created_at: datetime
    text: str
    media: List[Media]
    possibly_sensitive: bool = False
    lang: Optional[str] = None
    # External links in the post (entities.urls, expanded; X photo/video links excluded)
    links: List[Dict[str, str]] = []
    # reply_count, retweet_count, like_count, quote_count, impression_count, ... (for later analysis)
    public_metrics: Dict[str, Any] = {}


class PostWithContext(BaseModel):
    post: Post
    quoted_post: Optional[Post] = None
    in_reply_to_post: Optional[Post] = None
    # From the note requests on this post (un-vetted user input), given to the model as unverified hints.
    # note_request_suggestions: [{"suggestion_id": str, "suggestion": str}]
    note_request_suggestions: List[Dict[str, Any]] = []
    # suggested_source_links_with_counts: [{"url": str, "count": str}]
    suggested_source_links_with_counts: List[Dict[str, Any]] = []


class NoteResult(BaseModel):
    note: Optional[ProposedMisleadingNote] = None
    cost_usd: float = 0.0
    backend: Optional[str] = None
    alt_note_text: Optional[str] = None
    search_calls: int = 0
    refusal: Optional[str] = None
    raw_output: Optional[str] = None  # model output kept when a draft fails a format check
    error: Optional[str] = None
    post: Optional[PostWithContext] = None
    context_description: Optional[str] = None
    images_read: int = 0  # pictures shown to the model (video: one preview frame)
    media_origin: bool = False  # the note's point is that the media shows another event, place or time
    date_check: Optional[str] = None  # how the date gate passed: "not time-sensitive", "search date", "model date only", "media origin"
