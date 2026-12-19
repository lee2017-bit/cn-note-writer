from datetime import datetime
from typing import Dict, List

from cnapi.xurl_util import run_xurl

from data_models import Media, Post, PostWithContext


def _fetch_posts_eligible_for_notes(
    max_results: int = 2, test_mode: bool = True, pagination_token: str = ""
) -> dict:
    """
    Fetch posts eligible for notes by calling the Community Notes API.
    For more details, see: https://docs.x.com/x-api/community-notes/introduction
    Args:
        max_results: Maximum number of results to return (default is 2).
        test_mode: If True, use test mode for the API (default is True).
    Returns:
        A dictionary containing the API response.
    """
    path = (
        "/2/notes/search/posts_eligible_for_notes"
        f"?test_mode={'true' if test_mode else 'false'}"
        f"&max_results={max_results}"
        "&tweet.fields=author_id,created_at,referenced_tweets,media_metadata,note_tweet,note_request_suggestions,suggested_source_links_with_counts,possibly_sensitive,lang,entities,public_metrics"
        "&expansions=attachments.media_keys,referenced_tweets.id,referenced_tweets.id.attachments.media_keys"
        "&media.fields=alt_text,duration_ms,height,media_key,preview_image_url,public_metrics,type,url,width,variants"
    )
    if pagination_token:
        path += f"&pagination_token={pagination_token}"
    cmd = [
        "xurl",
        path,
    ]
    return run_xurl(cmd)

def _parse_individual_post(item: Dict, media_by_key: Dict[str, Dict]) -> Post:
    media_objs: List[Media] = []
    media_keys = item.get("attachments", {}).get("media_keys", [])

    for key in media_keys:
        if key in media_by_key:
            media_obj = Media(**media_by_key[key])
            media_objs.append(media_obj)

    text = item["text"]
    note_tweet_text = item.get("note_tweet", {}).get("text", "")
    if note_tweet_text:
        text = note_tweet_text

    links = []
    for u in (item.get("entities") or {}).get("urls", []) or []:
        url = u.get("unwound_url") or u.get("expanded_url") or ""
        host = url.split("/")[2].lower() if url.count("/") >= 2 else ""
        if not url or host.endswith(("x.com", "twitter.com")):
            continue  # photos/videos/quotes of the post itself
        links.append({"url": url, "title": (u.get("title") or "")[:200],
                      "description": (u.get("description") or "")[:300]})

    post = Post(
        post_id=item["id"],
        author_id=item["author_id"],
        created_at=datetime.fromisoformat(
            item["created_at"].replace("Z", "+00:00")
        ),
        text=text,
        media=media_objs,
        possibly_sensitive=bool(item.get("possibly_sensitive", False)),
        lang=item.get("lang"),
        links=links[:3],
        public_metrics=item.get("public_metrics") or {},
    )
    return post


def _parse_posts_eligible_response(resp: Dict) -> List[PostWithContext]:
    """
    Convert the raw JSON dict returned by `fetch_posts_eligible_for_notes`
    into a list of `Post` objects with their associated `Media`.

    For more details, see: https://docs.x.com/x-api/community-notes/introduction
    Args:
        resp: The raw response from the API, as a dictionary.
    Returns:
        A list of `Post` objects, each containing associated `Media` objects if available.
    """
    includes_media = resp.get("includes", {}).get("media", [])
    media_by_key = {m["media_key"]: m for m in includes_media}

    includes_posts = resp.get("includes", {}).get("tweets", [])
    posts_by_id = {t["id"]: t for t in includes_posts}

    # rename type field to media_type to avoid name conflict with type
    for media_obj in media_by_key.values():
        media_obj["media_type"] = media_obj.pop("type")

    posts: List[Post] = []
    for item in resp.get("data", []):
        post = _parse_individual_post(item, media_by_key)

        # What people who requested a note on this post suggested. These are un-vetted user input.
        # They are stored on PostWithContext but not yet used by the note writer; to use them,
        # add them to the post description in note_writer/write_note.py.
        note_request_suggestions = item.get("note_request_suggestions", [])  # [{"suggestion_id": str, "suggestion": str}]
        suggested_source_links_with_counts = item.get("suggested_source_links_with_counts", [])  # [{"url": str, "count": str}]

        # Handle quoted and in-reply-to posts ("referenced_tweets")
        quoted_post = None
        in_reply_to_post = None
        if 'referenced_tweets' in item:
            for ref in item["referenced_tweets"]:
                referenced_post_id = ref["id"]
                if referenced_post_id not in posts_by_id:
                    print(f"For post {post.post_id}, referenced post {referenced_post_id} not found in posts_by_id; skipping.")
                    continue
                referenced_post_item = posts_by_id[referenced_post_id]
                referenced_post = _parse_individual_post(referenced_post_item, media_by_key)

                if ref["type"] == "quoted":
                    assert quoted_post is None, "Multiple quoted posts found in a single post"
                    quoted_post = referenced_post
                elif ref["type"] == "replied_to":
                    assert in_reply_to_post is None, "Multiple in-reply-to posts found in a single post"
                    in_reply_to_post = referenced_post
                else:
                    raise ValueError(f"Unknown referenced tweet type: {ref['type']} (expected 'quoted' or 'replied_to')")

        post_with_context = PostWithContext(
            post=post,
            quoted_post=quoted_post,
            in_reply_to_post=in_reply_to_post,
            note_request_suggestions=note_request_suggestions,
            suggested_source_links_with_counts=suggested_source_links_with_counts,
        )
        posts.append(post_with_context)

    return posts


def get_posts_eligible_for_notes(
    max_results: int = 2, test_mode: bool = True, max_pages: int = 1
) -> List[PostWithContext]:
    """
    Get posts eligible for notes by calling the Community Notes API, following
    pagination for up to `max_pages` pages (deeper pages = older posts, useful in test mode).
    For more details, see: https://docs.x.com/x-api/community-notes/introduction
    """
    posts: List[PostWithContext] = []
    token = ""
    for _ in range(max(1, max_pages)):
        resp = _fetch_posts_eligible_for_notes(max_results, test_mode, token)
        posts.extend(_parse_posts_eligible_response(resp))
        token = (resp.get("meta") or {}).get("next_token") or ""
        if not token:
            break
    return posts
