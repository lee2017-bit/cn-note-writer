"""Same-language rule: a note must be readable by the people who read the post.

Script mismatches (e.g. an English note on a Japanese post) are certain, so callers may refuse on them.
Between Latin-script languages only "the note is English, the post is not" is checked, with a simple
function-word ratio; it is a hint for one rewrite, never a reason to refuse.
"""

import re
from typing import Optional

LANG_NAMES = {
    "en": "English", "ja": "Japanese", "ko": "Korean", "zh": "Chinese", "ar": "Arabic", "fa": "Persian", "ur": "Urdu",
    "ru": "Russian", "uk": "Ukrainian", "hi": "Hindi", "th": "Thai", "he": "Hebrew", "iw": "Hebrew", "el": "Greek",
    "bn": "Bengali", "ta": "Tamil", "te": "Telugu", "mr": "Marathi", "es": "Spanish", "pt": "Portuguese", "fr": "French",
    "de": "German", "it": "Italian", "tr": "Turkish", "nl": "Dutch", "pl": "Polish", "id": "Indonesian", "in": "Indonesian",
    "vi": "Vietnamese", "sv": "Swedish", "tl": "Tagalog", "ro": "Romanian", "ca": "Catalan", "cs": "Czech",
}
_SCRIPTS = {
    "ja": r"[\u3040-\u30ff]", "ko": r"[\uac00-\ud7af]", "zh": r"[\u4e00-\u9fff]", "ar": r"[\u0600-\u06ff]",
    "fa": r"[\u0600-\u06ff]", "ur": r"[\u0600-\u06ff]", "ru": r"[\u0400-\u04ff]", "uk": r"[\u0400-\u04ff]",
    "hi": r"[\u0900-\u097f]", "mr": r"[\u0900-\u097f]", "th": r"[\u0e00-\u0e7f]", "he": r"[\u0590-\u05ff]",
    "iw": r"[\u0590-\u05ff]", "el": r"[\u0370-\u03ff]", "bn": r"[\u0980-\u09ff]", "ta": r"[\u0b80-\u0bff]",
    "te": r"[\u0c00-\u0c7f]",
}
_ENGLISH = set("the is are was were of and to in that not for with by on as it at from this an be has have had no his "
               "her its their which who will would did does than but".split())


def _clean(text: str) -> str:
    return re.sub(r"https?://\S+|@\w+|#\w+", " ", text or "")


def _letters(text: str) -> int:
    return sum(ch.isalpha() for ch in text)


def is_english(text: str) -> bool:
    words = re.findall(r"[^\W\d_]+", _clean(text).lower())
    return len(words) >= 6 and sum(w in _ENGLISH for w in words) / len(words) >= 0.2


def lang_name(lang: Optional[str]) -> Optional[str]:
    """Readable language name, or None for X's non-language codes (zxx, und, qme, qht, ...)."""
    return LANG_NAMES.get((lang or "").lower().split("-")[0])


def mismatch(post_lang: Optional[str], post_text: str, note_text: str) -> Optional[str]:
    """None if fine, "script" for a certain mismatch, "english" for a likely English note on a non-English post."""
    lang = (post_lang or "").lower().split("-")[0]
    if not lang_name(lang) or not note_text:
        return None
    note, post = _clean(note_text), _clean(post_text)
    if lang in _SCRIPTS:
        script = _SCRIPTS[lang]
        # Trust the tag only if the post itself is mainly written in that script.
        if len(re.findall(script, post)) < 0.2 * max(1, _letters(post)):
            return None
        return None if len(re.findall(script, note)) >= 0.1 * max(1, _letters(note)) else "script"
    if lang == "en":
        for script in _SCRIPTS.values():
            if len(re.findall(script, note)) > 0.3 * max(1, _letters(note)):
                return "script"
        return None
    return "english" if is_english(note_text) and not is_english(post_text) else None
