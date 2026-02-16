from __future__ import annotations

import re


_CODE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_MD_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", re.MULTILINE)
_MD_BULLET_RE = re.compile(r"^\s*[-*+]\s+", re.MULTILINE)
_CONTROL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def sanitize_for_tts(text: str) -> str:
    t = text or ""
    t = _CODE_BLOCK_RE.sub(" ", t)
    t = _MD_IMAGE_RE.sub(r"\1", t)
    t = _MD_LINK_RE.sub(r"\1", t)
    t = _INLINE_CODE_RE.sub(r"\1", t)
    t = _MD_HEADING_RE.sub("", t)
    t = _MD_BULLET_RE.sub("", t)
    t = t.replace("*", " ").replace("_", " ")
    t = _CONTROL_RE.sub(" ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


_RU_LIKELY_CONTINUE = (
    "и",
    "но",
    "потому",
    "потому что",
    "если",
    "ну",
    "ээ",
    "эм",
    "типа",
    "короче",
    "значит",
    "как бы",
    "в общем",
    "вобщем",
)


def needs_more_ru(text: str) -> bool:
    t = (text or "").strip().lower()
    if not t:
        return False

    for suffix in _RU_LIKELY_CONTINUE:
        if t.endswith(suffix):
            return True

    if t.endswith((",", ":", "-", "—")):
        return True

    if not re.search(r"[.?!…]\s*$", t):
        words = len(t.split())
        if words <= 3 or len(t) <= 15:
            return True

    return False

