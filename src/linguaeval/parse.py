"""Split model generations into thinking / answer spans."""

from __future__ import annotations

import re

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
THINK_OPEN_RE = re.compile(r"<think>", re.IGNORECASE)
THINK_CLOSE_RE = re.compile(r"</think>", re.IGNORECASE)


def split_think_answer(text: str) -> tuple[str, str, bool]:
    """Return ``(thinking, answer, has_closed_think)``.

    If a closed ``<think>...</think>`` block exists, thinking is the inside
    and answer is everything after the first close tag.
    Otherwise thinking is empty and answer is the full text.
    """
    text = text or ""
    m = THINK_RE.search(text)
    if m:
        return m.group(1).strip(), text[m.end() :].strip(), True
    return "", text.strip(), False


def has_think_format(text: str) -> bool:
    """True when both open and close think tags appear (order not enforced)."""
    t = text or ""
    return bool(THINK_OPEN_RE.search(t) and THINK_CLOSE_RE.search(t))


def strip_before_last_think_close(text: str) -> str:
    """PSA-style: keep content after the last ``</think>`` if present."""
    t = text or ""
    parts = re.split(r"</think>", t, flags=re.IGNORECASE)
    return parts[-1].strip() if len(parts) > 1 else t.strip()
