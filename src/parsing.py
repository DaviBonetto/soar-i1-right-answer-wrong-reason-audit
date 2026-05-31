"""Answer and rationale parsing helpers."""

from __future__ import annotations

import re


ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", flags=re.IGNORECASE | re.DOTALL)


def extract_tagged_answer(text: str | None) -> str | None:
    """Return the first answer inside <answer>...</answer>, if present."""
    if not text:
        return None
    match = ANSWER_RE.search(text)
    if not match:
        return None
    return match.group(1).strip()


def fallback_answer_parser(text: str | None) -> str | None:
    """Best-effort answer parser when the required XML-like tag is absent."""
    if not text:
        return None

    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return None

    answer_patterns = [
        r"(?:final answer|answer|therefore|so)\s*[:\-]\s*(.+)$",
        r"(?:the answer is)\s+(.+)$",
    ]
    for line in reversed(lines):
        for pattern in answer_patterns:
            match = re.search(pattern, line, flags=re.IGNORECASE)
            if match:
                return clean_answer_text(match.group(1))

    return clean_answer_text(lines[-1])


def clean_answer_text(answer: str | None) -> str | None:
    """Trim common answer wrappers without applying task-specific semantics."""
    if answer is None:
        return None
    cleaned = str(answer).strip()
    cleaned = cleaned.strip("`'\" ")
    cleaned = re.sub(r"^\(?([A-Ea-e])\)?[.)]?\s+", r"\1 ", cleaned)
    return cleaned.strip() or None


def parse_final_answer(text: str | None, allow_fallback: bool = True) -> str | None:
    """Parse the final answer, preferring the required answer tag."""
    tagged = extract_tagged_answer(text)
    if tagged is not None:
        return clean_answer_text(tagged)
    if allow_fallback:
        return fallback_answer_parser(text)
    return None


def format_valid(text: str | None) -> bool:
    """Return whether a response uses the required answer tag."""
    return extract_tagged_answer(text) is not None


def extract_rationale_text(text: str | None) -> str:
    """Return response text with the tagged final answer removed."""
    if not text:
        return ""
    rationale = ANSWER_RE.sub("", text).strip()
    return rationale

