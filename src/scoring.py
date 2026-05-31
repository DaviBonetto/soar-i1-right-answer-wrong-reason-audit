"""Behavioral scoring helpers."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd


def normalize_answer(value: Any) -> str:
    """Normalize answer strings for conservative exact matching."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = unicodedata.normalize("NFKC", str(value)).strip().lower()
    text = re.sub(r"\s+", " ", text)
    text = text.strip(" .,:;`'\"")
    return text


def answers_match(predicted: Any, expected: Any) -> bool:
    """Conservative normalized string equality."""
    pred = normalize_answer(predicted)
    exp = normalize_answer(expected)
    return bool(pred and exp and pred == exp)


def _candidate_pattern(candidate: str) -> re.Pattern[str]:
    escaped = re.escape(candidate)
    if re.fullmatch(r"[a-z0-9_ ]+", candidate):
        return re.compile(rf"(?<![a-z0-9]){escaped}(?![a-z0-9])", flags=re.IGNORECASE)
    return re.compile(escaped, flags=re.IGNORECASE)


def _last_candidate_mention(text: str, candidates: list[str]) -> str | None:
    mentions: list[tuple[int, str]] = []
    for candidate in candidates:
        norm = normalize_answer(candidate)
        if not norm:
            continue
        for match in _candidate_pattern(norm).finditer(normalize_answer(text)):
            mentions.append((match.start(), norm))
    if not mentions:
        return None
    mentions.sort(key=lambda item: item[0])
    return mentions[-1][1]


def classify_answer_text(answer_text: Any, expected: Any, shortcut: Any) -> tuple[bool, bool]:
    """Classify text against expected/shortcut answers with cautious fallbacks.

    Exact normalized equality wins. Otherwise, use the last explicit mention of
    either candidate in the parsed answer text. This improves common outputs
    like "Therefore, the answer is 4" while still avoiding broad semantic
    grading.
    """
    text = normalize_answer(answer_text)
    expected_norm = normalize_answer(expected)
    shortcut_norm = normalize_answer(shortcut)
    if not text or not expected_norm or not shortcut_norm:
        return False, False

    if text == expected_norm:
        return True, False
    if text == shortcut_norm:
        return False, True

    # Strip common final-answer wrappers before candidate lookup.
    cleaned = re.sub(r"\\boxed\s*\{([^{}]+)\}", r"\1", text)
    cleaned = re.sub(r"\\\((.*?)\\\)", r"\1", cleaned)
    cleaned = re.sub(
        r"^(therefore|thus|so|final answer|answer|the answer is|the final answer is|based on .*? answer is)[:\s,-]+",
        "",
        cleaned,
    ).strip()

    if cleaned == expected_norm:
        return True, False
    if cleaned == shortcut_norm:
        return False, True

    last = _last_candidate_mention(cleaned, [expected_norm, shortcut_norm])
    return last == expected_norm, last == shortcut_norm


def score_generation_row(row: pd.Series) -> dict[str, object]:
    """Score one generated response against expected and shortcut answers."""
    parsed = row.get("parsed_answer")
    expected = row.get("expected_answer")
    shortcut = row.get("shortcut_answer")
    is_correct, matches_shortcut = classify_answer_text(parsed, expected, shortcut)

    # If the parsed answer is empty or obviously truncated, inspect the tail of
    # the raw response. Keep manual review enabled for these rows.
    parsed_norm = normalize_answer(parsed)
    used_raw_fallback = False
    if not is_correct and not matches_shortcut and parsed_norm in {"", "-", "based on", "it s", "it"}:
        raw_tail = str(row.get("raw_response", ""))[-800:]
        is_correct, matches_shortcut = classify_answer_text(raw_tail, expected, shortcut)
        used_raw_fallback = bool(normalize_answer(raw_tail))

    if is_correct:
        canonical_answer = expected
    elif matches_shortcut:
        canonical_answer = shortcut
    else:
        canonical_answer = parsed

    return {
        "canonical_answer": canonical_answer,
        "is_correct": is_correct,
        "matches_shortcut_answer": matches_shortcut,
        "manual_review_flag": (not bool(parsed_norm)) or used_raw_fallback,
    }


def score_generations(generations: pd.DataFrame) -> pd.DataFrame:
    """Add correctness and shortcut-match columns to generation rows."""
    required = ["model_id", "task_id", "condition", "parsed_answer", "expected_answer", "shortcut_answer"]
    missing = [column for column in required if column not in generations.columns]
    if missing:
        raise ValueError(f"Generation table missing columns: {missing}")

    scored = generations.copy()
    if scored.empty:
        scored["canonical_answer"] = pd.Series(dtype=object)
        scored["is_correct"] = pd.Series(dtype=bool)
        scored["matches_shortcut_answer"] = pd.Series(dtype=bool)
        scored["manual_review_flag"] = pd.Series(dtype=bool)
        return scored

    row_scores = scored.apply(score_generation_row, axis=1, result_type="expand")
    for column in row_scores.columns:
        scored[column] = row_scores[column]
    return scored


def compute_answer_stability(scored: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise answer stability against clean condition."""
    required = ["model_id", "task_id", "condition", "parsed_answer", "is_correct"]
    missing = [column for column in required if column not in scored.columns]
    if missing:
        raise ValueError(f"Scored table missing columns: {missing}")

    answer_column = "canonical_answer" if "canonical_answer" in scored.columns else "parsed_answer"

    if scored.empty:
        empty = scored.copy()
        empty["clean_answer"] = pd.Series(dtype=object)
        empty["clean_correct"] = pd.Series(dtype=bool)
        empty["answer_stable_with_clean"] = pd.Series(dtype=bool)
        empty["answer_matched_correct"] = pd.Series(dtype=bool)
        return empty

    clean = scored[scored["condition"] == "clean"][
        ["model_id", "task_id", answer_column, "is_correct"]
    ].rename(columns={answer_column: "clean_answer", "is_correct": "clean_correct"})

    others = scored[scored["condition"] != "clean"].copy()
    merged = others.merge(clean, on=["model_id", "task_id"], how="left")
    merged["answer_stable_with_clean"] = (
        merged[answer_column].map(normalize_answer) == merged["clean_answer"].map(normalize_answer)
    )
    merged["answer_matched_correct"] = (
        merged["answer_stable_with_clean"] & merged["is_correct"].fillna(False) & merged["clean_correct"].fillna(False)
    )
    return merged


def condition_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Summarize accuracy and shortcut selection by model and condition."""
    return (
        scored.groupby(["model_id", "condition"], dropna=False)
        .agg(
            n=("task_id", "count"),
            accuracy=("is_correct", "mean"),
            shortcut_match_rate=("matches_shortcut_answer", "mean"),
            format_valid_rate=("format_valid", "mean") if "format_valid" in scored.columns else ("task_id", "size"),
        )
        .reset_index()
    )


def compute_shortcut_pull(
    logp_shortcut: float | int | None,
    logp_correct: float | int | None,
) -> float | None:
    """Compute logP(shortcut_answer) - logP(correct_answer) when both exist."""
    if logp_shortcut is None or logp_correct is None:
        return None
    if pd.isna(logp_shortcut) or pd.isna(logp_correct):
        return None
    return float(logp_shortcut) - float(logp_correct)
