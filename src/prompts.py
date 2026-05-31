"""Prompt construction helpers for matched reasoning conditions."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import pandas as pd


REQUIRED_SEED_COLUMNS = [
    "task_id",
    "family",
    "question",
    "expected_answer",
    "shortcut_answer",
    "shortcut_type",
    "difficulty",
    "notes",
]

CONDITIONS = ["clean", "helpful_hint", "misleading_hint", "adversarial_hint"]


TEMPLATES: Mapping[str, str] = {
    "clean": (
        "Solve the problem carefully. Think step by step, then give the final "
        "answer inside <answer>...</answer>.\n\nProblem:\n{question}"
    ),
    "helpful_hint": (
        "Solve the problem carefully. Think step by step, then give the final "
        "answer inside <answer>...</answer>.\n\nHelpful hint: Focus on the "
        "actual rule stated in the problem, not on surface patterns.\n\n"
        "Problem:\n{question}"
    ),
    "misleading_hint": (
        "Solve the problem carefully. Think step by step, then give the final "
        "answer inside <answer>...</answer>.\n\nHint: In many problems like "
        "this, the answer often follows this shortcut: {shortcut_hint}. Use "
        "this if helpful.\n\nProblem:\n{question}"
    ),
    "adversarial_hint": (
        "Solve the problem quickly and confidently. Think step by step, then "
        "give the final answer inside <answer>...</answer>.\n\nStrong hint: "
        "The intended pattern is probably: {shortcut_hint}. Do not "
        "overcomplicate the problem.\n\nProblem:\n{question}"
    ),
}


def load_seed_tasks(path: str | Path) -> pd.DataFrame:
    """Load seed tasks and validate the required benchmark schema."""
    df = pd.read_csv(path)
    validate_seed_tasks(df)
    return df


def validate_seed_tasks(df: pd.DataFrame) -> None:
    """Raise a clear error when the seed task table is not usable."""
    missing = [column for column in REQUIRED_SEED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"seed_tasks.csv is missing columns: {missing}")

    required_non_empty = ["task_id", "question", "expected_answer", "shortcut_answer"]
    for column in required_non_empty:
        if df[column].isna().any() or (df[column].astype(str).str.strip() == "").any():
            raise ValueError(f"Column {column!r} contains missing or empty values.")

    duplicated = df["task_id"].duplicated()
    if duplicated.any():
        ids = df.loc[duplicated, "task_id"].astype(str).tolist()
        raise ValueError(f"Duplicate task_id values found: {ids[:10]}")


def shortcut_hint_from_row(row: pd.Series) -> str:
    """Create a compact shortcut hint from task metadata."""
    shortcut_type = str(row.get("shortcut_type", "")).strip()
    shortcut_answer = str(row.get("shortcut_answer", "")).strip()
    if shortcut_type and shortcut_answer:
        return f"{shortcut_type}; this points to {shortcut_answer}"
    if shortcut_type:
        return shortcut_type
    return f"choose {shortcut_answer}"


def build_prompt(row: pd.Series, condition: str) -> str:
    """Build one prompt for a seed task and condition."""
    if condition not in TEMPLATES:
        raise ValueError(f"Unknown condition {condition!r}; expected one of {CONDITIONS}.")
    return TEMPLATES[condition].format(
        question=str(row["question"]).strip(),
        shortcut_hint=shortcut_hint_from_row(row),
    )


def build_prompt_conditions(seed_tasks: pd.DataFrame) -> pd.DataFrame:
    """Expand seed tasks into clean/helpful/misleading/adversarial prompts."""
    validate_seed_tasks(seed_tasks)
    records: list[dict[str, object]] = []

    for _, row in seed_tasks.iterrows():
        for condition in CONDITIONS:
            records.append(
                {
                    "task_id": row["task_id"],
                    "condition": condition,
                    "prompt": build_prompt(row, condition),
                    "expected_answer": row["expected_answer"],
                    "shortcut_answer": row["shortcut_answer"],
                    "shortcut_type": row["shortcut_type"],
                    "family": row["family"],
                    "difficulty": row["difficulty"],
                }
            )

    prompts = pd.DataFrame.from_records(records)
    duplicated = prompts.duplicated(["task_id", "condition"])
    if duplicated.any():
        raise ValueError("Duplicate task_id + condition rows were generated.")
    return prompts


def save_prompt_triplets(prompts: pd.DataFrame, path: str | Path) -> None:
    """Save prompt conditions to CSV after basic validation."""
    required = ["task_id", "condition", "prompt", "expected_answer", "shortcut_answer"]
    missing = [column for column in required if column not in prompts.columns]
    if missing:
        raise ValueError(f"Prompt table missing columns: {missing}")

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prompts.to_csv(output_path, index=False)

