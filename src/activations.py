"""Hidden-state extraction helpers for Hugging Face causal LMs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError("Install torch before extracting activations.") from exc
    return torch


def extract_hidden_states(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    pooling: str = "last_prompt_token",
    max_length: int | None = None,
) -> np.ndarray:
    """Extract pooled hidden states for one prompt.

    Returns an array shaped `(n_layers, hidden_size)`, including the embedding
    output if the model returns it as hidden state 0.
    """
    if pooling != "last_prompt_token":
        raise NotImplementedError("Block 2 supports only last_prompt_token pooling.")

    torch = _require_torch()
    inputs = tokenizer(prompt, return_tensors="pt", truncation=max_length is not None, max_length=max_length)
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs, output_hidden_states=True, use_cache=False)

    token_index = int(inputs["attention_mask"][0].sum().item()) - 1
    vectors = [state[0, token_index, :].detach().float().cpu().numpy() for state in outputs.hidden_states]
    return np.stack(vectors, axis=0)


def save_hidden_state_array(
    array: np.ndarray,
    output_dir: str | Path,
    *,
    model_id: str,
    task_id: str,
    condition: str,
    pooling: str = "last_prompt_token",
) -> Path:
    """Save one hidden-state array as compressed NPZ and return its path."""
    safe_model = model_id.replace("/", "__")
    output_path = Path(output_dir) / safe_model / f"{task_id}__{condition}__{pooling}.npz"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, hidden_states=array)
    return output_path


def build_hidden_state_index(records: list[dict[str, object]]) -> pd.DataFrame:
    """Build a compact index for saved hidden-state arrays."""
    columns = ["model_id", "task_id", "condition", "pooling", "path", "n_layers", "hidden_size"]
    return pd.DataFrame.from_records(records, columns=columns)


def load_hidden_state_npz(path: str | Path) -> np.ndarray:
    """Load a compressed hidden-state array saved by this module."""
    with np.load(path) as data:
        return data["hidden_states"]

