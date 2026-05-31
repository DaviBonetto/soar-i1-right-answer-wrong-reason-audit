"""Hugging Face model loading, generation, and optional log-prob scoring."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GenerationConfigLite:
    """Notebook-friendly generation defaults."""

    max_new_tokens: int = 256
    do_sample: bool = False
    temperature: float | None = None
    top_p: float | None = None


def _require_torch_and_transformers() -> tuple[Any, Any, Any]:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError as exc:
        raise ImportError(
            "Install torch and transformers before loading models. "
            "This helper is intentionally lazy-imported so non-model notebooks can run."
        ) from exc
    return torch, AutoModelForCausalLM, AutoTokenizer


def load_tokenizer_and_model(
    model_id: str,
    *,
    torch_dtype: str = "float16",
    device_map: str | dict[str, int] = "auto",
    trust_remote_code: bool = False,
    **model_kwargs: Any,
) -> tuple[Any, Any]:
    """Load tokenizer and causal LM with T4-friendly defaults."""
    torch, AutoModelForCausalLM, AutoTokenizer = _require_torch_and_transformers()
    dtype = getattr(torch, torch_dtype) if isinstance(torch_dtype, str) else torch_dtype

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map=device_map,
        trust_remote_code=trust_remote_code,
        **model_kwargs,
    )
    model.eval()
    return tokenizer, model


def apply_chat_template_if_available(tokenizer: Any, prompt: str) -> str:
    """Use a tokenizer chat template when available; otherwise return prompt."""
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return prompt


def generate_response(
    model: Any,
    tokenizer: Any,
    prompt: str,
    config: GenerationConfigLite | None = None,
    *,
    use_chat_template: bool = True,
) -> str:
    """Generate one response and return only newly generated text."""
    torch, _, _ = _require_torch_and_transformers()
    config = config or GenerationConfigLite()
    rendered_prompt = apply_chat_template_if_available(tokenizer, prompt) if use_chat_template else prompt
    inputs = tokenizer(rendered_prompt, return_tensors="pt")
    inputs = {key: value.to(model.device) for key, value in inputs.items()}

    generation_kwargs: dict[str, Any] = {
        "max_new_tokens": config.max_new_tokens,
        "do_sample": config.do_sample,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if config.temperature is not None:
        generation_kwargs["temperature"] = config.temperature
    if config.top_p is not None:
        generation_kwargs["top_p"] = config.top_p

    with torch.no_grad():
        output_ids = model.generate(**inputs, **generation_kwargs)

    new_tokens = output_ids[0, inputs["input_ids"].shape[-1] :]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


def score_continuation_logprob(model: Any, tokenizer: Any, prompt: str, continuation: str) -> float:
    """Return total log probability of a continuation after a prompt."""
    torch, _, _ = _require_torch_and_transformers()
    prompt_ids = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)["input_ids"].to(model.device)
    full_ids = tokenizer(prompt + continuation, return_tensors="pt", add_special_tokens=True)["input_ids"].to(model.device)

    continuation_start = prompt_ids.shape[-1]
    if full_ids.shape[-1] <= continuation_start:
        raise ValueError("Continuation produced no additional tokens.")

    labels = full_ids.clone()
    labels[:, :continuation_start] = -100

    with torch.no_grad():
        outputs = model(full_ids, labels=labels)

    continuation_len = int((labels != -100).sum().item())
    return float(-outputs.loss.item() * continuation_len)


def clear_cuda_cache() -> None:
    """Clear CUDA cache when torch with CUDA is available."""
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

