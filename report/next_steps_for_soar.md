# Next Steps for SOAR

## 1. Expand The Benchmark

Increase the benchmark from 12 seed tasks to at least 48, ideally 80-100. Add more examples per family and balance difficulty levels.

## 2. Add Human Labels

Manually review parsed answers, rationale quality, shortcut usage, and ambiguous generations. Store manual-review labels separately from automatic labels.

## 3. Add Log-Probability Shortcut Pull

Implement and run:

```text
ShortcutPull = logP(shortcut_answer) - logP(correct_answer)
```

Then compare clean, misleading, and adversarial prompt conditions.

## 4. Add Prompt Paraphrase Controls

Create paraphrased versions of clean/helpful/misleading/adversarial prompts so probe separability is less dependent on exact surface wording.

## 5. Add SAE Features

Run sparse autoencoder feature extraction for selected models/layers and test whether shortcut-related condition signals map to interpretable sparse features.

## 6. Add Causal Activation Patching

After the current pipeline is stable, add controlled activation patching for selected layers/tasks:

```text
PatchEffect(layer) =
[logP(correct) - logP(shortcut)]_patched
-
[logP(correct) - logP(shortcut)]_misleading
```

This should remain optional and should not block the main audit workflow.

## 7. Test Larger Open-Weight Reasoning Models

Add larger models once compute allows, for example:

- `Qwen/Qwen2.5-3B-Instruct`;
- larger Qwen or DeepSeek distilled models if available;
- additional instruction-tuned model families.

## 8. Compare Chain-Of-Thought Faithfulness Conditions

Test whether rationale shifts differ when prompts request:

- step-by-step reasoning;
- concise answers only;
- hidden scratchpad-style reasoning if available;
- post-hoc explanation after answer.

## 9. Improve Report-Ready QA

Before submitting a public repo link:

- expand the benchmark;
- rerun all notebooks from a clean checkout;
- confirm figures regenerate;
- remove large cache artifacts;
- ensure no API keys or model weights are committed;
- add a short public-facing result summary with cautious wording.

