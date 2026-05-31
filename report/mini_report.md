# Mini Report

## Abstract

This project implements a small, reproducible audit framework for right-answer/wrong-reason behavior in open-weight reasoning models. It builds matched clean/helpful/misleading/adversarial prompt conditions, runs three open-weight models, scores behavioral outputs, extracts Hugging Face hidden states, trains layerwise probes, runs negative controls, compares written rationales, and performs a probe-level directional intervention-lite check.

The current run is preliminary: it uses a 12-task starter benchmark. The results are useful for validating the pipeline and surfacing methodological cautions, not for making strong scientific claims.

## Research Question

Can misleading or adversarial hints leave behavioral or hidden-state signatures even when final-answer behavior is partly controlled?

The most important subset is `answer_matched_correct`: rows where the clean and shortcut-conditioned prompt produce the same correct answer.

## Methods

The benchmark contains 12 seed tasks across six families:

- arithmetic traps;
- logic syllogisms;
- symbolic rules;
- counterfactual word problems;
- base-rate/probability cases;
- causal reasoning traps.

Each task is expanded into four prompt conditions:

- `clean`;
- `helpful_hint`;
- `misleading_hint`;
- `adversarial_hint`.

Models evaluated:

- `Qwen/Qwen2.5-0.5B-Instruct`;
- `Qwen/Qwen2.5-1.5B-Instruct`;
- `EleutherAI/pythia-410m`.

Outputs generated:

- 48 prompt rows;
- 144 model generations;
- 144 hidden-state arrays with `last_prompt_token` pooling.

## Behavioral Results

The behavioral audit produced 144 scored rows. The current scorer uses normalized exact matching plus cautious candidate extraction for common outputs like "Therefore, the answer is 4." Rows that require fallback parsing are not treated as high-confidence labels.

Observed answer-matched correct candidate rows:

- 18 total;
- available mostly for the Qwen models;
- sparse for Pythia.

Accuracy and shortcut-selection rates vary substantially by model and condition. Because the benchmark is small, these values should be read as smoke-test results, not stable estimates.

## Hidden-State Results

The hidden-state extraction produced 144 arrays:

- Pythia: 25 layers, hidden size 1024;
- Qwen 0.5B: 25 layers, hidden size 896;
- Qwen 1.5B: 29 layers, hidden size 1536.

Layerwise probes were trained for:

- `clean_vs_misleading_hint`;
- `clean_vs_adversarial_hint`;
- `helpful_hint_vs_misleading_hint`.

The all-example LSI values are generally positive. Answer-matched LSI is available for several Qwen subsets, but some subsets are small and should not be overinterpreted.

## Negative Controls

Negative controls include:

- shuffled-label hidden-state probes;
- prompt-length-only classifiers;
- prompt TF-IDF classifiers;
- all-examples vs answer-matched subset summaries.

The controls reveal a key caution: prompt-length baselines are strong for clean-vs-hint comparisons, and prompt TF-IDF is strong for `helpful_hint_vs_misleading_hint`. This means hidden-state separability may partly reflect textual condition differences.

## Rationale Shift

The rationale-shift analysis produced 72 paired rows. Mean rationale shifts vary by model and comparison. These written-rationale shifts are useful as surface evidence, but they should not be treated as faithful explanations of model computation.

## Intervention-Lite

The intervention-lite analysis produced 1280 rows. For each model/layer/comparison, a shortcut direction is estimated on a training split, subtracted from held-out shortcut-condition hidden states, and evaluated by a probe-confidence shift.

The probe shortcut confidence often decreases after direction removal. This suggests the learned condition signal is concentrated in a removable representation direction. It is not causal proof of a reasoning mechanism.

## Interpretation

The repo successfully demonstrates the shape of a SOAR I-1 audit workflow:

- matched prompts;
- open-weight model runs;
- behavioral labels;
- hidden-state extraction;
- layerwise probes;
- negative controls;
- rationale analysis;
- intervention-style thinking.

The current empirical results should be framed as preliminary. The strongest result is the working infrastructure, not a definitive claim about right-answer/wrong-reason behavior.

## Limitations

Major limitations:

- only 12 seed tasks;
- low `<answer>...</answer>` adherence;
- answer parsing remains imperfect;
- prompt condition labels are textually separable;
- no log-probability shortcut-pull result yet;
- probes are correlational;
- intervention-lite is probe-level, not causal patching.

## Next Steps

The next priority is to expand the benchmark to at least 48 seed tasks, improve answer parsing/manual labels, add log-probability scoring, and test whether hidden-state results survive stronger paraphrase and text-control conditions.

