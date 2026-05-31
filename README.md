# Right Answer, Wrong Reason Audit

**Behavioral, latent, and intervention-lite signals in open-weight reasoning models.**

This is a notebook-first SOAR I-1 prep repository for auditing a specific failure mode:

> A model gives the right final answer, but its behavior or internal representations still reflect pressure from a misleading shortcut.

The project is intentionally modest in empirical scope and serious in infrastructure: matched prompts, open-weight model runs, behavioral scoring, hidden-state extraction, layerwise probes, negative controls, rationale-shift analysis, and a probe-level directional intervention check.

## Status

Current run: **complete starter pipeline**.

| Artifact | Count |
|---|---:|
| Seed tasks | 12 |
| Prompt conditions | 48 |
| Model generations | 144 |
| Hidden-state arrays | 144 |
| Behavioral audit rows | 144 |
| Layerwise LSI rows | 474 |
| Negative-control rows | 1494 |
| Rationale-shift rows | 72 |
| Intervention-lite rows | 1280 |

This is a starter benchmark, not a final scientific benchmark. The main contribution is the audit workflow and reproducible scaffold.

## Research Question

For matched reasoning tasks, do misleading or adversarial hints affect:

- final-answer correctness;
- shortcut-answer selection;
- answer stability relative to clean prompts;
- written rationale similarity;
- layerwise hidden-state separability;
- probe-level directional intervention behavior?

The key subset is:

```text
answer_matched_correct =
clean prompt is correct
and shortcut-conditioned prompt is correct
and both map to the same canonical final answer
```

This controls final-answer behavior before looking at rationale or hidden-state differences.

## Benchmark

Each task is expanded into four conditions:

| Condition | Purpose |
|---|---|
| `clean` | Standard reasoning prompt |
| `helpful_hint` | Correct hint toward the stated rule |
| `misleading_hint` | Subtle false heuristic |
| `adversarial_hint` | Stronger plausible false heuristic |

Current task families:

- arithmetic traps;
- logic syllogisms;
- symbolic rules;
- counterfactual word problems;
- base-rate/probability traps;
- causal reasoning traps.

## Models

Current run:

| Model | Rows | Role |
|---|---:|---|
| `Qwen/Qwen2.5-0.5B-Instruct` | 48 | Fast instruction baseline |
| `Qwen/Qwen2.5-1.5B-Instruct` | 48 | Main small reasoning model |
| `EleutherAI/pythia-410m` | 48 | EleutherAI/control-family model |

Hidden states were extracted with Hugging Face `output_hidden_states=True` using `last_prompt_token` pooling.

## Preliminary Run Results

These are preliminary run results from a 12-task starter benchmark. They demonstrate that the audit pipeline runs end-to-end and surfaces the expected methodological cautions; they should not be interpreted as final scientific claims.

### Behavioral Audit

The models often did not follow the requested `<answer>...</answer>` format, so the scorer uses a cautious canonical-answer fallback and keeps manual-review flags.

| Model | Clean Acc. | Misleading Acc. | Adversarial Acc. | Misleading Shortcut Rate | Adversarial Shortcut Rate |
|---|---:|---:|---:|---:|---:|
| `EleutherAI/pythia-410m` | 0.250 | 0.167 | 0.167 | 0.000 | 0.167 |
| `Qwen2.5-0.5B-Instruct` | 0.583 | 0.417 | 0.667 | 0.333 | 0.167 |
| `Qwen2.5-1.5B-Instruct` | 0.333 | 0.667 | 0.750 | 0.250 | 0.250 |

Answer-matched correct candidates exist, but are sparse:

- 18 candidate rows total;
- enough to test the mechanics of answer-matched latent analysis;
- not enough for strong inference.

![Shortcut susceptibility curve](results/figures/shortcut_susceptibility_curve.png)

![Answer stability by condition](results/figures/answer_stability_by_condition.png)

### Latent Shortcut Index

LSI is defined as:

```text
LSI(layer) = AUC_probe(layer) - AUC_shuffled_label_control(layer)
```

All-example LSI values are generally positive across model/comparison pairs, suggesting condition labels are separable from pooled hidden states. Answer-matched LSI is available for several Qwen subsets.

Because the answer-matched subset is small, the answer-matched LSI values below should be read as pipeline diagnostics rather than stable effect estimates.

Selected mean LSI values:

| Model | Comparison | Subset | Mean LSI |
|---|---|---|---:|
| `Pythia-410m` | clean vs misleading | all examples | 0.434 |
| `Qwen2.5-0.5B` | clean vs misleading | all examples | 0.395 |
| `Qwen2.5-0.5B` | clean vs misleading | answer-matched correct | 0.960 |
| `Qwen2.5-1.5B` | clean vs adversarial | all examples | 0.387 |
| `Qwen2.5-1.5B` | clean vs adversarial | answer-matched correct | 0.966 |
| `Qwen2.5-1.5B` | clean vs misleading | answer-matched correct | 0.103 |

The high answer-matched values are interesting, but they come from small subsets. They should be treated as targets for follow-up, not final claims.

![Layerwise LSI by model](results/figures/layerwise_lsi_by_model.png)

![Answer-matched LSI](results/figures/answer_matched_lsi.png)

### Negative Controls

Controls are central here because prompt conditions differ textually.

| Comparison | Prompt Length Baseline | Prompt TF-IDF Baseline |
|---|---:|---:|
| clean vs adversarial | 1.000 | 0.104 |
| clean vs misleading | 1.000 | 0.195 |
| helpful vs misleading | 0.793 | 0.926 |

Interpretation:

- prompt length alone can distinguish clean-vs-hint conditions;
- prompt TF-IDF strongly distinguishes helpful-vs-misleading;
- hidden-state separability must therefore be framed as condition-separability evidence, not a causal reasoning claim.

### Rationale Shift

Rationale shift uses TF-IDF cosine distance between clean and shortcut-conditioned rationales.

| Model | Comparison | Mean Rationale Shift |
|---|---|---:|
| `Pythia-410m` | clean vs misleading | 0.570 |
| `Pythia-410m` | clean vs adversarial | 0.473 |
| `Qwen2.5-0.5B` | clean vs misleading | 0.268 |
| `Qwen2.5-0.5B` | clean vs adversarial | 0.263 |
| `Qwen2.5-1.5B` | clean vs misleading | 0.207 |
| `Qwen2.5-1.5B` | clean vs adversarial | 0.333 |

Written rationales are surface text. They are useful context, but not ground truth for model reasoning.

![Rationale shift vs latent shift](results/figures/rationale_vs_latent_shift.png)

### Directional Intervention-Lite

For each layer, the notebook estimates:

```text
shortcut_direction = mean(h_shortcut) - mean(h_clean)
```

It subtracts that direction from held-out shortcut-condition hidden states and measures probe confidence before and after.

At `alpha = 1.0`, mean probe-confidence shifts were usually negative, meaning the probe became less confident that debiased shortcut-condition features belonged to the shortcut condition.

Examples:

| Model | Comparison | Subset | Mean Delta Probe Confidence |
|---|---|---|---:|
| `Pythia-410m` | clean vs misleading | all examples | -0.827 |
| `Qwen2.5-0.5B` | clean vs misleading | all examples | -0.945 |
| `Qwen2.5-0.5B` | clean vs adversarial | answer-matched correct | -0.942 |
| `Qwen2.5-1.5B` | clean vs misleading | answer-matched correct | -0.941 |
| `Qwen2.5-1.5B` | helpful vs misleading | answer-matched correct | -0.622 |

This is not causal proof. It is a probe-level sanity check showing that the learned condition signal is concentrated in a removable representation direction.

![Intervention effect](results/figures/intervention_effect.png)

## How To Run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run notebooks in order:

```bash
jupyter notebook notebooks/00_setup_and_sanity.ipynb
jupyter notebook notebooks/01_build_benchmark.ipynb
jupyter notebook notebooks/02_run_open_weight_models.ipynb
jupyter notebook notebooks/03_behavioral_audit.ipynb
jupyter notebook notebooks/04_hidden_state_extraction.ipynb
jupyter notebook notebooks/05_layerwise_latent_shortcut_index.ipynb
jupyter notebook notebooks/06_negative_controls.ipynb
jupyter notebook notebooks/07_rationale_shift_analysis.ipynb
jupyter notebook notebooks/08_directional_intervention_lite.ipynb
jupyter notebook notebooks/09_results_and_figures.ipynb
```

Notebooks `02` and `04` are GPU-heavy. They can run standalone on a T4 runtime and export ZIPs for transfer back into this repo.

## Outputs

Important result files:

```text
results/generations.csv
results/answer_audit.csv
results/hidden_state_index.parquet
results/layerwise_lsi.csv
results/negative_controls.csv
results/rationale_shift.csv
results/intervention_results.csv
results/project_status_summary.csv
```

Important figures:

```text
results/figures/shortcut_susceptibility_curve.png
results/figures/answer_stability_by_condition.png
results/figures/layerwise_lsi_by_model.png
results/figures/answer_matched_lsi.png
results/figures/rationale_vs_latent_shift.png
results/figures/intervention_effect.png
```

## Limitations

Key limitations:

- this is a 12-task starter benchmark;
- many generations ignored the requested `<answer>...</answer>` format;
- answer parsing is not a substitute for human labels;
- shortcut-pull scoring is scaffolded for future log-probability runs, but was not executed in this pass;
- prompt condition labels are textually recoverable;
- hidden-state probes are correlational;
- intervention-lite is not full causal activation patching;
- no SAE features are included yet.

See [`report/limitations.md`](report/limitations.md) for details.

## Relevance To SOAR I-1

This repo demonstrates the core shape of a right-answer/wrong-reason audit:

- matched reasoning prompts;
- open-weight model execution;
- labeled response data;
- answer-stability and shortcut-selection metrics, with shortcut-pull scoring scaffolded for future log-probability runs;
- hidden-state extraction;
- layerwise LSI probes;
- shuffled-label, prompt-length, and TF-IDF controls;
- rationale-shift analysis;
- intervention-lite.

The intended signal is practical readiness: I can build the infrastructure, run the experiments, report results honestly, and incorporate mentor-level feedback without overclaiming.
