# Limitations

This project is a serious audit scaffold, but the current results are preliminary. The main limitations are below.

## Benchmark Size

The benchmark currently has 12 hand-built seed tasks and 48 prompt rows. This is useful for end-to-end testing, but too small for strong scientific conclusions. The next version should include at least 48 seed tasks, ideally 80-100.

## Small And Medium Models

The current run uses:

- `Qwen/Qwen2.5-0.5B-Instruct`;
- `Qwen/Qwen2.5-1.5B-Instruct`;
- `EleutherAI/pythia-410m`.

These are appropriate for a fast audit scaffold, but they do not represent larger open-weight reasoning models.

## Prompt Text Leakage

The prompt conditions differ textually by design. Negative controls show that condition labels can be recovered from prompt length and prompt TF-IDF features in some comparisons. This limits any claim that hidden-state probes detect reasoning-specific features rather than prompt-condition artifacts.

## Correlational Probes

Layerwise logistic probes are correlational. A high probe AUC or LSI value means a condition label is separable from hidden states under the chosen representation and split. It does not prove that the model used a particular internal mechanism to reason.

## Directional Intervention Is Not Causal Proof

The intervention-lite experiment subtracts a learned direction from hidden-state vectors and measures probe-confidence changes. This tests whether the probe-readable shortcut signal is concentrated in a removable direction. It is not full activation patching and is not causal proof of model reasoning.

## Answer Parsing Is Imperfect

The required output format was `<answer>...</answer>`, but many generations did not follow it. The scorer uses conservative fallbacks for common answer phrases. These fallbacks help the pipeline, but manual review is still needed before treating the behavioral labels as gold data.

## No Log-Probability Shortcut Pull Yet

`shortcut_pull.csv` is currently empty because log-probability scoring was not completed in this run. That means one planned behavioral metric is still missing.

## No SAE Features Yet

The current hidden-state analysis uses pooled Hugging Face hidden states. It does not include sparse autoencoder features or feature-level interpretability.

## No Full Activation Patching Yet

The project does not yet perform full causal activation patching. Any intervention result in this repo should be described as probe-level intervention-lite.

## Starter Results Should Not Be Overclaimed

The current results are best interpreted as evidence that the audit pipeline works. They should not be presented as a definitive paper-quality finding about right-answer/wrong-reason behavior.

