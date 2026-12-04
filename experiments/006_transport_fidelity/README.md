# 006 — Transport fidelity across deterministic and stochastic computation

2026-12-04. Executed NumPy diagnostic, 9 conditions, 2,048 instances each (18,432 condition-instance evaluations, seeds reused). No separate Astra session. Not a trained neural model.

## Hypothesis
A margin-dependent attention inverse temperature might mitigate leakage in repeated deterministic transport without forcing a fixed extremely sharp operator. Test against stochastic transitions where sharpening can erase meaningful probability.

## Setup
32 states. Exact transitions P (random permutation), .75 P + .25 Q (two independently sampled permutations), or dense Dirichlet rows. Observed score = log(.95 target + .05/N) + additive Gaussian logit noise with std 0,.2,.5. Seven operators share scores and initial states. Softmax, inverse-temperature 4 and 16, hard argmax, sparsemax, and a margin-dependent sharpening rule using clip(log((N-1)/.01)/max(top1-top2 gap,1e-6),1,16). Unclipped rule bounds off-top mass by .01, but clipped rule does not universally guarantee this. Last comparator subtracts known artificial uniform leakage from ordinary softmax and renormalizes; this comparator has oracle knowledge of the generator. No tuning, but constructed after experiments 001 and 005. Error is total variation from exact distribution, not just correct endpoint class.

## Selected results
Mean total variation at depth 4, noise .2, lower better.

| Operator | Deterministic | Two-branch | Dense |
|---|---:|---:|---:|
| Softmax | .1859 | .1584 | .0189 |
| Sharp 4 | .0000 | .5827 | .3036 |
| Sharp 16 | .0000 | .6624 | .8100 |
| Hard | .0000 | .6630 | .9654 |
| Sparsemax | .0000 | .5558 | .4195 |
| Margin sharp | .0236 | .6610 | .8098 |
| Known leakage (oracle) | .0263 | .0914 | .0195 |

## Decision
Reject the margin-dependent sharpening rule: fails stochastic cases and does not beat simpler deterministic baselines. Apparent confidence in the top address is not evidence that other probabilities are semantically irrelevant. Results support the distinction between retrieval and transport, but do not establish an architecture improvement. Stochastic targets and leakage are explicitly synthesized, not real model outputs; probabilities may not be the appropriate representation of every reasoning computation. No independent validation or confidence intervals. Prior work on sparse attention and adaptive temperature: https://arxiv.org/abs/2506.16640.

Reproduce: OPENBLAS_NUM_THREADS=1 python experiments/006_transport_fidelity/pilot.py
