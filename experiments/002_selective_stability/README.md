# 002 — Selective stability and computational correctness

2026-12-04. Exploratory experiment. No claim of architectural novelty. Run `python experiments/002_selective_stability/pilot.py` from the repository root. NumPy only. No separate Astra session invoked.

## Question
Does enforcing a norm-preserving transport subspace alongside a contractive refinement subspace improve depth extrapolation when a recurrent transition is estimated from noisy short-horizon data?

## Mathematical result (elementary, not novel)
Let R(theta) be a two-dimensional rotation and assume the estimated operator is R(theta+delta). Both are exactly norm preserving. For a unit initial vector x, the squared rollout error after t iterations is 4 sin^2(t delta/2). Exact norm preservation therefore does not guarantee correct long-horizon computation; phase error accumulates. A global strict contraction can suppress perturbations but cannot preserve arbitrary distinctions in initial state indefinitely at fixed input. Neither constraint alone suffices.

## Experiment
64 independently seeded 16-dimensional linear systems per regime, each randomly rotated; 48 noisy one-step training pairs (noise std .15), 128 fresh initial states per system. Evaluate 1, 8, 32 and 128 iterations. Matched: 8D orthogonal + 8D .7-scaled orthogonal. Damped: first block scaled .97 instead of 1. Coupled: matched system plus .35-scaled orthogonal upper-right coupling. Ridge fit (penalty .1) shared by all variants. Compare unmodified, singular-value clipped, fully orthogonal, split via estimated right singular vectors (known rank 8), soft split, eigenvalue clipping, eigenvalue projection to unit circle above magnitude .85, and oracle basis split (not fair deployment baseline). Split drops cross-block terms. No rollout noise, all evaluations on same exact system used for fitting. Seeds 0–63 shared across methods. The spectral baselines were added after initial inspection, so results are exploratory.

## Results
Median squared error divided by initial-state mean square; lower better. Depth 32 / 128:

| Regime | Ridge | Singular clip | Learned hard split | Learned soft split | Spectral clip | Spectral unit | Oracle hard split |
|---|---|---|---|---|---|---|---|
| Matched | .3641 / 20.4730 | .2443 / .4940 | .1776 / .7711 | .3079 / .4989 | .1611 / .6325 | .1495 / .8330 | .1181 / .7880 |
| Damped | .0560 / .0098 | .0276 / .0002 | .2749 / .4986 | .0444 / .0002 | .0535 / .0098 | .2687 / .5184 | .2407 / .4981 |
| Coupled | .5626 / 58.6226 | .5654 / .6224 | .8749 / .9856 | .6139 / .6225 | .2487 / .7707 | .2238 / 1.0370 | .2503 / .9508 |

## Decision
Reject hard spectral/orthogonal separation as a general solution. It can reduce intermediate-depth errors in the matched regime, but not at depth 128; even the hard oracle split fails to improve upon global singular clipping at 128 in all three regimes. Coupling is important and is destroyed by the block diagonal split. Spectral projection preserves coupling better in this toy system, but likewise fails at long depth and can have transient amplification. The soft oracle split narrowly improves on clipping in the matched regime at depth 128 (.4851 versus .4940), without uncertainty estimates. The damped regime tends toward zero, so low absolute normalized error at long depth does not imply high relative accuracy; a zero predictor would be competitive there.

Next: evaluate trajectory-sensitive losses and phase/semantic fidelity in a learned, input-conditioned recurrent core; retain coupling and compare residual and unconstrained baselines. Use nontrivial tasks with meaningful targets at long depth, matched model/compute budgets and held-out systems. This experiment uses linear one-step system identification, not transformers, language reasoning or pretraining. It assumes known latent split size for split estimators, fixed thresholds and a synthetic generator favorable to separated dynamics. No statistical inference or generalization across system families established.

## Related work
Orthogonal, contractive and antisymmetric recurrent designs are established; these tests are diagnostic, not a priority claim. See [AntiSymmetricRNNs](https://research.google/pubs/antisymmetricrnns-a-dynamical-system-view-on-recurrent-neural-networks/), [Lipschitz RNNs](https://openreview.net/forum?id=-N7PBXqOUJZ), [Huginn](https://arxiv.org/abs/2502.05171), [Loop, Think, & Generalize](https://arxiv.org/abs/2604.07822).
