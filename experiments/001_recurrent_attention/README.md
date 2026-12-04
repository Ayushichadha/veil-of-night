# 001 — Recurrent attention transport

2026-12-04. Exploratory CPU-only NumPy pilot. Run `python experiments/001_recurrent_attention/pilot.py` from the repository root to regenerate complete results.json. No model checkpoint or training required. 512 instances per condition, 32 states, depth up to 128; seeds 42 and 123.

## Experiment 1
Fixed deterministic permutation transitions; zero-mean additive state noise (std 0.01), Gaussian logit perturbations fixed across depth. A two-branch regime uses a 0.75/0.25 mixture of permutations, without state noise.

Selected accuracy at depth 128:

| Logit noise std | Softmax | Corrected | Sharper softmax | Hard | Sparsemax |
|---|---:|---:|---:|---:|---:|
| 0 | 4.10% | 100% | 93.75% | 100% | 100% |
| 0.15 | 4.88% | 42.38% | 88.48% | 100% | 100% |

## Experiment 2
Deterministic, two-branch and dense (independent uniform-Dirichlet rows) stochastic operators. No state noise. Total variation distance to exact distribution at depth 4, logit noise std 0.5 (lower is better):

| Regime | Softmax | Projected correction | Robust | Top-2 | Hard | Sparsemax |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic | .849031 | .355593 | .020746 | .201783 | 0 | .000125 |
| Two-branch | .590620 | .320805 | .224983 | .201889 | .702591 | .486716 |
| Dense | .049051 | .066285 | .123726 | .624084 | .966691 | .456501 |

## Conclusion and limitations
Do not promote either experimental modification: hard/sparse attention outperform correction in the tested deterministic regime, top-2 is stronger than the robust operator for this two-branch setting, and softmax wins the dense regime. All methods share operators and perturbations within conditions. The corrected operator uses the known synthetic mixing coefficient, can have negative entries and amplify errors. The robust median/MAD threshold of 3 was selected during exploration; no held-out validation. Results are fixed attention matrix experiments, not full transformer evaluations. No uncertainty intervals, novelty claim, or separate Astra session attribution. The code key high_temperature is actually sharper softmax (inverse temperature 2). Full results are regenerated locally, not tracked.
