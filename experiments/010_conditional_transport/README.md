# 010 — Conditional transport versus pooled operation selection

2026-12-05. Actual NumPy execution, 4 seeds x 1024 instances per condition, 12 conditions, 64 steps. Three random permutation maps on 12 states, mixed random instructions. Correct operation r=(instruction+state mod 3) mod 3. Constructed Fourier features exp(2*pi*i*state/3), multiplied by instruction phase, scored against relation phases. Compare pooled state phase before relation softmax versus per-source relation softmax before transport. Both use supplied exact symbolic features and categorical state, no learned model. Independent noise draws across arms (different shapes); conditional arm computes more scores. No matched FLOP comparison.

Depth 64 mean endpoint / prefix / true mass, fractions:
| Noise | Inverse temperature | Pooled | Conditional |
|---|---:|---|---|
| 0 | 2 | .08716/.00073/.08404 | .81055/.25635/.41346 |
| 0 | 4 | .08325/.00171/.08426 | 1/1/.92737 |
| 0 | 8 | 1/1/.99928 | 1/1/.99981 |
| .2 | 2 | .08130/.00073/.08404 | .77222/.12793/.38530 |
| .2 | 4 | .08496/.00073/.08404 | 1/1/.87323 |
| .2 | 8 | 1/1/.99034 | 1/1/.99755 |

Conditional propagation retains source-operation dependence; pooled selection replaces p(r|x,u) with a shared distribution, losing correlation. The principle is standard probability and the Fourier construction elementary. Sharper pooled baseline solves the finite deterministic test too. Conditional result is not evidence of superiority on trained transformers, or of novel architecture. The next test should use genuinely ambiguous states, exact distribution targets, matched compute and learned representations. Reproduce with OPENBLAS_NUM_THREADS=1 python experiments/010_conditional_transport/pilot.py. No independent Astra session.

009 status: previous conversation reported 12 trained runs but original executable and raw outputs are not available in this turn; do not treat as independently reproduced.
