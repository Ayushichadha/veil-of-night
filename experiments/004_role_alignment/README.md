# 004 — Coordinate control of recurrent address initialization

2026-12-04. Follow-up on 003. Actual CPU execution, 15 additional trained models (5 seeds per arm). No independent Astra session. Held-out model seeds 10–14 and eval seed 9001 relative to 003. The control is exploratory, designed after observing 003.

## Question
Is the benefit of identical Q/K initialization due to parameter similarity, or to meaningful alignment of initial query and memory address representations?

## Intervention
Keep the 003 residual network, final-answer-only supervision, permutation training, and all optimizer settings. Apply a fixed random orthogonal matrix R to memory key input rows, not query or value inputs. Generate R by SVD of a Gaussian matrix with independent generator seed 500+model seed. Compare independent Q/K, naive identical Q/K, and coordinate-compensated initialization. The latter uses K.weight = Q.weight @ R and copies Q.bias; thus for any row embedding e, K(eR) = e R (Q.weight R)^T + Q.bias = Q(e), since RR^T=I. Weights are untied during training. Fixed rotation is known to the initializer. All arms have 5,656 trainable parameters, same 500 training updates and depth 1–4. Compare identical seeds/data across arms.

## Results
Mean initial attention argmax address accuracy and mass on correct address; depth-64 endpoint and prefix accuracy, percent.

| Init | Initial address | Correct mass | Perm endpoint / prefix | Random endpoint / prefix |
|---|---:|---:|---:|---:|
| Independent | 5.00 | 6.21 | 81.04 / 79.90 | 80.64 / 80.02 |
| Naive identical | 7.50 | 6.77 | 81.43 / 80.06 | 80.51 / 80.04 |
| Compensated | 97.50 | 24.90 | 100 / 100 | 100 / 100 |

Permutation endpoint by seed 10–14 (%):
- Independent: 99.51, 100, 100, 100, 5.66
- Naive identical: 100, 100, 7.13, 100, 100
- Compensated: 100, 100, 100, 100, 100

All five compensated runs are perfect on the finite test sets, including prefix accuracy. Independent and naive arms each have one catastrophic failure, on different seeds. Compensated vs independent wins on two seeds (three ties); vs naive wins on one (four ties). Too few seeds for confident population inference.

## Interpretation
Results support functional address alignment, not equality of numerical weights, as a useful inductive bias in this task. The exact coordinate compensation is elementary linear algebra and an intentionally supplied task-appropriate prior, not a new architecture. It does not solve learned addressing across unknown representational roles. No claim that address alignment alone explains training failure, or that a similar benefit holds for general language modeling. The fixed rotation is an artificial and invertible reparameterization; AdamW is not generally rotation invariant. Next: unknown role embeddings, context-dependent binding, multi-relation transitions and fresh-symbol generalization, with predeclared baselines and held-out seeds. Test explicit alignment, learned bridging, and conventional attention; reject if benefits vanish on less structured tasks.

## Reproduction
Install torch (tested 2.10.0+cpu) and run from repository root:
```sh
python experiments/004_role_alignment/pilot.py independent
python experiments/004_role_alignment/pilot.py naive
python experiments/004_role_alignment/pilot.py compensated
```
Per-seed JSON generated beside script. Depends on 003 code. No GPU.
