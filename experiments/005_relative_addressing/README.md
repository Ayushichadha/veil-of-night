# 005 — Relative addressing under unknown per-instance rotations

2026-12-04. Executed NumPy experiment; 36 conditions, 512 draws each (18,432 condition-instance evaluations; seed reuse across conditions). No gradient training, no separate Astra session, no trained transformer. Runtime 20.56 s with one OpenBLAS thread in the execution environment.

## Question
Can cross-role addressing work without reconstructing the full latent coordinate system? Separate address correctness from repeated transport correctness.

## Setup
24-dimensional unit random symbols; 24 or 48 nodes; random permutation transitions. Per instance, independent random orthogonal coordinate change R. Independent paired anchors A,B=A R + noise, not graph nodes. Key memory K=C R + noise. Counts 0,4,8,12,24,48; noise std 0,.2,.5 divided by sqrt(24) per coordinate. Four RNG seeds, 128 draws per seed. Compare raw cosine, inaccessible known-R oracle, covariance mapping, ridge mapping (lambda .1), orthogonal Procrustes, relative signatures (C A^T and K B^T), and signatures whitened by source anchor Gram (ridge .1). Hard routing and softmax inverse temperatures 8 and 32 use the same similarity matrices. Soft propagation is over a categorical state distribution, not a continuous embedding transformer. Record address accuracy, endpoint and all-prefix accuracy, and soft probability on the true state.

## Mathematical observation / prior work
For exact paired anchors b_i=a_i R, (x R)b_i^T=x a_i^T. Relative anchor representations are established: Moschella et al., ICLR 2023 (https://arxiv.org/abs/2209.15430). In the noiseless synthetic setup, for at least two generic anchors, normalized signatures of distinct independent continuous random symbols coincide with probability zero. Thus exact nearest-neighbor identification does not require recovering all 24 dimensions. This is elementary and does not establish novel architecture or general neural correspondence.

## Selected results
48 nodes, noise .2; fraction executing every transition through depth 64 correctly, averaged over 512 instances (percent):

| Anchors | Relative signature | Ridge | Procrustes |
|---|---:|---:|---:|
| 4 | 5.27 | 6.64 | 0 |
| 8 | 76.95 | 75.00 | .98 |
| 12 | 98.63 | 99.02 | 2.73 |
| 24 | 100 | 100 | 93.16 |
| 48 | 100 | 100 | 100 |

Noiseless, 48 nodes, 8 anchors: signatures attain 100% correct nearest address; hard rollout prefix 100%, soft inverse temperature 8 prefix 0%, inverse temperature 32 prefix 98.83%. Mean true state mass at depth 64 for the latter .6573. Under known-R oracle at inverse temperature 8, endpoint/prefix can be perfect while mean true probability only .0513 (chance .0208). Thus argmax alone conceals loss of fidelity. At noise .5 and 24 anchors, hard prefix: covariance .6992, ridge .7090, signature .6582, Procrustes .4395, whitened signature .5781. With 48 anchors, ridge and Procrustes .9961, signature .9922. No consistent superiority for signatures or whitening.

## Decision
Use context-relative addressing as a baseline, not as a proposed novel mechanism. It assumes aligned anchor pairs and an isometric relation, both supplied by the generator. Procrustes in the rank-deficient case completes unobserved directions arbitrarily and is not a strong low-anchor estimator; ridge is the important comparator. Fixed temperatures explored, not independently tuned. Soft categorical propagation differs from embedding recurrence; do not generalize result to full transformers. No uncertainty intervals. Next: learned context-conditioned routing without supplied exact alignment, and transport that preserves meaningful uncertainty. 
Run OPENBLAS_NUM_THREADS=1 python experiments/005_relative_addressing/pilot.py. Generated JSON includes all per-seed metrics.
