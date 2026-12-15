# Veil of Night

**Programming the dynamics of latent reasoning**

AI-assisted discovery of recurrent-depth neural architectures and computational mechanisms for latent-space reasoning. Initial experiments run on available hardware; compute does not define the architectural search space.

## Research question
Can frontier reasoning models derive and construct recurrent neural mechanisms that reconcile precise sequential computation, information preservation, uncertainty propagation and iterative refinement without large-scale gradient-based architecture search?

The initial architectural reference is a miniature Huginn-style prelude, shared recurrent core and coda. Compare with Universal Transformers, HRM, TRM and fixed-point approaches. The focus is internal neural computation, not adaptive halting or supervisory controller design.

## Latest experiment

[014 | What does a recurrent model carry between steps?](experiments/014_recurrent/README.md)

A loss correction recovered individual returns from two group averages on larger graphs at trained depth. The vector state still drifted at twelve steps. In a fresh matched test, passing a predicted scalar per node during training and evaluation reduced mean squared error from 2.294 to .101. A smaller reader reached .015. A generic Transformer struggled with the addresses, and a simple structured regression was stronger on the separate operator test. The experiment reports all four protocols, including a pronunciation task with real labels.

## Current paper

[When Does Depth Reveal a Hidden Routing Error?](paper/veil.pdf) · [LaTeX](paper/veil.tex) · [Study 013 and replication](experiments/013_generalization/README.md)

A model can predict the right endpoint for the wrong reason. If every operation permutes a uniform starting distribution, a shared shift in operation preferences is invisible after one move. The paper derives when a second move reveals it and what happens if we change the starting distribution instead.

In [study 013](experiments/013_generalization/README.md), a neural reader learns to decode noisy destination keys. On unseen grids, mean 12-step error fell from .272 to .102 with two-step training. One-step training from three active sources reached .050. Changing the address code at test time broke transfer. In a separate experiment on music, pronunciations and two temperature series, regrouping records modestly improved next-event forecasts. Spending half the label budget on longer observations made next-event forecasts worse on all four.

[Study 012 and replication](experiments/012_observability/README.md) · [First version of the paper](https://github.com/Ayushichadha/veil-of-night/blob/3ed3e28a215aca13eb849100be574f6a3e49ce61/paper/veil.pdf)

[011 — Conditional transport under uncertainty](reports/011_conditional_rank.md) · [010 — Constructive transport diagnostic](experiments/010_conditional_transport/README.md)

## Earlier investigations
2026-12-04: exploratory synthetic attention-operator pilot. No training, GPU or pretrained checkpoint required. No novel architecture or trained-model improvement established. No separate Astra session was used for this pilot.

2026-12-04: selective stability diagnostic — estimated orthogonal/contractive subspaces and spectral baselines on mixed linear dynamics. Hard separation failed as a general solution. See [investigation 002](experiments/002_selective_stability/README.md).

2026-12-04: [003 — trained recurrent address fidelity](experiments/003_address_fidelity/README.md), 70 runs. Residual removal advantage disappeared with different training data; query/key aligned initialization rescued all tested residual runs in this synthetic setup.

2026-12-04: [004 — coordinate alignment control](experiments/004_role_alignment/README.md), 15 runs. Functionally compensated initialization succeeded on five fresh seeds despite rotated memory coordinates; naive equal weights did not reliably help.

2026-12-04: [005 — relative addressing](experiments/005_relative_addressing/README.md). Unknown per-instance rotations, fresh symbols, paired reference vectors. Existing relative representations and ridge alignment give comparable performance. Accurate addressing does not ensure faithful transport.

2026-12-04: [006 — transport fidelity](experiments/006_transport_fidelity/README.md). Margin-dependent sharpening fails probabilistic transport and does not outperform simpler deterministic baselines.

2026-12-04: [007 — compositional fidelity](experiments/007_compositional_fidelity/README.md), 48 trained runs. Split address/relation scores improve some held-out operation compositions; benefit vanishes under mixed training.

2026-12-04: [008 — conditional composition](experiments/008_conditional_composition/README.md), 12 trained runs. Strict separation fails state-dependent relation choice; multiplicative conditioning provides partial, seed-sensitive recovery.

## Reproduce
```sh
python -m pip install -r requirements.txt
python experiments/001_recurrent_attention/pilot.py
python experiments/002_selective_stability/pilot.py
# 003 and 004 require torch; see individual experiment notes.
python experiments/003_address_fidelity/pilot.py --group base
python experiments/004_role_alignment/pilot.py compensated
```

The script regenerates detailed numerical results using fixed seeds. See the [pilot notes](experiments/001_recurrent_attention/README.md) and [research agenda](docs/research_agenda.md). Negative results are retained. Hypotheses are distinguished from evidence.
