# Veil of Night

**Programming the dynamics of latent reasoning**

AI-assisted discovery of recurrent-depth neural architectures and computational mechanisms for latent-space reasoning. Initial experiments run on available hardware; compute does not define the architectural search space.

## Research question
Can frontier reasoning models derive and construct recurrent neural mechanisms that reconcile precise sequential computation, information preservation, uncertainty propagation and iterative refinement without large-scale gradient-based architecture search?

The initial architectural reference is a miniature Huginn-style prelude, shared recurrent core and coda. Compare with Universal Transformers, HRM, TRM and fixed-point approaches. The focus is internal neural computation, not adaptive halting or supervisory controller design.

## Current paper

[When Does Depth Reveal a Hidden Routing Error?](paper/veil.pdf) · [LaTeX](paper/veil.tex) · [Evidence and reproduction](experiments/012_observability/README.md)

Study 012 shows why an accurate endpoint can conceal an incorrect operation distribution. On a specified family of randomized graphs, a second step reveals a shared routing error only when the first move creates source-dependent information. The paper derives the exact population risk, tests a one-source intervention and reports the failed mixed-depth comparison alongside a successful locked transfer study. The empirical scope is small learned routers with supplied maps and two real-label aggregation tests.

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
