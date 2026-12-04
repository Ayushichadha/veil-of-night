# Veil of Night

**Programming the dynamics of latent reasoning**

AI-assisted discovery of recurrent-depth neural architectures and computational mechanisms for latent-space reasoning. Initial experiments run on available hardware; compute does not define the architectural search space.

## Research question
Can frontier reasoning models derive and construct recurrent neural mechanisms that reconcile precise sequential computation, information preservation, uncertainty propagation and iterative refinement without large-scale gradient-based architecture search?

The initial architectural reference is a miniature Huginn-style prelude, shared recurrent core and coda. Compare with Universal Transformers, HRM, TRM and fixed-point approaches. The focus is internal neural computation, not adaptive halting or supervisory controller design.

## Status
2026-12-04: exploratory synthetic attention-operator pilot. No training, GPU or pretrained checkpoint required. No novel architecture or trained-model improvement established. No separate Astra session was used for this pilot.

2026-12-04: selective stability diagnostic — estimated orthogonal/contractive subspaces and spectral baselines on mixed linear dynamics. Hard separation failed as a general solution. See [investigation 002](experiments/002_selective_stability/README.md).

## Reproduce
```sh
python -m pip install -r requirements.txt
python experiments/001_recurrent_attention/pilot.py
python experiments/002_selective_stability/pilot.py
```

The script regenerates detailed numerical results using fixed seeds. See the [pilot notes](experiments/001_recurrent_attention/README.md) and [research agenda](docs/research_agenda.md). Negative results are retained. Hypotheses are distinguished from evidence.
