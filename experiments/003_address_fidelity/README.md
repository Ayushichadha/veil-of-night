# 003 — Recurrent address fidelity: architecture, data and initialization

2026-12-04. Exploratory CPU training in ChatGPT (PyTorch 2.10.0+cpu, one thread); no independent Astra session. Actual execution of all 70 model runs. Reproduction driver groups the same executed training configurations. This is a single-state recurrent cross-attention network inspired by a shared transformer core, not a full Huginn/HRM reproduction.

## Setup
16 nodes, shared 24D embeddings, fixed graph key/value memory, one query state, attention, output projection, layer norm, residual MLP, output classifier. 5,656 parameters per model. Fresh random permutations (bijective) or independent uniform successors (unrestricted); input includes all successor labels and start index. Each training batch contains 96 examples, depth cycles 1–4; 500 AdamW steps at lr .003. Train seeds 100+model seed; eval seed 9000, 1,024 fresh graphs per regime reused across seeds and variants. Evaluate depths 1,4,8,16,32,64. Accuracy at depth and prefix accuracy (all transitions correct through depth). No discrete feedback or teacher forcing at inference. All compared models have identical parameter count and same training depth/steps. Overwrite removes only attention residual; memory and MLP residual unchanged. Dense loss uses ground-truth intermediate nodes, final loss only last node.

## Results
Mean across model seeds, depth 64. Accuracy / prefix accuracy in percent.

| Train | Architecture / supervision / init | Seeds | Permutation test | Random test |
|---|---|---:|---:|---:|
| Permutation | Residual / final / independent | 10 | 43.93 / 40.26 | 42.18 / 40.13 |
| Permutation | Residual / dense / independent | 10 | 53.16 / 50.19 | 50.73 / 50.04 |
| Permutation | Overwrite / final / independent | 10 | 68.46 / 64.93 | 59.86 / 59.79 |
| Permutation | Overwrite / dense / independent | 10 | 85.61 / 83.54 | 49.81 / 49.61 |
| Random | Residual / dense / independent | 5 | 100 / 100 | 100 / 100 |
| Random | Overwrite / dense / independent | 5 | 99.90 / 99.90 | 99.49 / 99.41 |
| Permutation | Residual / dense / aligned | 10 | 100 / 100 | 100 / 100 |
| Permutation | Residual / final / aligned | 10 | 100 / 100 | 100 / 100 |

Permutation-trained independent-init mean accuracy by depth (%):

| Depth | Residual final | Residual dense | Overwrite final | Overwrite dense |
|---:|---:|---:|---:|---:|
| 1 | 44.54 | 98.00 | 99.64 | 99.99 |
| 4 | 50.49 | 53.71 | 88.73 | 99.52 |
| 8 | 49.63 | 53.08 | 78.60 | 97.20 |
| 16 | 44.72 | 53.15 | 71.70 | 92.71 |
| 32 | 43.74 | 53.11 | 69.33 | 88.04 |
| 64 | 43.93 | 53.16 | 68.46 | 85.61 |

At depth 64 (permutation test), overwrite-final improves over residual-final in 6/10 paired seeds (3 ties), and overwrite-dense in 5/10 (1 tie); paired mean differences +24.53 and +32.44 percentage points. Residual-independent reaches >=99% in 4/10 final and 5/10 dense seeds. All 20 aligned runs achieve 100% endpoint and prefix accuracy in both test regimes. Random-training comparison is exploratory (five seeds).

## Mechanistic hypothesis and intervention
For uniform attention over nodes, the attended value is the mean of destination embeddings. For permutation graphs the destination multiset is constant; at uniform attention this representation cannot distinguish graph instances, unlike unrestricted maps. This observation does NOT prove why learning failed: gradients through attention remain possible, and random maps also alter trajectories and answer distributions. We then copied Q weights and biases into K at initialization only (not tied thereafter). Shared node embeddings provide a matching inductive bias. Mean initial attention mass on the correct address across ten seeds and 16 nodes rises from .059956 to .246543, initial argmax address accuracy from .04375 to .9875. Q=K makes the attention scores a Gram matrix at initial node embeddings; self-dot products need not always be maximal. Result supports address initialization as a causal intervention in this setup; not proof that symmetry explains every failure.

## Decision
Do not promote residual removal. The apparent benefit depends on train/test distribution and initialization. Prioritize reusable computational addressing and state compatibility across loops. Aligned initialization is a strong diagnostic baseline, not an established novel architecture. All results exploratory; interventions selected after inspecting earlier runs; no uncertainty intervals or independent confirmation. Test sets fixed across comparisons and finite; perfect test accuracy is not a proof of algorithmic correctness on all graphs. Training depth != general language reasoning difficulty. Next: preregister held-out seeds, vary graph size/representation, decouple query and key embeddings, compare tied QK and identity/temperature baselines, test robustness to aliasing and changing relations, then full recurrent transformer. Input access was held fixed, not ablated. No claims about frontier models or scaling.

## Reproduce
Install torch (tested 2.10.0+cpu). From repository root run:
```sh
python experiments/003_address_fidelity/pilot.py --group base
python experiments/003_address_fidelity/pilot.py --group random
python experiments/003_address_fidelity/pilot.py --group aligned
python experiments/003_address_fidelity/pilot.py --group init
```
Each training group writes per-seed and per-depth JSON locally. Related work: [Loop, Think, & Generalize](https://arxiv.org/abs/2604.07822), [Beyond the Training Horizon](https://arxiv.org/abs/2609.33144), [What Makes Recurrence Generalize Across Lengths?](https://arxiv.org/abs/2611.29171), [pointer-chasing technical report](https://huggingface.co/eac123/ptr-recurrent-depth/blob/main/REPORT.md). No priority claim.
