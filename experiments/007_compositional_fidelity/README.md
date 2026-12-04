# 007 — Compositional fidelity: separating address and relation

2026-12-04. Executed 48 trained models in PyTorch 2.10.0+cpu, one thread each. No separate Astra session. Three modes, identical nominal parameter count 6,732, 350 AdamW updates, learning rate .003, batch 64, final-answer supervision, depth cycles 1–4. Node count 12, three separately sampled permutation graphs per instance. Operation instruction provided at every step, no discrete feedback. Shared node embedding and relation embedding, shared recurrent cross-attention and MLP. Node Q/K and relation Q/K are each aligned at initialization only. Joint: score = (qn+qr)·(kn+kr)/sqrt(D). Split: (qn·kn+qr·kr)/sqrt(D). Indexed: split with explicit mask selecting given relation; relation projection parameters counted but effectively inactive. Joint and split use same parameter shapes, not exactly equal FLOPs. Split eliminates cross terms qr·kn and qn·kr. For Cartesian-product memory both scores are additive across key axes, so both attention distributions factorize; split uniquely enforces invariance of source-address scores to instruction and relation scores to state. No claim of novelty.

## Protocol
Train with same operation repeated across each example, or random mixed instructions. Test fresh permutation and unrestricted maps, with same/mixed/cyclically alternating instructions, through 32 steps. 512 graphs per eval condition, fixed seed 9007 reused across model seeds. First cohort seeds 20–23; mixed-training cohort same seeds; post-inspection replication seeds 24–31 with same-operation training. Replication changes model/training seeds, not eval seed. Prefix = every answer correct through depth, not just endpoint.

## Results
Depth-32 endpoint / prefix accuracy (%) on unseen mixed instruction sequences.

| Training / cohort | Mode | Permutation | Unrestricted |
|---|---|---|---|
| Same, 20–23 | Joint | 78.613 / 76.904 | 89.746 / 81.055 |
| Same, 20–23 | Split | 100 / 100 | 100 / 100 |
| Same, 20–23 | Indexed | 100 / 100 | 100 / 100 |
| Same, 24–31 | Joint | 89.478 / 88.428 | 93.311 / 89.990 |
| Same, 24–31 | Split | 100 / 100 | 100 / 100 |
| Same, 24–31 | Indexed | 98.682 / 98.682 | 99.902 / 98.755 |
| Mixed, 20–23 | All three | 100 / 100 | 100 / 100 |

Split perfect in all 12 same-training seeds, joint in 10/12, indexed 11/12 (permutation mixed prefix). Relation mass for joint is 99.932% in initial cohort despite poor mean prefix, indicating that identifying the relation is insufficient. No population-level statistical claim, small seeds and fixed test instances. All models perfect on all six evaluation regimes in mixed-training cohort.

## Decision
Keep split as a strong task-matched baseline, not proposed architecture. Benefit is concentrated in a few failed seeds, disappears in tested mixed-training condition. The Cartesian memory and explicit instruction are strong supplied priors; no evidence on implicit operation discovery or natural language. Related compositionality literature: https://ijcai.org/proceedings/2024/533 and https://journals.plos.org/plosone/article?id=10.1371%2Fjournal.pone.0340088. Follow-up 008 tests context-dependent operation selection.

## Reproduce
From repo root, after installing torch:
```sh
python experiments/007_compositional_fidelity/pilot.py --schedule same
python experiments/007_compositional_fidelity/pilot.py --schedule mixed
python experiments/007_compositional_fidelity/pilot.py --schedule same --first 24 --seeds 8
```
Generated JSON: per seed, regime, depth, endpoint/prefix accuracy and mean correct-relation attention mass.
