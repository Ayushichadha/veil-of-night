# 008 — State-dependent operations and the limit of separability

2026-12-04. Executed 12 additional models, four seeds 32–35 per mode, PyTorch 2.10.0+cpu, one thread, 29.95 seconds. Same core, parameter count, initialization, graph dimensions, optimizer and batch size as 007, but 700 updates (all arms equal), new eval seed 9008 and mixed instructions. At each step the actual relation is (instruction + current node modulo 3) modulo 3. This relation is NOT supplied to the model: it must learn to infer it from the current state and instruction. Relation truth only used to measure evaluation; training loss final answer only.

## Mathematical diagnostic
For Cartesian memory, split relation logits depend only on instruction, so cannot identify state-dependent relation labels. Joint dot-product relation logits are additive u_r(state)+v_r(instruction). Such logits cannot strictly select the correct cyclic Latin-square label r=(i+j) mod R for all pairs (i,j): sum the inequalities comparing correct r with alternative r+1 over every i,j. Each class occurs once per row and column in both sets, so sums are equal, contradicting strict inequality. This is a first-step relation-argmax obstruction under the assumed architecture, not a theorem about all transformer computations or final output accuracy. The decoder can potentially exploit mixtures, and more expressive query networks are not covered.

A bilinear term can express cyclic composition: for angles a=2*pi*i/R and b=2*pi*j/R, cos(a+b)=cos(a)cos(b)-sin(a)sin(b), sin(a+b)=sin(a)cos(b)+cos(a)sin(b). Suitable feature duplication allows elementwise products to encode this mapping. This is elementary and supplies an expressivity rationale, not architectural novelty or proof of learnability.

Test conditional split with relation query qr + qn*qr (elementwise product) and same node query qn. No added trainable parameters relative to split or joint. The extra interaction costs extra elementwise operations; not exactly matched FLOPs.

## Results
Permutation evaluation, means (%) across four seeds:
| Mode | Depth 1 endpoint | Depth 4 endpoint / prefix | Depth 32 endpoint / prefix | Relation argmax correct across depth 32 |
|---|---:|---:|---:|---:|
| Joint | 61.328 | 19.629 / 9.424 | 12.744 / 0 | 35.190 |
| Split | 40.234 | 16.016 / 2.002 | 15.234 / 0 | 33.641 |
| Conditional | 88.428 | 65.088 / 61.230 | 51.270 / 42.871 | 66.524 |

Unrestricted graph depth 32 endpoint / prefix: joint 19.043 / 0, split 18.701 / 0, conditional 57.471 / 43.604. Permutation conditional per-seed prefix (32–35) = 0, 0, 86.13%, 85.35%. Conditional has clear partial improvement, not robust algorithmic execution. Small exploratory study, same fixed test seed across arms, no inference or novelty claim. No independent Astra session.

## Decision
Do not promote strict address/relation independence or the conditional product as a final architecture. A more promising question is how to preserve an invariant address interface while enabling context-dependent operator selection. Compare an ordinary MLP-conditioned query, bilinear projections, explicit Fourier-feature constructions, and state-dependent routing with matched effective compute and fresh held-out seeds. Need stronger baselines and tests beyond explicit graph memory.

Reproduce: python experiments/008_conditional_composition/pilot.py (imports 007). JSON generated beside script.
