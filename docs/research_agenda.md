# Research agenda

Initiated 2026-12-04. Working title: Programming the Dynamics of Latent Reasoning.

## Hypothesis
Recurrent computation may benefit from heterogeneous mathematical dynamics: selective preservation of computational state, precise transport, uncertainty propagation and iterative refinement. A generic recurrence can in principle express these behaviours; whether structural constraints improve learnability or extrapolation remains open.

## Architectural reference
Use a miniature Huginn-style prelude, shared recurrent core and coda. Compare shared-weight Universal Transformer variants, TRM/HRM-inspired state interactions and fixed-point approaches. Match compute and parameter budgets. Do not assume any proprietary model architecture.

## Mathematical observation
For a fixed permutation matrix P and uniform averaging matrix J, symmetric attention logits with gap beta produce A = rP + (1-r)J, with r = (exp(beta)-1)/(exp(beta)+n-1). Since PJ = JP = J, A^t = r^t P^t + (1-r^t)J. The nonuniform component decays exponentially. Removing the uniform component via J+(A-J)/r recovers P in the idealized case, but the correction requires a known synthetic coefficient and amplifies perturbations. This is a restricted construction, not a theorem about complete transformers. Hard and sparse attention are strong baselines.

## Next milestone
1. Independently reproduce pilot, add unit tests and uncertainty estimates.
2. Review recurrent transformers, orthogonal/contractive dynamics, memory, signed attention and algorithmic reasoning; identify prior-work overlap.
3. Construct a miniature shared-weight transformer baseline with measured CPU runtime; test deterministic transport, uncertainty propagation and refinement.
4. Match compute/parameters, hold out instances, seeds and depths, disclose tuning budgets and failed candidates.
5. Distinguish constructive correctness from learned generalization before transferring to small checkpoints.

## AI-assisted research protocol
Use independent reasoning-model sessions for literature analysis, mathematical construction, predictions, implementation and adversarial review. Record model identity when known, prompts, diffs, resource budgets and failures. Evaluate AI contribution separately from architecture performance. No claim of autonomous discovery without documented evidence.

## Initial reading
- [Huginn](https://arxiv.org/abs/2502.05171)
- [HRM](https://arxiv.org/abs/2506.21734)
- [TRM](https://arxiv.org/abs/2510.04871)
- [Universal Transformers](https://arxiv.org/abs/1807.03819)
- [Sparks of Weight-Space Programming](https://rikiyat.github.io/blog/weight-space-programming/)
- [An Alien Mind](https://openai.com/index/an-alien-mind/)
- [Perplexity and Intelligence](https://openai.com/index/perplexity-and-intelligence/)
