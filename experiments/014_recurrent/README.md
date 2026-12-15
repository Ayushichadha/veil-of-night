# 014 | What does a recurrent model carry between steps?

[Prior study](../013_generalization/README.md) · [Derivations](derivations.md) · [Statistical checks](analyze.py)

A model can learn an accurate short program and still fail when it reuses the same block. We tested two decisions separately. How should training weight the difference between two group averages? What should the model pass to its next step?

![Two paired comparisons showing lower errors from correcting group loss at three steps and training with scalar feedback at twelve steps](paired.png)

Diamonds show arithmetic means. Lines pair the same training seed within each panel. The experiments use different seeds and graph distributions. Both axes are logarithmic. Lower mean squared error (MSE) is better.

## Protocols and decisions

Each row has its own design committed before that test. Later designs used observations from earlier ones. Intervals are paired two-sided Student intervals over seeds. Differences subtract the reference. No panel, node or word is counted as an independent replicate.

| Planned comparison | Seeds improved | Mean change | 95% interval | 98.75% interval |
|---|---:|---:|---:|---:|
| [Group loss](https://github.com/Ayushichadha/veil-of-night/blob/e4dd2a3946b64f98d56cfa0d1799e2542909484b/experiments/014_recurrent/protocol.md), corrected vs ordinary | 20/20 | −.35583 | [−.36094, −.35072] | [−.36257, −.34909] |
| [Frozen operator](https://github.com/Ayushichadha/veil-of-night/blob/6b2a4bc90f1bd47912e0b4137800246979094d6f/experiments/014_recurrent/transfer_protocol.md), signed vs coordinate | 15/20 | −.00799 | [−.01431, −.00166] | [−.01633, +.00035] |
| [Stress](https://github.com/Ayushichadha/veil-of-night/blob/6996e678878af0fdde60794869d99bbca7663db7/experiments/014_recurrent/stress_protocol.md), corrected vs ordinary | 9/12 | −.00243 | [−.00479, −.00006] | [−.00562, +.00077] |
| [Feedback](https://github.com/Ayushichadha/veil-of-night/blob/084a9ed7709ac6ea54aba67ed783c75d93c3a0b7/experiments/014_recurrent/state_protocol.md), scalar vs vector | 16/16 | −2.19296 | [−3.40243, −.98349] | [−3.80258, −.58335] |

All four met their own criteria. The final column is a post-hoc Bonferroni sensitivity check for four comparisons. Only group loss on programs and scalar feedback clear the original −.05 margins under that check. The two smaller effects are uncertain. Wider intervals do not undo adaptive choices of questions. The frozen test reused checkpoints. Stress results condition on one fixed dictionary partition.

## 1. Can two pooled labels train a recurrent predictor?

Each node has two addresses. Each step chooses between them stochastically. The probability of the first move is 0.5 + 0.325 u + 0.15 tanh(x), with a shared instruction u in {−1,1} and local Gaussian x. A terminal node pays −1 or +1. The individual target is the expected payoff from that start. Prediction proceeds backward through the instructions. The correct update is a stochastic matrix times a vector of returns.

The network receives the local features, keys, destination key vectors and terminal rewards. Exact keys make the addresses recoverable. It receives no transition indices, probabilities, intermediate targets or group membership during its forward pass. The two training scores average over different sets of nine of the ten starts. Their difference reveals a scaled difference between two individual returns. These releases provide no privacy guarantee.

The corrected loss weights squared half-difference by 145 and squared half-sum by one. Both methods see identical input and target tensors. Two additional controls take two singleton observations or complementary sets of five. The uniform arm only has one distinct observation. Evaluation scores all nodes. See [objective.py](objective.py) and [check.py](check.py).

| Architecture | Parameters | Ordinary | Corrected | Two singletons |
|---|---:|---:|---:|---:|
| Generic shared Transformer | 20,977 | .35429 | .35534 | .36130 |
| Separate query and key inputs | 7,713 | .35327 | .02491 | .02071 |
| Same with aligned initialization | 7,713 | .37688 | .01900 | .02161 |
| Scalar reader | 1,313 | .33186 | .00418 | .00339 |

This table compares the same first ten seeds on 20 nodes and three steps. For the full 20 aligned seeds, ordinary, corrected, singletons and complementary halves scored .37520, .01937, .01958 and .01968. The all-node mean reward baseline scored .34857. The generic model failed even with individual targets. The strongest effects depend on how the model accesses the addresses. Architecture comparisons vary parameter count, inductive bias and sometimes learning rate.

The aligned block uses two learned query and key projections. Each query starts close to its matching key projection in one address slot. All weights remain trainable. Value projections, residuals, a feed-forward block and readout operate on a 32-dimensional vector. The scalar reader instead carries the predicted payoff and sends it directly through two attention heads. No pretrained transformer was evaluated.

## 2. Does more depth work?

In the original aligned comparison on 20 nodes, corrected MSE at 3, 6 and 12 steps was .01937, .12498 and .81284. The terminal mean scored .34857, .12969 and .02121. At twelve steps even clipping the corrected predictions to the legal range left .45938 MSE. A few conditions diverged severely. The uniform arm reached a maximum seed MSE above 170,000. All seeds remain in the files.

The matched follow-up uses new seeds, a ring and two fixed random functions on 24 nodes. Scalar feedback decodes a predicted return at each node and passes it back through the learned input embedding after each block. It uses the same 7,713 parameters as the vector recurrence, with additional readout and embedding operations. It never receives a correct intermediate value.

| Training → evaluation | 3 steps | 6 steps | 12 steps | Clipped at 12 |
|---|---:|---:|---:|---:|
| Vector → vector | .01874 | .14850 | 2.29397 | .71513 |
| Vector → scalar | .01969 | .08566 | .31685 | .29906 |
| Scalar → scalar | .00821 | .02083 | .10100 | .09796 |
| Scalar → vector | 1.61616 | 7.68468 | 1187.09940 | 1.18290 |
| Small scalar reader | .00578 | .00869 | .01454 | .01445 |
| Mean reward | .41346 | .25077 | .16310 | .16310 |

The 12-step reduction persists under clipping and has a median paired change of −1.47681. Scalar feedback still loses to the smaller reader. The reverse switch exposes the model to a state it never used in training. The task has an exact scalar recursion, so none of these comparisons establishes a general advantage for narrow states.

[closure.py](closure.py) retrains the 16 vector models and splits their actual rollout error into two transported terms. At step 12 their squared magnitudes average 3.84540 and .61828, with a cross term of −2.16970. They partly cancel. Changing the state at test time every three steps reduced MSE to .23233, still worse than training for scalar feedback. This diagnostic is exploratory. The step index in [closure.csv](closure.csv) counts backward updates from the terminal reward, while [state.csv](state.csv) uses instruction prefixes for shorter programs.

## 3. Recovering a fixed operator from a trained model

We queried each frozen model on 16 reward vectors per distinct instruction on fresh 16-node graphs. The coordinate method uses the ordinary basis. The signed method uses an orthogonal matrix with random row signs. Both project each decoded row onto the simplex before composing the estimated operators. These extra calls only make sense when the task is linear in rewards. They cost more than a direct rollout and can be reused across reward vectors.

| Method | Mean 12-step MSE |
|---|---:|
| Native vector recurrence | 1.37157 |
| Decode and re-encode after each step | .34353 |
| Mean reward | .17893 |
| Signed, before projection | .08242 |
| Projected coordinate basis | .02717 |
| Projected signed basis | .01918 |
| Centered coordinates, 32 probes | .01309 |
| Signed, at most two entries per row | .00464 |
| Explicit matching and linear regression | .00175 |

The last two rows are post-hoc structured controls. The regression knows how to match addresses and learns two coefficients from one training batch of grouped labels. Adding the teacher's tanh feature reproduces the generator to numerical precision. The experiment diagnoses a learned operator on a solvable task. It provides no performance argument for replacing a direct solver with neural inference.

## 4. Pronunciation transfer

The stress experiment uses observed CMUdict annotations, with artificial grouping. A shared encoder block runs twice on stress-stripped phone sequences. The training corpus contains 9,976 spellings and the test set 2,553, with no identical stripped sequence crossing partitions. We fix two three-vowel means per four-vowel word. Accuracy counts the 2,499 test words with exactly one primary stress. MSE includes all test words.

| Supervision | Per-vowel MSE | Top stress accuracy |
|---|---:|---:|
| Full-word mean | .19034 | 26.92% |
| Ordinary group loss | .07374 | 81.40% |
| Corrected group loss | .07132 | 83.29% |
| Two individual labels | .07033 | 83.91% |
| Group loss with within-word softmax | .06578 | 84.21% |
| All individual labels | .06113 | 86.08% |

Position frequencies from the individual training labels give .16853 MSE. The softmax imposes a known total of one. Where this assumption holds, a three-vowel sum determines the omitted label. It is a strong prior. Weighting the difference alone gives modest gains, and the total-count MSE increases from .04215 to .07820.

## Evidence and reproduction

The three pilot CSVs contain checkpoints from 18 exploratory fits. Program, pronunciation and feedback experiments contain 190, 72 and 48 new fits respectively. The probe analysis reuses checkpoints. The 16 diagnostic replays add no independent seeds. No model selection on the reported checkpoints. Data archives and local weights are excluded.

Use Linux with Python 3.12.16. The runs used PyTorch 2.10.0 CPU, one thread per process and up to seven workers. Run from a clean checkout. Training overwrites matching outputs. The first block checks the results without downloading datasets.

~~~sh
cd experiments/014_recurrent
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r ../012_observability/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python check.py
python test_identities.py
python analyze.py
python closure.py
python figure.py
~~~

To repeat training in this directory, keep the thread settings above. The stress script reads the wheel as a data archive after verifying its SHA-256 through the parser in study 013.

~~~sh
python pilot.py
python pilot2.py
python pilot3.py
for model in aligned loop split reader; do python confirm.py "$model"; done
python audit.py
python probe.py
python controls.py
python -m pip download --no-deps --dest data cmudict==1.1.3
python stress.py
python state.py
python closure.py --train
python analyze.py
python figure.py
~~~

The default cache directory stores 190 program checkpoints and can be set via VEIL_CACHE. The optional audit reconstructs all 40 primary scores by multiplying the true transition matrices independently. Maximum discrepancy in the reference run was below 4.3 × 10⁻⁸. Floating-point differences across builds can change trained models and long-run tails. All four design documents and all reported seeds are retained, including failures. The experiments and technical notes were developed with substantial AI assistance in design, mathematics, code, analysis and writing.
