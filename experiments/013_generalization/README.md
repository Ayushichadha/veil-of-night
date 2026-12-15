# 013 | When does a longer observation help?

[Working paper](../../paper/veil.pdf) · [Earlier experiments](../012_observability/README.md) · [Fixed-system protocol](https://github.com/Ayushichadha/veil-of-night/blob/34bc3a3e60b7e2f50617f58f97973f3391f96ea7/experiments/013_generalization/protocol.md) · [Grid protocol](https://github.com/Ayushichadha/veil-of-night/blob/022fd9f0c14f1e58a55026b50f6e69d5032de99b/experiments/013_generalization/grid_protocol.md)

An endpoint can hide part of the rule that produced it. Study 012 assumed a known map. Here we learn to read addresses on changing maps and, separately, estimate an unknown fixed transition from grouped observations. Both protocols above were committed before their respective tests. Each specifies a different primary outcome.

## Learning to follow addresses

A neural reader sees noisy transformed destination keys. It learns with a gate using only terminal probabilities as targets. After training on ten nodes, it follows twelve instructions on unseen 5 × 5 grids. Each seed uses 192 trials per boundary condition. Total variation (TV) is half the absolute difference summed over destination probabilities. Lower is better.

| Training | Wrap | Clipped | Mean TV | New address code |
|---|---:|---:|---:|---:|
| One step, uniform | .1490 | .3946 | .2718 | .3091 |
| Two steps, uniform | .0718 | .1325 | .1022 | .3185 |
| One edited source | .0708 | .1301 | .1004 | .3178 |
| Mixed maps | .0573 | .1068 | .0820 | .3235 |
| Independent destinations | .0407 | .0707 | .0557 | .3366 |
| Three active sources | .0371 | .0620 | .0495 | .3431 |

The primary difference was −.16965 with a paired 95% interval of [−.19538, −.14392]. Two steps improved on one in 22 of 24 seeds. The upper limit passed the planned −.03 threshold. Equal optimizer updates allow twice as many transitions in the two-step arm. All failures are included. Each primary arm had two fits with zero first-step address accuracy. No arm handled a new uncalibrated code well.

The remaining arms use one step. On fresh tests starting from one, three or all 25 cells, training with three active sources had the lowest mean error among the original six arms. The post-hoc support checks reuse the seeds. They add no independent replications. The learned reader has a noisy representation of the true destination and its coordinate system is shared across training and testing except in the last column.

## Varying the number of active training sources

In a follow-up we trained with each possible number of active starts from 1 to 10. Within a seed, every update used identical features, keys, instructions, noise, maps and rankings across all ten choices. Even the uniform arm consumed the ranking draw, so its random stream differs from the original uniform control. The three-source fits reproduce the original results. Appendix G derives the worst-case signal for a given concentration of starting weights.

Starting from nine sources instead of all ten reduced TV from .26804 to .08115 in the matched sweep, improving every seed. Nine sources gave the lowest gate error, while two gave the lowest mean endpoint error (.04879). Two sources beat nine in 24 of 24 seeds and three in 16 of 24. These comparisons were chosen after inspecting results. They do not establish a universally optimal number of starts.

We then replaced one learned component at every step of the rollout, without updating any parameters. These are diagnostic comparisons that use teacher information. Each entry averages both boundaries across the same 24 seeds.

| Active training sources | Both learned | Exact addresses | Exact gate | Mean probability on correct address |
|---|---:|---:|---:|---:|
| 2 | .04879 | .02868 | .04004 | .97635 |
| 9 | .08115 | .02219 | .08147 | .94113 |
| 10 | .26804 | .38018 | .14575 | .75098 |

With exact addresses, the ordering between two and nine reversed in every seed. With the exact gate, two still won every time. Both arms had perfect first-step top-choice accuracy, yet they sent different amounts of probability to the correct destination. The mass column averages all source-operation pairs over all twelve steps. The ten-source result warns that fixing one component in isolation can increase error. The columns need not add up to the original error.

## Learning fixed dynamics from grouped observations

For each source we sampled windows with two observed successors. Each window reveals one destination to a group count. An even cycle of pair averages hides an alternating contrast. Triangles expose it. A second lag can help if the same transition describes both lags and carries the missing contrast into view. The rank test in Section 4 makes this precise.

| Design | Next-event Brier | Four-step Brier |
|---|---:|---:|
| Cycle | .51435 | .72353 |
| Cycle, half at lag two | .52249 | .71728 |
| Triangles | .51187 | .72181 |
| Shuffled pairs | .51153 | .72139 |
| Unpooled frequencies | .51075 | .72135 |

Scores average over four fixed datasets with equal weights. Each dataset uses the same sampled records across arms within a design. Lower is better. The two planned comparisons used paired 97.5% Student intervals over 32 designs.

- Triangles reduced next-event loss by .00248 [−.00330, −.00166] relative to the cycle, with 31 of 32 paired improvements. The shuffled control did slightly better on average.
- Mixing lags increased next-event loss by .00815 [+.00643, +.00986]. All four datasets worsened on average. Mean four-step loss improved by .00625, with Seattle the exception.
- Holding the first fit fixed in all observed directions and using lag two only to adjust the missing contrast gave .51631, close to .51632 for fitting only the first half. Simulated and extra-label controls are diagnostics. See Appendix F.

The 143,656 held-out next events include overlapping windows. The intervals quantify randomness in the observation design conditional on these datasets. They cannot establish generalization to new domains. The observations are real and the grouping is imposed for this experiment. Two of the four datasets are temperature series.

## Files and checks

- [sequences.py](sequences.py) extracts first-part Bach pitch classes, six pronunciation categories and two hourly temperature series. Appendix E documents the splits. The script checks SHA-256 digests before reading the downloaded wheels.
- [fixed.py](fixed.py) writes [fixed.csv](fixed.csv) with 1,024 estimates, including 128 empirical frequency controls. The four NPZ files store fitted transition matrices, arm and seed identifiers and held-out transition counts at lags 1, 2 and 4. No raw records or neural weights are included.
- [diagnose.py](diagnose.py) produces [diagnose.csv](diagnose.csv) with 896 rows, including the joint fit replay. Combining counts before division reproduces the main analysis. An early replay averaging normalized counts in a different order changed the final loss by up to 0.000016 after optimization. The corrected replay agrees within CSV rounding.
- [address.py](address.py) and [address.csv](address.csv) cover 120 exploratory fits for two architectures. Ten had zero address accuracy. [grid.py](grid.py) and [grid.csv](grid.csv) cover 144 fits under the grid protocol. [support.py](support.py) reruns those fits, verifies the original metrics and writes [support.csv](support.csv) for three fresh starting conditions.
- [sweep.py](sweep.py) and [sweep.csv](sweep.csv) cover 240 fits including the 24 replays. [plot_sweep.py](plot_sweep.py) produces Figure G1. [intervene.py](intervene.py) reproduces 72 selected fits and records the component replacements in [intervene.csv](intervene.csv).
- [check.py](check.py) checks the rank condition, stability bound, unknown reliability and sparse-start formulas. [analyze.py](analyze.py) recomputes 3,072 forecast scores directly from the saved matrices and counts, checks replays and reports paired intervals. [figures.py](figures.py) rebuilds Figure 2.

## Reproduce

Run from the repository root in a fresh Linux environment. The reference used Python 3.12.16 and PyTorch CPU. The first block checks the committed outputs without downloading data or retraining. The statistical checks only need NumPy, SciPy and pandas.

```sh
cd experiments/013_generalization
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r ../012_observability/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python check.py
python analyze.py
python sweep.py
python intervene.py
python figures.py
python plot_sweep.py
(cd ../../paper && pdflatex veil.tex && pdflatex veil.tex)
```

For full retraining, stay in this directory and use a clean copy because the scripts overwrite their outputs. The data archives are read directly without installation. Set VEIL_DATA to use an existing archive directory. Training uses Linux fork with up to seven workers. Floating-point differences across CPU builds may affect optimization.

```sh
python -m pip download --no-deps --dest data music21==10.5.2 cmudict==1.1.3 vega_datasets==0.9.0
python fixed.py
python diagnose.py
python address.py
python grid.py
python support.py
python sweep.py --train
python intervene.py --train
python analyze.py
python figures.py
python plot_sweep.py
```
