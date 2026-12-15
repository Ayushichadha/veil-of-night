# 012 | Identifying a routing rule from its endpoints

[Read the paper](../../paper/veil.pdf) · [Source](../../paper/veil.tex) · [Prior result](../../reports/011_conditional_rank.md)

## Result

When each operation permutes a uniform population, adding the same feasible change to every source's operation probabilities is invisible at one step. On fresh regular maps, diversity in the first transition makes this error visible at step two. A single edited source can reveal it even with only one step. Theorem 1 gives the full expected squared error at arbitrary depth. Proposition 2 characterizes a worst-case optimal single-source edit under stated restrictions.

| Locked Gaussian study, mean routing TV | Ordinary | Twice the panels | Edit one source | Two steps |
|---|---:|---:|---:|---:|
| Diverse | .3657 | .3663 | .0203 | .0241 |
| Constant | .3379 | .3376 | .0010 | .3377 |

Lower is better. Both diverse contrasts passed the [versioned protocol](https://github.com/Ayushichadha/veil-of-night/blob/c072464059d5503d3bb96c84dae5396139498234/experiments/012_observability/confirmation.md). This protocol was committed after exploration and before running the new task. Each comparison uses 20 paired training seeds. The 97.5% paired intervals for edit and two steps minus ordinary are [−.3501, −.3406] and [−.3466, −.3365]. These intervals quantify seed variation under one generator.

The original primary intervention failed. Changing every source at the last step gave a mixed-depth five-component model .1619 routing TV versus .1239 unchanged (difference +.0380, 95% interval [−.0478, +.1238]). One-step diagnostics prompted a separate follow-up. The one-edit effect on real-label Brier score was small and uncertain for digits and cut grades. Avoid interpreting synthetic transfer as a general model-quality gain. A fixed-map counterexample is in the paper and checks.

## Evidence and ordering

- [Initial plan](design.md) and [study.csv](study.csv) cover 200 trained models, two checkpoints each. Depth zero denotes cycling 1–4. “one” permits a zero offset. The pooled control failed mass conservation at long depth before normalization was added. All pooled seeds were rerun. The two-versus-five category comparison planned here ran in the exploratory follow-up.
- [Follow-up](followup.md) and [followup.csv](followup.csv) cover 250 models. The single edit always has nonzero offset here and in confirmation. Exact and sampled terminal supervision use the same squared loss. The repeated-map control reuses one map throughout the episode. The two-group variant folds the five digit groups modulo two. Extended mixture runs reach 3,600 updates.
- [Aggregate data](aggregate.csv) contain 100 fits and 20 additional evaluations using the training prior. Targets are experimental aggregates of observed labels. No raw image or table data are redistributed.
- [Confirmation](confirm.csv) includes all 160 models. In all, 710 fits across distinct conditions. Checkpoints and seeds are not independent datasets. Only the last study had its plan committed before execution.
- Gate and endpoint columns are total variation distances. Common is the squared norm of the panel-mean gate error. Contrast is mean squared deviation from that error. The vector control has no explicit gate. Missing gate fields there are intentional.
- Direct, attention, mixture and vector models learn embeddings. Most use an explicit probability state. The vector control uses learned messages on the supplied graphs. No trained transformer, discovered architecture or computational speedup is claimed.

## Reproduction

Use Linux and Python 3.12.16. Run from this directory in a fresh checkout. The first check only needs NumPy. The remaining scripts use PyTorch CPU and the training launchers use Linux fork. The reference run used one Torch thread per worker. Training requires no cloud account. The one data-only download below is needed only for retraining the aggregate experiment.

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python check.py
python analyze.py
python confirm.py --analyze
python profile_models.py
python figures.py
(cd ../../paper && pdflatex veil.tex && pdflatex veil.tex)
```

The release includes the CSV files. Analysis on a clean checkout checks the expected study and follow-up keys and prints paired statistics. With local runs/ or fresh/ folders it combines those raw checkpoints first. Do a complete rerun in a separate clean checkout because the commands below replace result tables.

```sh
python study.py main controls models depth vector --workers 6
python followup.py --workers 6
python -m pip download --no-deps plotnine==0.15.9
python aggregate.py --workers 6
python confirm.py
python analyze.py
python figures.py
```

The CPU profiler counts supported operators and cumulative positive allocations only. Wall-clock columns vary with load. Results can differ under other package builds. Figures require Matplotlib. Building the manuscript requires pdfLaTeX with standard packages. The working draft uses an article layout.

## Open questions

The strongest unresolved test is transfer to naturally occurring sequential observations with learned transitions. A second is how much of the result survives graph-dependent gates and fixed or partially randomized maps. The finite-class result does not establish sample complexity for trained neural routers. A broader literature and independent proof review are still needed before any novelty claim.
