# Study 013 | Fixed dynamics and observed trajectories

Prospective protocol after study 012. The fixed-map analysis motivated this test. No training results for study 013 were inspected before this file was committed.

## Question

Can an endpoint reveal the rule for an unknown transition when the graph is fixed? Compare adding depth with removing an ambiguity in the grouping of sources. A pair of sources releases only its combined destination counts. A cycle on an even number of states hides the alternating contrast. Disjoint triangles have no such ambiguity. Two lags can resolve it only when the dynamics carry that contrast into an observed direction.

## Observations

Use pitch classes from the first notated part of Bach MusicXML files in music21 (12 states), first pronunciations of words in CMUdict collapsed to six phone categories, and hourly temperatures in Seattle and San Francisco from vega_datasets binned by training sextiles (six states). Split music by transposition-normalized sequence identity and pronunciations by word using fixed hashes with approximately one fifth held out. Use the last fifth of each hourly series for testing. No windows across sequences, split boundaries or time gaps. Observed windows provide actual lag-one and lag-two endpoints. No Markov assumption is imposed on these labels.

From each training source sample the same number of length-three windows without replacement, limited by the rarest source. Across methods reuse exactly the same windows and expose one destination per window except for the explicitly labelled oracle diagnostics. Order the states randomly for each of 32 paired designs (seeds 1300 through 1331). Train a shared unknown stochastic matrix by row softmax with zero initial logits and Adam, learning rate 0.08, 1500 full-batch updates, minimizing equally weighted mean square error on normalized group endpoints. Each source occurs in two pairs with equal allocation. Compare:

- Even cycle at lag one (reference).
- Same cycle with half the windows assigned lag one and half lag two, fitting P and P squared.
- Disjoint triangles at lag one.
- Controls: triangles at mixed lags, a new cycle for the second half at lag one, shuffled pairs of distinct sources, and unpooled lag-one frequencies. Include a model fitted to lag two alone as an aliasing control.

Primary outcome is per-event Brier loss on all held-out individual one-step transitions, equally weighting the four datasets after averaging within each. Primary comparisons are triangles minus cycle and mixed-lag cycle minus cycle. For each improvement require the upper endpoint of a two-sided 97.5% paired Student interval over 32 random designs below zero. Report both regardless of outcome. These intervals capture design randomness conditional on the corpora. The two temperature series share a domain. No population inference across domains. Secondary evaluation includes observed lag-four outcomes, each dataset separately, and sensitivity to the first-order Markov assumption.

## Mechanism and scope

Check exact synthetic endpoint identifiability under controlled excitation and its absence, including the case where every depth fails. Derive the rank condition and compare it with realized errors. Record natural tests as tests of aggregate supervision with designed pooling. They do not imply that processing ordinary unpooled trajectories needs this intervention. Any supplementary simulations, tuned objectives or architecture tests are exploratory.
