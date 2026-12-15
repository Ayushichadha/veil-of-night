# Mathematical checks for study 014

## Two group means

Fix all inputs, predictions and labels before drawing groups. Write the error vector as $e=\mu\mathbf{1}+v$ where $\mathbf{1}^\top v=0$ and $V=\|v\|^2/n$. A uniform mean error $a$ on a size-$k$ subset obeys

$$
\mathbb E a^2=\mu^2+qV,\qquad q=\frac{n-k}{k(n-1)}.
$$

This follows by using inclusion probabilities $k/n$ and $k(k-1)/(n(n-1))$ in the squared sum. In particular, full pooling has no dependence on $V$. This calculation concerns errors in predicted node values. The randomness is in the sampling of starts. It requires no assumption on the network or maps beyond independence from this draw.

Choose two such groups with exactly $s$ members unique to each, by uniformly permuting a fixed pair. Require $1\le s\le\min(k,n-k)$. Write $a,b$ for the two mean errors and $m=(a+b)/2,\ h=(a-b)/2$. The vector of coefficients defining $h$ sums to zero and has squared norm $s/(2k^2)$. The average of its outer product under permutation is a multiple of the projection onto the zero-sum subspace. Taking the trace gives

$$
\mathbb E h^2=\frac{ns}{2k^2(n-1)}V,\qquad
\mathbb E(m^2+h^2)=\mu^2+qV.
$$

Consequently

$$
L=m^2+\beta h^2,\qquad
\beta=1+\frac{2k^2(n-1)}{ns}(1-q)
\quad\Longrightarrow\quad
\mathbb E L=\frac{\|e\|^2}{n}.
$$

Finite averaging commutes with differentiation wherever the predictor is differentiable. A finite sample can still favor a poor solution. In the word experiment, training revisits a fixed group pair, so the fitted predictor can depend on the grouping. The expected-loss statement is pointwise for predictors chosen independently of it.

**Conditioning.** Among symmetric homogeneous quadratic losses in the two residuals this correction is unique. Symmetry forbids the mixed term $mh$. Constant errors fix the coefficient of $m^2$ and any nonconstant error then fixes the coefficient of $h^2$. Independent centered release noise of variance $\sigma^2$ increases expected loss by $(1+\beta)\sigma^2/2$. More overlap amplifies that penalty for $k>1$. At fixed $n,k$, maximum feasible separation minimizes this particular penalty. This is a noise floor in the loss, not a bound on optimization or test risk. For the main program task $\beta=145$ and the penalty is $73\sigma^2$. We used exact labels.

**Check.** The code enumerates all 95 triples $(n,k,s)$ through ten nodes and averages over every admissible ordered pair at each triple. It compares both loss and gradient to full supervision on a fixed random residual vector per size. Mean supervision can disclose sensitive differences. No privacy protection is implied by using groups.

## What fails between steps?

Use the order of backward evaluation, starting with terminal reward $y_0=z$. The correct intermediate value is $y_j=P_j y_{j-1}$ for a row-stochastic operator $P_j$. Let $B_j$ be the learned block, $E$ the reward embedding and $D$ the scalar decoder. Initialize $H_0=Ez$ and propagate $H_j=B_j(H_{j-1})$. Define $r_0=z$ and $r_j=DH_j$ for $j\ge1$. The scalar feedback function is $g_j(r)=DB_j(Er)$. It can be evaluated on the predicted return even if it was never used in training.

$$
\begin{aligned}
a_j &= r_j-g_j(r_{j-1}),\\
b_j &= g_j(r_{j-1})-P_j r_{j-1},\\
r_j-y_j &= P_j(r_{j-1}-y_{j-1})+a_j+b_j .
\end{aligned}
$$

The first term $a_j$ measures the local change on replacing a hidden vector with the encoding of its own predicted scalar. The second compares scalar prediction to correct execution on that scalar. Both are evaluated along the original trajectory. With $A_0=B'_0=0$, let $A_j=P_jA_{j-1}+a_j$ and $B'_j=P_jB'_{j-1}+b_j$. Then exactly

$$
\|r_j-y_j\|^2=\|A_j\|^2+\|B'_j\|^2+2\langle A_j,B'_j\rangle .
$$

The cross term can be negative. Dividing either squared contribution by the total and calling it an explained fraction would be invalid. Resetting the hidden state changes subsequent inputs. The measured decomposition and the crossover intervention therefore answer different questions. In the closure file the teacher-input column additionally compares $g_j(y_{j-1})$ with $y_j$. At step 12 that error is .01291, compared with .08990 when the input is the model's own scalar. The first hidden discrepancy is identically zero by initialization.

## Recovering one stochastic operator

Let $P$ be a fixed stochastic matrix. For a square Hadamard matrix $H$ of order $n$, multiply each row by an independent random sign to obtain $Z$. Each column marginal is a vector of independent signs like the training rewards. The columns are mutually dependent. For a fixed learned function $f$ applied column by column let $F=f(Z)$ and $\hat P=FZ^\top/n$. Since $ZZ^\top=nI$,

$$
\|\hat P-P\|_F^2=\|F-PZ\|_F^2/n,\qquad
\mathbb E\|\hat P-P\|_F^2=\mathbb E_z\|f(z)-Pz\|^2.
$$

No linearity of the predictor is needed. The population identity is over signs at fixed input context. Euclidean projection of each decoded row onto the probability simplex cannot increase its distance to the true row. For a new independent sign reward, expected squared one-step error equals squared Frobenius error. A coordinate basis gives a different identity involving errors on one-hot rewards, which are outside training support.

If every projected operator is stochastic and terminal rewards have absolute value at most one, telescoping and the infinity norm contraction yield

$$
\|\hat P_1\cdots\hat P_d z-P_1\cdots P_d z\|_\infty
\le \min\left(2,\sum_{j=1}^d\max_i\|\hat P_j(i,:)-P_j(i,:)\|_1\right).
$$

This crude stability bound does not imply the signed method wins at twelve steps. The optional top-two restriction adds a sparsity prior and makes projection nonconvex, so the simplex argument no longer applies. With two repeated instructions on fixed maps there are two distinct operators. The main comparison uses 32 evaluated reward columns per graph in total plus matrix products. Extra controls with both signs use 64.

## Context for interpreting the tests

- [Fan et al., Looped Transformers for Length Generalization](https://arxiv.org/abs/2409.15647) study looped computation on algorithmic tasks. [Jung et al., What Makes Recurrence Generalize Across Lengths?](https://arxiv.org/abs/2611.29171) vary representations and recurrent capacity in state tracking. These results make it important to identify the representation used between steps.
- [Javanmard et al., Learning from Aggregate responses](https://proceedings.iclr.cc/paper_files/paper/2024/hash/06297213eca57fa6eadf8d87caa21b3c-Abstract-Conference.html) compare bag and instance objectives. [Busa-Fekete et al., Nearly Optimal Sample Complexity for Learning with Label Proportions](https://proceedings.mlr.press/v267/busa-fekete25a.html) study square-loss learning and variance reduction. [Agarwal et al., Aggregating Data for Optimal Learning](https://proceedings.mlr.press/v286/agarwal25a) study how to partition examples into bags.
- Here the two releases overlap within one fixed program or word. The calculation uses finite-population sampling and an elementary quadratic identity. It makes no priority or sample-complexity claim. Neither the algebra nor these experiments establish that a scalar state is sufficient for general reasoning.
