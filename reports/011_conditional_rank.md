# 011 — Conditional transport: rank, uncertainty and recurrent generalization

2026-12-08. Executed 80 new training runs (PyTorch 2.10.0+cpu, one thread per process). Continuation of [010](../experiments/010_conditional_transport/README.md). Exploratory diagnostic, not a full recurrent transformer or an established novel architecture. No separate Astra session.

## Question and mathematical result

A recurrent state p(x) and conditional operation distribution G(x,r|u) produce an output by pushing the joint mass p(x)G(x,r|u) through the supplied transition map M(x,r). A global operation distribution q(r|p,u) instead forms the product p(x)q(r|p,u). Even an oracle giving the exact operation marginal generally cannot reconstruct the lost dependence.

Counterexample: p(A)=p(B)=1/2. Operations F,G map (A,F),(B,G) to Y0 and (A,G),(B,F) to Y1. Correct routing picks F at A and G at B, yielding all mass on Y0. Every global gate gives Y0 mass 1/2, so output TV error is 1/2, irrespective of parameter count or temperature.

Candidate: G = A E with row-stochastic A(x,k|u) and E(k,r|u), K components. This is a nonnegative mixture factorization, not a new mathematical construction. For four balanced source groups and fixed instruction, teacher rows are .8 I + .2 S (S a cyclic permutation). This matrix is invertible by strict diagonal dominance and has ordinary rank four, so exact representation requires K>=4. With two groups the two distinct teacher rows are independent and K=2 suffices. More strongly, for four equally weighted groups and K=2, average student probability on the correct main relation is at most K/4=.5: each group's probability is at most the maximum over components, and the sum of columnwise maxima of E is at most K. The event 'main relation is correct for its group' has teacher probability .8, giving joint TV >= .3. This bound is on the joint state-operation distribution, not the pushed-forward output (errors may cancel). It assumes equal group mass and fixed instruction.

For exact transport T and approximate transport T_hat, the triangle inequality plus Markov-kernel TV contraction gives TV(p T, q T_hat) <= TV(p,q) + sum_x q(x) TV(T(x,:),T_hat(x,:)). This clarifies why one-step routing fidelity matters to rollouts; the bound can be loose and gives no general guarantee of error growth.

## Protocol

Each graph has independent four-dimensional Gaussian features per node. Hidden group = argmax of the first G=2 or 4 coordinates. At each step, instruction u in {0,1,2,3}; the true main relation is (group+u) mod 4, with probabilities .8 on the main relation and .2 on the next cyclic relation. Teacher propagates the complete probability distribution. Initial mass has support 4 in training; test support 4,8 or all 32 nodes. Four independent random successor maps supplied as input. The model never receives group labels, true gate labels or intermediate-state supervision; it receives explicit node features, maps, initial probability vector, instructions and final target distribution. No learned representation of the probability vector itself.

400 AdamW updates, learning rate .004, batch 48, training nodes 16, depth cycles 1–4, fresh unrestricted random graphs at every batch. Model seeds 0–4, paired training seeds 1700+seed and paired evaluation seeds 9011+seed. 512 fresh graphs per seed per evaluation condition: 16 unrestricted/support4, 32 unrestricted/support8, 32 permutations/support8 and 32 permutations/support32. Eval depths 1,4,16,32. All models use final-distribution cross entropy and the same training budget in optimizer updates (not matched FLOPs).

Eight trained modes, two group counts, five seeds per cell:
- Global: weighted mean and second moments of node features + instruction, 48-hidden GELU MLP, shared operation gate (820 parameters).
- Full: node-conditioned 48-hidden GELU MLP, one gate per node (628).
- Matched and wide: full MLP hidden 60 and 84 (784 and 1096).
- Interaction: node features, one-hot instruction and their outer-product features, 28-hidden GELU MLP (816).
- Rank2/Rank4: 32-hidden GELU assignment MLP per node, 32-hidden instruction-conditioned component MLP, separate softmaxes and product (778/1108).
- Equivariant: state-only 64-hidden GELU MLP, then cyclically shift relation probabilities according to the supplied instruction (580). This explicitly uses the teacher's symmetry, not a learned discovery of that symmetry.

Oracle pooled: correct relation marginal for its own current state, broadcast to all nodes; not a globally optimized output oracle. Uniform is an additional no-learning control. Exact conditional teacher has zero error by construction. The initial oracle implementation squared small mass-normalization errors on each step, causing NaNs at long horizons; recomputed oracle with normalization before and after each step. Learned model metrics are unchanged. No oracle NaNs are reported below.

## Main result

Mean total variation distance, lower better. Five model seeds per trained cell. Depth 32 on held-out 32-node maps with initial support 8.

| Mode | Params | G=2 unrestricted | G=2 permutation | G=4 unrestricted | G=4 permutation |
|---|---:|---:|---:|---:|---:|
| Global | 820 | .3518 | .3399 | .4239 | .4152 |
| Oracle pooled | — | .3472 | .3399 | .4199 | .4152 |
| Uniform | — | .4961 | .3399 | .4957 | .4152 |
| Full | 628 | .1161 | .1130 | .2584 | .2511 |
| Matched | 784 | .1157 | .1128 | .2570 | .2499 |
| Wide | 1096 | .1130 | .1103 | .2565 | .2493 |
| Interaction | 816 | .1045 | .1018 | .2247 | .2199 |
| Equivariant | 580 | .0908 | .0896 | .1764 | .1738 |
| Rank2 | 778 | .0431 | .0441 | .3683 | .3612 |
| Rank4 | 1108 | .0442 | .0453 | .1352 | .1342 |

Permutation/support8 trajectory (depth 1 / 4 / 16 / 32):

| Mode | G=2 | G=4 |
|---|---|---|
| Oracle pooled | .2955 / .3975 / .3420 / .3399 | .4122 / .4634 / .4143 / .4152 |
| Wide | .0652 / .1226 / .1119 / .1103 | .1998 / .2814 / .2504 / .2493 |
| Interaction | .0596 / .1124 / .1033 / .1018 | .1623 / .2445 / .2206 / .2199 |
| Equivariant | .0493 / .0977 / .0907 / .0896 | .1159 / .1888 / .1734 / .1738 |
| Rank2 | .0176 / .0430 / .0444 / .0441 | .3502 / .4088 / .3603 / .3612 |
| Rank4 | .0181 / .0443 / .0456 / .0453 | .0815 / .1415 / .1342 / .1342 |

Rank2 G=2 per-seed depth32 permutation TV: .0451,.0441,.0409,.0441,.0464. Rank4 G=4: .0957,.2834,.0956,.0958,.1002 (one poor seed). Equivariant G=4: .1781,.1700,.1743,.1784,.1682. Rank2 wins all five paired seeds against equivariant for G=2; rank4 wins four of five for G=4. G=2 rank2 reduction vs equivariant ~51%, G=4 rank4 ~23%; only descriptive paired results, no significance claim. Full-support permutation test at depth32: G=2 rank2 .0441 vs equivariant .0903; G=4 rank4 .1330 vs equivariant .1735. All support conditions are synthetic.

## Interpretation / decision

- Keep conditional factorization as a promising testbed, not a final architecture. It beats the examined MLP controls including near-parameter-matched and interaction-feature variants. It also beats the smaller symmetry-aware MLP on average.
- The rank restriction is meaningful: rank2 succeeds when two gate patterns are sufficient and degrades when four are needed. Rank4 does not compress the four-relation matrix; no evidence of computational or memory savings. The mechanism still enumerates every explicit source state. Rank2 and rank4 have different parameter counts; compare across teacher group counts and use matched MLP controls, not a pure rank ablation.
- Strong caveat: factorization gives the student a task-matched mixture inductive bias. Baselines receive the same data and steps, but different compute and optimization properties. All models use supplied transition maps and explicit distribution state. Five seeds, one optimizer schedule, exploratory post-hoc controls, no independent replication or larger-scale/learned-latent evidence.
- Uniform baseline matching pooled routing at late permutation depths is evidence that pooling forgets structure in this setup, not general proof that recurrent transformers converge to uniform. Teacher distributions stay nonuniform on the tested graphs.
- Next gate: evaluate a continuous learned latent representation with input-dependent relation rank, compare ordinary attention, mixtures of product distributions, and a symmetry-aware factorized baseline; measure actual FLOPs/memory and long-training convergence. Design before running, use fresh task families/seed sets. Do not claim generality until the result survives those controls.
- Related: [Neural algorithmic reasoning](https://pmc.ncbi.nlm.nih.gov/articles/PMC8276006/), [Recursive Algorithmic Reasoning](https://proceedings.mlr.press/v231/jurss24a.html), [low-rank MoE routing](https://arxiv.org/abs/2601.21349). Conditional mixtures and marginalization are established; this investigation is not a priority claim or complete novelty review.

<details>
<summary>Reproduction code (single-file consolidation of the executed pilot and controls)</summary>

Install PyTorch 2.10.0 CPU and run the following as a Python file. All training and model definitions are retained; separate executed drivers are consolidated here, and the oracle normalization fix is applied inline. The consolidated driver itself was not rerun in full. It prints per-seed TV at depths 1,4,16,32 for all four eval regimes.

```python
import torch
from torch import nn
import torch.nn.functional as F
torch.set_num_threads(1)
R=D=4; B=48; STEPS=400; DEPTHS=(1,4,16,32)
def advance(p,g,m):
    return torch.zeros_like(p).scatter_add(1,m.flatten(1),(p[:,:,None]*g).flatten(1))
def batch(gen,b,n,t,groups,kind='random',support=4):
    x=torch.randn(b,n,D,generator=gen); group=x[:,:,:groups].argmax(-1)
    p=torch.zeros(b,n); ix=torch.rand(b,n,generator=gen).argsort(-1)[:,:min(support,n)]
    w=torch.rand(b,ix.shape[1],generator=gen)+.2
    p.scatter_(1,ix,w/w.sum(-1,keepdim=True))
    m=torch.rand(b,n,R,generator=gen).argsort(1) if kind=='perm' else torch.randint(n,(b,n,R),generator=gen)
    u=torch.randint(R,(b,t),generator=gen); y=p; ys=[]; gates=[]
    for j in range(t):
        r=(group+u[:,j,None])%R
        g=.8*F.one_hot(r,R).float()+.2*F.one_hot((r+1)%R,R).float()
        y=advance(y,g,m); ys.append(y); gates.append(g)
    return x,p,m,u,torch.stack(ys,1),torch.stack(gates,1)
def mlp(d,h,o):
    return nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,o))
class Core(nn.Module):
    def __init__(self,mode):
        super().__init__(); self.mode=mode
        if mode=='global': self.net=mlp(2*D+R,48,R)
        elif mode in ('full','matched','wide'):
            self.net=mlp(D+R,{'full':48,'matched':60,'wide':84}[mode],R)
        elif mode=='interaction': self.net=mlp(D+R+D*R,28,R)
        elif mode=='equivariant': self.net=mlp(D,64,R)
        else:
            self.k=int(mode[4:]); self.assign=mlp(D+R,32,self.k)
            self.experts=mlp(R,32,self.k*R)
    def forward(self,x,p,m,u):
        out=[]
        if self.mode=='equivariant': g0=self.net(x).softmax(-1)
        for j in range(u.shape[1]):
            ins=F.one_hot(u[:,j],R).float()
            if self.mode=='global':
                mu=(p[:,:,None]*x).sum(1); m2=(p[:,:,None]*x.square()).sum(1)
                g=self.net(torch.cat((mu,m2,ins),-1)).softmax(-1)[:,None,:].expand(-1,x.shape[1],-1)
            elif self.mode=='equivariant':
                idx=(torch.arange(R)[None,None,:]-u[:,j,None,None])%R
                g=g0.gather(-1,idx.expand(-1,x.shape[1],-1))
            else:
                i=ins[:,None,:].expand(-1,x.shape[1],-1)
                z=torch.cat((x,i),-1)
                if self.mode=='interaction':
                    z=torch.cat((z,(x[:,:,:,None]*i[:,:,None,:]).flatten(2)),-1)
                if self.mode.startswith('rank'):
                    a=self.assign(z).softmax(-1)
                    e=self.experts(ins).reshape(-1,self.k,R).softmax(-1)
                    g=a@e
                else: g=self.net(z).softmax(-1)
            p=advance(p,g,m); out.append(p)
        return torch.stack(out,1)
def tv(z,y):
    v=((z-y).abs().sum(-1)*.5).mean(0)
    return [float(v[d-1]) for d in DEPTHS]
def run(groups,mode,seed):
    torch.manual_seed(seed); model=Core(mode)
    gen=torch.Generator().manual_seed(1700+seed)
    opt=torch.optim.AdamW(model.parameters(),lr=.004)
    for j in range(STEPS):
        x,p,m,u,y,_=batch(gen,B,16,1+j%4,groups)
        z=model(x,p,m,u)
        loss=-(y[:,-1]*z[:,-1].clamp_min(1e-8).log()).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); out={}
    with torch.no_grad():
        for n,kind,sup in [(16,'random',4),(32,'random',8),(32,'perm',8),(32,'perm',32)]:
            x,p,m,u,y,gates=batch(torch.Generator().manual_seed(9011+seed),512,n,32,groups,kind,sup)
            q=p; qs=[]
            for t in range(32):
                q=q/q.sum(-1,keepdim=True)
                g=(q[:,:,None]*gates[:,t]).sum(1)[:,None,:].expand(-1,n,-1)
                q=advance(q,g,m); q=q/q.sum(-1,keepdim=True); qs.append(q)
            out[(n,kind,sup)]=(tv(model(x,p,m,u),y),tv(torch.stack(qs,1),y),tv(torch.ones_like(y)/n,y))
    return sum(v.numel() for v in model.parameters()),out
if __name__=='__main__':
    for groups in (2,4):
        for mode in ('global','rank2','rank4','full','matched','wide','interaction','equivariant'):
            for seed in range(5):
                print(groups,mode,seed,run(groups,mode,seed),flush=True)
```
</details>
