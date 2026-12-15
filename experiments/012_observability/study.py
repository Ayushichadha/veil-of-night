"""Distributional endpoint supervision. Run from this directory, one CPU per worker."""
import argparse
import csv
import itertools
import os
import time
from pathlib import Path

import torch as t
from torch import nn
import torch.nn.functional as F
from sklearn.datasets import load_digits

t.set_num_threads(1)
R, H = 5, 48
S = t.arange(R)
X, Y = load_digits(return_X_y=True)
X, Y = t.tensor(X, dtype=t.float32) / 16, t.tensor(Y) % R
idx = t.randperm(len(Y), generator=t.Generator().manual_seed(907))
TRAIN, TEST = idx[:1300], idx[1300:]
SEEDS = list(range(120, 130))


def regular(b, n, gen):
    # Uniformly relabel both ends of a cyclic graph and sample distinct offsets.
    src, dst, off = t.rand(3, b, n, generator=gen).argsort(-1)
    return dst.gather(1, ((src[:, :, None] + off[:, None, :R]) % n).flatten(1)).view(b,n,R)


def shift(a, u):
    return a.gather(-1, ((S - u[..., None]) % R).expand_as(a))


def move(p, g, m):
    return t.zeros_like(p).scatter_add(1, m.flatten(1), (p[..., None]*g).flatten(1))


def sample(gen, split, b, n, depth, policy, support=None):
    # Always consume identical draws for all policies on a paired seed.
    ix = split[t.randint(len(split), (b,n), generator=gen)]
    x, y = X[ix], Y[ix]
    u = t.randint(R, (depth,b,1), generator=gen)
    z = t.rand(b,n,generator=gen).argsort(-1)
    k = support or (4 if policy == 'sparse' else n)
    p = (z < k).float()/k
    maps = regular(b*depth,n,gen).view(depth,b,n,R)
    rotations = t.randint(R,(b,n),generator=gen)
    iid = t.randint(n, (b,n,R), generator=gen)
    if policy == 'global':
        rotations = rotations[:,:1].expand(-1,n)
    if policy == 'one':
        rotations = rotations * (z == 0)
    if policy in ('local','global','one'):
        maps[-1] = shift(maps[-1], rotations)
    if policy == 'iid':
        maps[-1] = iid
    # Digit d selects d mod 5. Every batch includes variable realized row rank.
    base = .55 * (y[...,None] == S).float() + .4 * (S == 0).float() + .05/R
    target = p
    for j in range(depth):
        target = move(target, shift(base, u[j]), maps[j])
    return x, u, p, maps, target, base


class Router(nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        k = {'mix2':2, 'mix5':5}.get(mode,R)
        self.enc = nn.Sequential(nn.Linear(64,H),nn.GELU())
        if mode.startswith('mix'):
            self.bank = nn.Parameter(t.randn(k,R)*.2)
        if mode == 'attention':
            self.query = nn.Linear(H, 8)
            self.key = nn.Parameter(t.randn(R,8,R)*.3)
        else:
            self.head = nn.Linear(H,k)

    def forward(self, x, u, p, maps):
        h = self.enc(x)
        if self.mode == 'attention':
            q = self.query(h)
        else:
            base = self.head(h).softmax(-1)
            if self.mode.startswith('mix'):
                base = base @ self.bank.softmax(-1)
        for j in range(len(u)):
            if self.mode == 'attention':
                g = (q.bmm(self.key[u[j,:,0]])/8**.5).softmax(-1)
            else:
                g = shift(base,u[j])
                if self.mode == 'pooled':
                    weights = p / p.sum(1,keepdim=True)
                    g = (weights[...,None]*g).sum(1,keepdim=True).expand_as(g)
            if j == 0:
                first = g
            p = move(p,g,maps[j])
        return p, first


@t.no_grad()
def evaluate(net, seed):
    values = {}
    for kind,k in [('regular',20),('regular',4),('iid',4)]:
        gen = t.Generator().manual_seed(17000+seed)
        x,u,p,maps,_,base = sample(gen,TEST,256,20,16,'regular',k)
        if kind == 'iid':
            maps = t.randint(20, maps.shape, generator=gen)
        target = p
        for j in range(16):
            target = move(target,shift(base,u[j]),maps[j])
            if j+1 not in (1,4,16):
                continue
            out,first = net(x,u[:j+1],p,maps[:j+1])
            assert t.isfinite(out).all() and (out.sum(-1)-1).abs().max()<1.e-4
            values[f'{kind}{k}_d{j+1}'] = (out-target).abs().sum(-1).mean().item()/2
            if j == 0 and k == 20 and first is not None:
                diff = first-shift(base,u[0])
                avg = diff.mean(1,keepdim=True)
                values['gate'] = diff.abs().sum(-1).mean().item()/2
                values['common'] = avg.square().sum(-1).mean().item()
                values['contrast'] = (diff-avg).square().sum(-1).mean().item()
    return values


def run(mode, policy, depth, seed, steps, folder):
    t.manual_seed(seed)
    gen = t.Generator().manual_seed(5000+seed)
    if mode == 'vector':
        from vector import Vector
        model = Vector()
    else:
        model = Router(mode)
    opt = t.optim.AdamW(model.parameters(),lr=.006,weight_decay=.001)
    rows = []
    elapsed = 0.
    for step in range(1,steps+1):
        start = time.perf_counter()
        batch = sample(gen,TRAIN,32,10,depth or (step-1)%4+1,policy)
        pred,_ = model(*batch[:4])
        loss = (pred-batch[4]).square().sum(-1).mean()*10
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        elapsed += time.perf_counter()-start
        if step in {300,1200,steps}:
            vals = evaluate(model, seed)
            rows.append(dict(model=mode,policy=policy,depth=depth,seed=seed,step=step,
                             params=sum(a.numel() for a in model.parameters()),
                             seconds=round(elapsed,3),**vals))
    path = Path(folder)/f'{mode}-{policy}-{depth}-{seed}.csv'
    with path.open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    print(path,round(elapsed,2),round(rows[-1].get('gate',-1),4),flush=True)


def jobs(suite):
    pair = ['regular','local']
    if suite == 'main':
        return list(itertools.product(['mix5'],pair,[0],SEEDS))
    if suite == 'controls':
        return list(itertools.product(['mix5'],['one','global','sparse','iid'],[0],SEEDS))
    if suite == 'pooled':
        return list(itertools.product(['pooled'],pair,[0],SEEDS))
    if suite == 'models':
        return list(itertools.product(['direct','attention','pooled','mix2'],pair,[0],SEEDS))
    if suite == 'depth':
        return list(itertools.product(['mix5'],pair,[1,4],SEEDS))
    if suite == 'vector':
        return list(itertools.product(['vector'],pair,[0],SEEDS))
    raise ValueError(suite)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('suite',nargs='+')
    ap.add_argument('--steps',type=int,default=1200)
    ap.add_argument('--folder',default='runs')
    ap.add_argument('--workers',type=int,default=6)
    args = ap.parse_args()
    os.makedirs(args.folder,exist_ok=True)
    from multiprocessing import get_context
    todo = [(*job,args.steps,args.folder) for s in args.suite for job in jobs(s)]
    with get_context('fork').Pool(args.workers) as pool:
        pool.starmap(run,todo,chunksize=1)
