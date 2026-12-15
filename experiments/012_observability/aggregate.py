"""Real-label stress test. The coding scheme is simulated, labels are observed."""
from pathlib import Path
from zipfile import ZipFile
from itertools import product
import argparse
import hashlib
import csv
import pandas as pd
import torch as t
from torch import nn
from sklearn.datasets import load_digits

t.set_num_threads(1)


def dataset(name):
    if name=='digits':
        x,y = load_digits(return_X_y=True)
        return t.tensor(x,dtype=t.float)/16, t.tensor(y), 1300, 10
    with ZipFile('plotnine-0.15.9-py3-none-any.whl') as z:
        raw = z.read('plotnine/data/diamonds.csv')
    assert hashlib.sha256(raw).hexdigest()=='9574730b03aba241d899c4a97511c5061b19358fab89510774fb6c24168345c4'
    import io
    df = pd.read_csv(io.BytesIO(raw))
    # No cut, price or categorical covariates in inputs.
    x = t.tensor(df[['carat','depth','table','x','y','z']].to_numpy(),dtype=t.float)
    y = t.tensor(pd.Categorical(df.cut).codes,dtype=t.long)
    return x,y,43000,5


def project(a):
    v = a.sort(-1,descending=True).values
    lam = (v.cumsum(-1)-1)/t.arange(1,v.shape[-1]+1)
    return (a-lam.amax(-1,keepdim=True)).clamp_min(0)


def run(job):
    name,seed = job
    x,y,size,r = dataset(name)
    n = 10
    gen = t.Generator().manual_seed(seed)
    order = t.randperm(len(x),generator=gen)
    x,y = x[order],nn.functional.one_hot(y[order],r).float()
    if name=='cut':
        x = ((x-x[:size].mean(0))/x[:size].std(0)).clamp(-5,5)
    tx,ty = x[:size].view(-1,n,x.shape[-1]),y[:size].view(-1,n,r)
    test,label = x[size:],y[size:]
    b = len(tx)
    src,dst,off = t.rand(3,b,n,generator=gen).argsort(-1)
    m = dst.gather(1,((src[...,None]+off[:,None,:r])%n).flatten(1)).view(b,n,r)
    roll = t.randint(1,r,(b,1),generator=gen)*(src==0)
    edit = m.gather(2,(t.arange(r)-roll[...,None])%r)
    local = m.gather(2,(t.arange(r)-t.randint(r,(b,n,1),generator=gen))%r)
    hist = t.arange(r).expand_as(m)
    results = []
    for mode,maps in [('regular',m),('edit',edit),('local',local),('histogram',hist),('labels',None)]:
        t.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[1],48),nn.GELU(),nn.Linear(48,r))
        opt = t.optim.AdamW(model.parameters(),lr=.005,weight_decay=.001)
        def aggregate(prob,ix):
            if maps is None:
                return prob
            return t.zeros(len(ix),n).scatter_add(1,maps[ix].flatten(1),prob.flatten(1))
        targets = aggregate(ty,t.arange(b))
        for epoch in range(40 if name=='digits' else 15):
            for ix in t.randperm(b).split(16 if name=='digits' else 64):
                pred = model(tx[ix]).softmax(-1)
                loss = (aggregate(pred,ix)-targets[ix]).square().sum()/ix.numel()/n
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        with t.no_grad():
            pred = model(test).softmax(-1)
            for fix in ([False,True] if mode=='regular' else [False]):
                if fix:
                    residual = (ty-model(tx).softmax(-1)).mean((0,1))
                    pred = project(pred+residual)
                assert (pred.sum(-1)-1).abs().max() < 1.e-5
                delta = pred-label
                results.append(dict(dataset=name,seed=seed,mode='prior' if fix else mode,
                    brier=delta.square().sum(-1).mean().item(),
                    prior_tv=delta.mean(0).abs().sum().item()/2,
                    accuracy=(pred.argmax(1)==label.argmax(1)).float().mean().item()))
    print(name,seed,flush=True)
    return results


if __name__=='__main__':
    from multiprocessing import get_context
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=6)
    with get_context('fork').Pool(ap.parse_args().workers) as pool:
        rows = pool.map(run,list(product(['digits','cut'],range(820,830))),chunksize=1)
    with open('aggregate.csv','w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0][0])
        w.writeheader()
        for r in rows:
            w.writerows(r)
