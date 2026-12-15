"""Post-hoc support sensitivity. Refit every grid model, first replicate original metrics."""
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import pandas as pd
import numpy as np
import torch as t
import torch.nn.functional as F
import grid
from grid import graph,SEEDS,ARMS,ad,SPIKE

original_eval=grid.evaluate


@t.no_grad()
def additional(net,seed):
    results=original_eval(net,seed)
    for wrap in (True,False):
        rng=t.Generator().manual_seed(seed+92000)
        m=graph(wrap)
        scores=[]
        for _ in range(6):
            b=32
            x=t.randn(b,25,8,generator=rng)
            keys=F.normalize(t.randn(b,25,16,generator=rng),dim=-1)
            u=t.randint(4,(12,b),generator=rng)
            rank=t.rand(b,25,generator=rng).argsort(1)
            codes=keys[:,m]@ad.BASIS+.025*t.randn(12,b,25,4,16,generator=rng)
            g=.45*SPIKE[u][:,:,None,:]+.50*(2*x[...,:4]).softmax(-1)+.05/4
            one=[]
            for support in [1,3,25]:
                p=(rank<support).float()/support
                y=p
                for gate in g:
                    y=t.zeros_like(p).scatter_add(1,m.view(1,-1).expand(b,-1),(y[...,None]*gate).flatten(1))
                pred,_=net(x,u,keys,codes,p)
                one.append(float((pred-y).abs().sum(-1).mean()/2))
            scores.append(one)
        for k,v in zip([1,3,25],np.mean(scores,axis=0)):
            results[('wrap' if wrap else 'clip')+str(k)]=v
    return results


if __name__=='__main__':
    grid.evaluate=additional
    with get_context('fork').Pool(7) as pool:
        results=pool.map(grid.run,product(SEEDS,ARMS),chunksize=1)
    df=pd.DataFrame(results)
    old=pd.read_csv('grid.csv')
    assert (df.policy==old.policy).all() and (df.seed==old.seed).all()
    delta=np.max(np.abs(df[old.columns[2:]].values-old.iloc[:,2:].values),axis=1)
    print('replay maximum',delta.max())
    assert delta.max()<1.e-7
    cols=['seed','policy']+[col for col in df if col not in old.columns]
    df[cols].assign(replay_diff=delta).to_csv('support.csv',index=False,float_format='%.12g')
    print(df[cols].groupby('policy').mean().round(6))
