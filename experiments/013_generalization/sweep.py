"""Post-hoc sweep of training support at fixed inputs and update count."""
from itertools import product
from multiprocessing import get_context

import numpy as np
import pandas as pd
import torch as t

import grid
from support import additional


def training(gen,k):
    args,_,g,m=grid.ad.sample(gen,32,10,1,'ordinary')
    # The same ranking for each seed/update across k. All arms consume
    # identical random numbers, including the full-support control.
    rank=t.rand(32,10,generator=gen).argsort(1)
    p=(rank<k).float()/k
    target=t.zeros_like(p).scatter_add(1,m[0].flatten(1),(p[...,None]*g[0]).flatten(1))
    return (*args[:4],p),target


def summary(df):
    assert set(df.seed)==set(grid.SEEDS) and set(df.k)==set(range(1,11))
    assert len(df)==240 and not df.duplicated(['seed','k']).any()
    assert np.isfinite(df.values).all()
    # Reproduce the three-source arm from the earlier experiment.
    ref=df[df.k==3].set_index('seed').sort_index()
    for path in ('grid.csv','support.csv'):
        old=pd.read_csv(path).query('policy=="sparse"').set_index('seed').sort_index()
        cols=old.columns.difference(['policy','replay_diff'])
        delta=(ref[cols]-old[cols]).abs().max().max()
        print(path,'maximum difference',delta)
        assert delta<1.e-7
    tv=pd.DataFrame({'k':df.k,'q':(10-df.k)/(9*df.k)})
    for key in ['clean_tv','clean_gate','clean_top1','1','3','25']:
        sep='_' if 'clean' in key else ''
        tv[key]=(df['wrap'+sep+key]+df['clip'+sep+key])/2
    tv['seed']=df.seed
    paired=tv.pivot(index='seed',columns='k',values='clean_tv')
    for left,right in [(9,10),(2,9),(2,1),(2,3)]:
        print(left,'below',right,'in',int((paired[left]<paired[right]).sum()),'seeds')
    tv=tv.drop(columns='seed')
    tv['failures']=(tv.clean_top1==0).astype(int)
    print(tv.groupby('k').mean().drop(columns='failures').join(
          tv.groupby('k').failures.sum()).round(6).to_string())


if __name__=='__main__':
    import sys
    if '--train' in sys.argv:
        grid.training=training
        grid.evaluate=additional
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(grid.run,product(grid.SEEDS,range(1,11)),chunksize=1)
        df=pd.DataFrame(rows).rename(columns={'policy':'k'})
        summary(df)
        df.to_csv('sweep.csv',index=False,float_format='%.12g')
    else:
        summary(pd.read_csv('sweep.csv'))
