"""Combine checkpoints, verify complete seed sets, and print paired comparisons."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from study import jobs
from followup import tasks


def combine(folder,expected,name):
    paths = sorted(Path(folder).glob('*.csv'))
    if paths:
        df = pd.concat([pd.read_csv(p) for p in paths],ignore_index=True)
        df.to_csv(name,index=False,float_format='%.9g')
    df = pd.read_csv(name)
    keys = ['model','policy','depth']+(['h','groups'] if folder=='fresh' else [])+['seed','step']
    assert not df.duplicated(keys).any()
    assert set(map(tuple,df[keys].values))==expected
    for c in df.columns:
        if c in keys:
            continue
        v = df[c]
        if c in ['common','gate','contrast']:
            v = v[df.model!='vector']
        assert np.isfinite(v).all() and v.min()>=0
        if '_d' in c or c in ('gate','transfer','regular'):
            assert v.max()<=1
    return df


def pair(df,key,a,b,col):
    wide = df.pivot(index='seed',columns=key,values=col)
    d = wide[a]-wide[b]
    assert d.count()==10
    ci = d.sem()*t.ppf(.975,9)
    print(f'{col} {a} {wide[a].mean():.6f} - {b} {wide[b].mean():.6f} = '
          f'{d.mean():.6f} [{d.mean()-ci:.6f}, {d.mean()+ci:.6f}] wins {(d<0).sum()}')


if __name__=='__main__':
    main = combine('runs',{(*j,s) for suite in ['main','controls','depth','models','vector']
                           for j in jobs(suite) for s in [300,1200]},'study.csv')
    fresh = combine('fresh',{(*j[:-1],s) for j in tasks() for s in [300,1200,j[-1]]},'followup.csv')
    print('Training seconds (initial study only)',main.query('step==1200').seconds.sum())
    print(main.query('step==1200').groupby(['model','depth','policy'])[
        ['params','seconds','gate','common','contrast','regular20_d1','iid4_d16']].mean().round(5).to_string())
    for d in [0,1,4]:
        print('mixture depth',d)
        subset = main.query('model=="mix5" and depth==@d and step==1200')
        for col in ['gate','iid4_d16']:
            pair(subset,'policy','local','regular',col)
    print(fresh.query('step==1200').groupby(['model','depth','h','groups','policy'])[
        ['gate','common','contrast','regular','transfer']].mean().round(6).to_string())
    for d in [1,2]:
        print('direct depth',d)
        subset = fresh.query('model=="direct" and depth==@d and step==1200 and h==.55')
        for col in ['gate','regular','transfer','common']:
            pair(subset,'policy','edit','regular',col)
            pair(subset,'policy','edit-sample','regular-sample',col)
    print(fresh.query('model!="direct"').groupby(['model','groups','step'])[
        ['gate','transfer']].mean().to_string())
    df = pd.read_csv('aggregate.csv')
    assert len(df)==120 and not df.duplicated(['dataset','mode','seed']).any()
    assert df[['brier','prior_tv','accuracy']].notna().all().all()
    print(df.groupby(['dataset','mode']).mean().round(6))
    for dataset in ['digits','cut']:
        for m in ['edit','local','prior','histogram']:
            pair(df[df.dataset==dataset],'mode',m,'regular','brier')
