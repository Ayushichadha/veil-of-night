"""Recreate the three predeclared, separate comparisons and descriptive controls."""
import numpy as np
import pandas as pd
from scipy.stats import t


def contrast(w,a,b,margin=0):
    d=w[a]-w[b]
    half=t.ppf(.975,len(d)-1)*d.sem()
    print(f'{a} vs {b}: {w[a].mean():.8f} vs {w[b].mean():.8f}, '
          f'{d.mean():+.8f} [{d.mean()-half:+.8f}, {d.mean()+half:+.8f}], '
          f'{(d<0).sum()}/{len(d)} better, pass={d.mean()+half<margin}')
    wide=t.ppf(1-.05/8,len(d)-1)*d.sem()
    print(f'  98.75% sensitivity [{d.mean()-wide:+.8f}, {d.mean()+wide:+.8f}], '
          f'median paired change {d.median():+.8f}')
    return d


def load_programs():
    df=pd.concat([pd.read_csv(name+'.csv') for name in ('aligned','split','loop','reader')])
    keys=['seed','arm','graph','n','d','path','model']
    assert len(df)==190*28 and not df.duplicated(keys).any()
    assert np.isfinite(df.select_dtypes('number')).all().all()
    assert np.allclose(df.mean_sq+df.contrast,df.mse,rtol=2e-5,atol=1e-7)
    assert (df.clipped<=df.mse+1.e-6).all()
    assert set(df.path)=={'native','reset','sharpen','mean'}
    for model,g in df.groupby('model'):
        assert set(g.seed)==set(range(5100,5120 if model=='aligned' else 5110))
        assert set(g.arm)==({'raw','balanced','single','uniform','halves'} if
                            model=='aligned' else {'raw','balanced','single'})
        assert (g.groupby(['seed','arm']).size()==28).all()
    baseline=df.query('path=="mean"')
    assert baseline.groupby(['graph','n','d','seed']).mse.nunique().max()==1
    return df


def program():
    df=load_programs()
    pre=df.query('graph=="repeat" and n==20 and d==3 and path=="native"')
    w=pre.query('model=="aligned"').pivot(index='seed',columns='arm',values='mse')
    contrast(w,'balanced','raw',-.05)
    print('Depth 3, same first ten seeds')
    print(pre.query('seed<5110').groupby(['model','arm']).mse.mean().unstack())
    print('All seeds, repeated maps')
    print(df.query('path=="native" and graph=="repeat"').groupby(['model','arm','d']).mse.mean().unstack())
    print(df.query('arm=="balanced" and model=="aligned"').groupby(['graph','d','path']).mse.mean().unstack())
    print('Depth 12 tails')
    print(df.query('path=="native" and graph=="repeat" and d==12 and model=="aligned"')
          .groupby('arm').agg(median=('mse','median'),maximum=('mse','max'),
                             clipped=('clipped','mean'),out_of_range=('outside','mean')))


def probes():
    df=pd.read_csv('probe.csv')
    ctrl=pd.read_csv('controls.csv')
    for d,m in [(df,8),(ctrl,8)]:
        assert len(d)==20*2*m and not d.duplicated(['method','graph','seed']).any()
        assert set(d.seed)==set(range(5100,5120)) and d.mse.notna().all()
        assert (d.groupby(['graph','method']).size()==20).all()
    ref=ctrl.query('method=="signed"').merge(df,on=['seed','graph','method'])
    assert len(ref)==40 and (ref.mse_x-ref.mse_y).abs().max()<1e-6
    w=df.groupby(['seed','method']).mse.mean().unstack()
    contrast(w,'signed','coord')
    all_rows=pd.concat([df,ctrl.query('method!="signed"')])
    means=all_rows.groupby(['method','graph']).mse.mean().unstack()
    print(means.assign(average=means.mean(1)).sort_values('average').to_string())
    print(df.groupby('method').clipped.mean())


def stress():
    df=pd.read_csv('stress.csv')
    assert set(df.seed)==set(range(6400,6412)) and len(df)==72
    assert set(df.arm)=={'raw','balanced','single','uniform','all','softmax'}
    assert df[['mse','accuracy']].apply(lambda c:c.between(0,1).all()).all()
    assert df.prior_mse.nunique()==1
    w=df.pivot(index='seed',columns='arm',values='mse')
    contrast(w,'balanced','raw')
    print(df.groupby('arm')[['mse','accuracy','count_mse','prior_mse','prior_accuracy']].mean())


def state():
    df=pd.read_csv('state.csv')
    assert len(df)==768 and set(df.seed)==set(range(7600,7616))
    assert not df.duplicated(['seed','train','test','d','graph']).any()
    assert np.allclose(df.mean_sq+df.contrast,df.mse,rtol=2.e-5,atol=1.e-7)
    assert (df.query('test=="mean"').groupby(['seed','d','graph']).mse.nunique()==1).all()
    primary=df[(df.train==df.test)&(df.d==12)]
    w=primary.groupby(['seed','test']).mse.mean().unstack()
    contrast(w,'scalar','vector',-.05)
    print(df.groupby(['train','test','d']).mse.mean().unstack())
    print(df.query('d==12').groupby(['train','test','graph']).mse.mean().unstack())
    print(df.query('d==12').groupby(['train','test']).clipped.mean())


if __name__=='__main__':
    program()
    probes()
    stress()
    state()
