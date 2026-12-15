import pandas as pd
import numpy as np
from scipy.stats import t

def contrast(w,a,b,primary,level=.975):
    d=w[a]-w[b]
    r=t.ppf((1+level)/2,len(d)-1)*d.sem()
    status=('pass' if d.mean()+r<0 else 'failed') if primary else 'exploratory'
    print(a,b,len(d),f'{d.mean():+.7f} [{d.mean()-r:+.7f}, {d.mean()+r:+.7f}]',int((d<0).sum()),status)

def fixed():
    df=pd.read_csv('fixed.csv')
    assert len(df)==1024 and not df.duplicated(['dataset','seed','arm']).any()
    assert set(df.seed)==set(range(1300,1332))
    print(df.groupby(['dataset','arm'])[['brier1','brier2','brier4','training_row_tv']].mean().round(6))
    for key in ['brier1','brier4']:
        w=df.pivot(index=['seed','dataset'],columns='arm',values=key)
        assert w.notna().all().all()
        print(key,'pooled over datasets')
        m=w.groupby(level='seed').mean()
        print(m.mean().round(6))
        for a in ['triangles','depth','shuffle','recouple']:
            contrast(m,a,'cycle',key=='brier1' and a in ('triangles','depth'))



def supplementary():
    a=pd.read_csv('address.csv')
    assert len(a)==120 and not a.duplicated(['seed','model','policy']).any()
    print(a.groupby(['model','policy'])[['ordinary_gate','ordinary_top1','iid8_tv',
                 'repeat8_tv','ring8_tv','noise8_tv']].mean().round(6).to_string())
    print('Zero top-1 fits',int((a.ordinary_top1==0).sum()))
    d=pd.read_csv('diagnose.csv')
    assert len(d)==896 and not d.duplicated(['dataset','seed','arm']).any()
    print(d.groupby('arm')[['train_tv','brier1','brier4','residual1','residual2']].mean())
    high=d.pivot(index=['seed','dataset'],columns='arm',values='residual1')
    assert np.allclose(high.protected,high.half)
    paired=d.query('arm=="joint"').merge(pd.read_csv('fixed.csv').query('arm=="depth"'),
                on=['seed','dataset'],validate='one_to_one')
    assert len(paired)==128
    for field in ['brier1','brier4']:
        assert (paired[field+'_x']-paired[field+'_y']).abs().max()<1.e-9
    grid=pd.read_csv('grid.csv')
    assert len(grid)==144 and not grid.duplicated(['policy','seed']).any()
    assert set(grid.seed)==set(range(2200,2224))
    assert set(grid.policy)=={'ordinary','two','edit','iid','mixed','sparse'}
    assert grid.notna().all().all()
    for c in ['clean','noise','changed']:
        for f in ['tv','top1','gate']:
            grid[c+'_'+f]=(grid['wrap_'+c+'_'+f]+grid['clip_'+c+'_'+f])/2
    print(grid.groupby('policy')[['wrap_clean_tv','clip_clean_tv','clean_tv','clean_top1',
          'clean_gate','noise_tv','changed_tv','changed_top1']].mean().round(6).to_string())
    w=grid.pivot(index='seed',columns='policy',values='clean_tv')
    diff=w.two-w.ordinary
    bound=t.ppf(.975,len(diff)-1)*diff.sem()
    print('Primary grid comparison',diff.mean(),diff.mean()-bound,diff.mean()+bound,
          (diff<0).sum(),'of 24 better. Pass?',diff.mean()+bound<-.03)
    print(grid.groupby('policy').clean_top1.agg(['min','median','max']))
    support=pd.read_csv('support.csv')
    assert support[['seed','policy']].equals(grid[['seed','policy']])
    assert support.notna().all().all() and support.replay_diff.max()<1.e-7
    print('Largest grid replay discrepancy',support.replay_diff.max())
    for size in ['1','3','25']:
        support[size]=(support['clip'+size]+support['wrap'+size])/2
    print(support.groupby('policy')[['1','3','25']].mean().round(6))


def verify():
    df=pd.read_csv('fixed.csv')
    for name,g in df.groupby('dataset'):
        z=np.load(name+'.npz',allow_pickle=False)
        assert len(z['p'])==len(g) and np.allclose(z['p'].sum(-1),1)
        assert z['p'].min()>=0 and np.array_equal(z['arm'],g.arm)
        assert np.array_equal(z['seed'],g.seed)
        for d in [1,2,4]:
            y=z[f'lag{d}']
            p=np.linalg.matrix_power(z['p'],d)
            err=((p[:,:,None,:]-np.eye(len(y)))**2).sum(-1)
            scores=(err*y).sum((1,2))/y.sum()
            assert np.max(np.abs(scores-g[f'brier{d}']))<1.e-10
    print('All 3072 Brier scores verified from held-out counts and transition estimates')


if __name__=='__main__':
    fixed()
    verify()
    supplementary()
