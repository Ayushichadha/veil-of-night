"""Post-protocol tests. Restrict the second observation to the first observation's null space."""
import numpy as np
import pandas as pd
from fixed import fit, SEEDS, score
from sequences import DATASETS, get, triples, pairs


def protected(t,m,z,v):
    # Feasible row-stochastic matrices agreeing at lag one have form T+v b'.
    # Along this set M(T+v b')^2 = MT^2 + (MTv)b'. Solve by box projection.
    a=m@t@v
    if a@a < 1.e-24:
        return t.copy()
    raw=a@(z-m@t@t)/(a@a)
    lower=-t[v>0].min(0)
    upper=t[v<0].min(0)
    lo=(raw-upper).min()
    hi=(raw-lower).max()
    for _ in range(80):
        lam=(lo+hi)/2
        b=np.clip(raw-lam,lower,upper)
        if b.sum()>0:
            lo=lam
        else:
            hi=lam
    q=t+np.outer(v,b)
    assert q.min()>-1.e-12 and np.allclose(q.sum(1),1)
    assert np.allclose(m@t,m@q)
    assert np.linalg.norm(m@q@q-z)<=np.linalg.norm(m@t@t-z)+1.e-9
    return q


def panels(data,seed):
    rng=np.random.default_rng(seed)
    n=len(data)
    k=min(map(len,data))//4*4
    sample=np.stack([x[rng.choice(len(x),k,replace=False)] for x in data])
    order=rng.permutation(n)
    v=np.zeros(n)
    v[order]=(-1.)**np.arange(n)
    partner=np.empty(n,dtype=int)
    partner[order]=np.roll(order,-1)
    m=(np.eye(n)+np.eye(n)[partner])/2
    def freq(a):
        return np.stack([np.bincount(obs,minlength=n) for obs in a])/a.shape[1]
    def pair(a):
        i,j=np.split(a,2,axis=1)
        return np.stack([np.bincount(np.r_[x,y],minlength=n) for x,y in zip(i,j[partner])])/a.shape[1]
    p=freq(sample[:,:,0])
    r=freq(sample[:,:,1])
    a,y=np.split(sample[:,:,0],2,axis=1)
    z=sample[:,k//2:,1]
    # Counterfactual on the same second-half starts, with one new endpoint
    # sampled per window using the empirical first-order transition matrix.
    artificial=np.stack([rng.choice(n,len(row),p=prob) for row,prob in zip(z,p@p)])
    return m,v,p,r,pair(a),pair(y),pair(z),pair(artificial)


def run(name):
    n,tr,te=get(name)
    data=triples(tr,n)
    counts={d:pairs(te,n,d) for d in (1,4)}
    allpanels=[panels(data,s) for s in SEEDS]
    inputs=[]
    for m,v,p,r,y,w,z,art in allpanels:
        zero=np.zeros_like(m)
        inputs.extend([(m,zero,y,zero),(m,m,y,z),(m,m,y,art),
                       (m,m,m@p,m@r),(m,m,m@p,m@p@p)])
    fits=fit(*[np.stack(xx) for xx in zip(*inputs)]).reshape(len(SEEDS),5,n,n)
    rows=[]
    for seed,(m,v,p,r,y,w,z,art),(half,joint,synthetic,empirical,ideal) in zip(SEEDS,allpanels,fits):
        assert np.allclose(m@v,0)
        model_error=m@(r-p@p)
        a=m@p@v
        confounded=np.linalg.norm(a@model_error)/max(1.e-14,np.linalg.norm(a))
        for arm,q in [('half',half),('joint',joint),('protected',protected(half,m,z,v)),
                      ('sampled_markov',synthetic),('pooled_observed',empirical),
                      ('pooled_markov',ideal),('unpooled',p)]:
            rows.append(dict(dataset=name,seed=seed,arm=arm,
                excitation=np.linalg.norm(a)/np.sqrt(n),
                discrepancy=np.linalg.norm(model_error)/np.sqrt(n),
                aligned=confounded/np.sqrt(n),
                brier1=score(q,counts[1]),brier4=score(np.linalg.matrix_power(q,4),counts[4]),
                train_tv=np.abs(q-p).sum(1).mean()/2,
                residual1=np.linalg.norm(m@q-y),residual2=np.linalg.norm(m@q@q-z)))
    return rows


if __name__=='__main__':
    df=pd.DataFrame(sum([run(key) for key in DATASETS],[]))
    reference=pd.read_csv('fixed.csv').query('arm=="depth"').sort_values(['dataset','seed'])
    q=df.query('arm=="joint"').sort_values(['dataset','seed'])
    d=q.brier1.values-reference.brier1.values
    print("max absolute replay difference",abs(d).max(),flush=True)
    assert np.allclose(q.brier1,reference.brier1,atol=1.e-9,rtol=1.e-9)
    df.to_csv('diagnose.csv',index=False,float_format='%.12g')
    print(df.groupby('arm').mean(numeric_only=True).to_string())
    print(df.groupby(['dataset','arm']).mean(numeric_only=True)[['excitation','discrepancy','brier1','brier4','train_tv']].round(5).to_string())
