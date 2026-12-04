"""Unknown per-instance role rotations: context-derived addressing, no training."""
import json, time
from pathlib import Path
import numpy as np
D=24; B=128; T=64
COUNTS=(0,4,8,12,24,48)
NOISE=(0.,.2,.5)
SEEDS=(20261204,20261205,20261206,20261207)

def normalize(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def data(seed,m,n,noise):
    rng=np.random.default_rng(seed)
    c=normalize(rng.normal(size=(B,n,D)))
    a=normalize(rng.normal(size=(B,m,D)))
    r,_=np.linalg.qr(rng.normal(size=(B,D,D)))
    r=r*rng.choice([-1,1],size=(B,1,D))
    b=a@r+noise*rng.normal(size=a.shape)/np.sqrt(D)
    k=c@r+noise*rng.normal(size=c.shape)/np.sqrt(D)
    p=np.argsort(rng.random(size=(B,n)),axis=1)
    s=rng.integers(n,size=B)
    return c,a,b,k,p,s,r

def matrices(c,a,b,k,r):
    out={'raw':(c,k),'oracle':(c,k@r.transpose(0,2,1))}
    if a.shape[1]:
        h=b.transpose(0,2,1)@a
        out['covariance']=(c,k@h)
        out['ridge']=(c,k@np.linalg.solve(b.transpose(0,2,1)@b+.1*np.eye(D),h))
        u,_,v=np.linalg.svd(h,full_matrices=False)
        out['procrustes']=(c,k@(u@v))
        ca=c@a.transpose(0,2,1); kb=k@b.transpose(0,2,1)
        out['signature']=(ca,kb)
        w,q=np.linalg.eigh(a@a.transpose(0,2,1))
        inv=(q*(1/np.sqrt(np.maximum(w,0)+.1))[:,None,:])@q.transpose(0,2,1)
        out['whitened_signature']=(ca@inv,kb@inv)
    return out

def evaluate(c,k,p,s,mode):
    z=normalize(c)@normalize(k).transpose(0,2,1)
    n=p.shape[1]; row=np.arange(B)
    acc0=np.mean(z.argmax(-1)==np.arange(n)[None,:]); dest=np.eye(n)[p]
    truth=s.copy();pref=np.ones(B,dtype=bool);out={}
    if mode=='hard':
        pred=s.copy();nxt=p[row[:,None],z.argmax(-1)]
        for t in range(1,T+1):
            truth=p[row,truth];pred=nxt[row,pred];ok=truth==pred;pref&=ok
            if t in (1,4,16,64):out[t]=[float(ok.mean()),float(pref.mean())]
    else:
        score=mode*z;w=np.exp(score-score.max(-1,keepdims=True));w/=w.sum(-1,keepdims=True)
        mat=w@dest;state=np.eye(n)[s]
        for t in range(1,T+1):
            truth=p[row,truth];state=np.einsum('bi,bij->bj',state,mat);ok=truth==state.argmax(-1);pref&=ok
            if t in (1,4,16,64):out[t]=[float(ok.mean()),float(pref.mean()),float(state[row,truth].mean())]
    return {'address':float(acc0),'depth':out}

def main():
    results={};start=time.monotonic()
    for n in (24,48):
        for noise in NOISE:
            for m in COUNTS:
                case=f'n{n}_a{m}_noise{noise}';vals={}
                for seed in SEEDS:
                    c,a,b,k,p,s,r=data(seed,m,n,noise)
                    for name,(q,kk) in matrices(c,a,b,k,r).items():
                        for mode in ('hard',8,32):
                            key=f'{name}_{mode}'
                            vals.setdefault(key,[]).append(evaluate(q,kk,p,s,mode))
                results[case]=vals
                print(case, {k:round(np.mean([v['depth'][64][1] for v in vs]),3) for k,vs in vals.items() if k.endswith('_hard')},flush=True)
    Path(__file__).with_name('results.json').write_text(json.dumps(results,indent=2))
    print('seconds',time.monotonic()-start)
if __name__=='__main__':main()
