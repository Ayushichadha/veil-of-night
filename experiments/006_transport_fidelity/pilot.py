"""Compare transport operators on deterministic and stochastic targets."""
import json
from pathlib import Path
import numpy as np
B,N,T=512,32,64

def sm(s):
    w=np.exp(s-s.max(-1,keepdims=True));return w/w.sum(-1,keepdims=True)
def sparsemax(z):
    u=np.sort(z,axis=-1)[...,::-1];css=u.cumsum(-1)-1;k=np.arange(1,z.shape[-1]+1);i=(u-css/k>0).sum(-1,keepdims=True)-1
    return np.maximum(z-np.take_along_axis(css/k,i,-1),0)
def trial(seed,kind,noise):
    g=np.random.default_rng(seed);p=np.eye(N)[g.random((B,N)).argsort(-1)];q=np.eye(N)[g.random((B,N)).argsort(-1)]
    if kind=='det':target=p
    elif kind=='branch':target=.75*p+.25*q
    else:target=g.dirichlet(np.ones(N),size=(B,N))
    score=np.log(.95*target+.05/N)+noise*g.normal(size=target.shape)
    w=sm(score);sorted_=np.sort(score,axis=-1);gap=sorted_[...,-1:]-sorted_[...,-2:-1]
    scale=np.clip(np.log((N-1)/.01)/np.maximum(gap,1e-6),1,16)
    maps={'softmax':w,'sharp4':sm(4*score),'sharp16':sm(16*score),'hard':np.eye(N)[score.argmax(-1)],'sparsemax':sparsemax(score),'margin_sharp':sm(scale*score)}
    c=np.maximum((w-.05/N)/.95,0);maps['known_leakage']=c/c.sum(-1,keepdims=True)
    start=np.eye(N)[g.integers(N,size=B)];truth=start.copy();pred={k:start.copy() for k in maps};out={}
    for t in range(1,T+1):
        truth=np.einsum('bi,bij->bj',truth,target)
        for k,m in maps.items():pred[k]=np.einsum('bi,bij->bj',pred[k],m)
        if t in (1,4,16,64):out[t]={k:float(np.mean(abs(z-truth).sum(-1)/2)) for k,z in pred.items()}
    return out
if __name__=='__main__':
    r={}
    for kind in ('det','branch','dense'):
        for noise in (0.,.2,.5):
            runs=[trial(s,kind,noise) for s in (20261208,20261209,20261210,20261211)]
            r[f'{kind}_{noise}']=runs
            print(kind,noise,{k:round(np.mean([x[4][k] for x in runs]),4) for k in runs[0][4]},flush=True)
    Path(__file__).with_name('transport_results.json').write_text(json.dumps(r,indent=2))
