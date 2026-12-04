import numpy as np
import json
from pathlib import Path
rng=np.random.default_rng(42)
n=32; b=512; beta=4.; steps=128
P=np.eye(n)[np.argsort(rng.random((b,n)),axis=1)]
J=np.ones((n,n))/n
r=(np.exp(beta)-1)/(np.exp(beta)+n-1)
start=np.eye(n)[rng.integers(n,size=b)]

def softmax(a):
    a=a-a.max(axis=-1,keepdims=True); a=np.exp(a); return a/a.sum(axis=-1,keepdims=True)


def evolve(s,A): return np.einsum('bi,bij->bj',s,A)


def simplex(a):
    u=np.sort(a,axis=-1)[...,::-1]
    css=np.cumsum(u,axis=-1)-1
    k=np.arange(1,a.shape[-1]+1)
    idx=(u-css/k>0).sum(-1,keepdims=True)-1
    tau=np.take_along_axis(css/k,idx,axis=-1)
    return np.maximum(a-tau,0)


def exp2(logit_noise,step_noise,uncertain=False):
    rr=np.random.default_rng(123)
    if uncertain:
        # independent second permutation; probability 0.75/0.25 (overlap allowed)
        P2=np.eye(n)[np.argsort(rr.random((b,n)),axis=1)]
        Q=.75*P+.25*P2
        # known ideal attention is rQ+(1-r)J; use log-probabilities as scores
        S=np.log(r*Q+(1-r)*J)+logit_noise*rr.normal(size=P.shape)
    else:
        Q=P
        S=beta*P+logit_noise*rr.normal(size=P.shape)
    A=softmax(S); C=J+(A-J)/r
    mats={"softmax":A,"corrected":C,"projected":simplex(C),"high_temperature":softmax(2*S),"hard":np.eye(n)[S.argmax(axis=-1)],"sparsemax":simplex(S)}
    states={k:start.copy() for k in mats}; target=start.copy();out={}
    for t in range(1,129):
        target=evolve(target,Q)
        noise=step_noise*rr.normal(size=start.shape);noise-=noise.mean(axis=-1,keepdims=True)
        for k,M in mats.items():states[k]=evolve(states[k],M)+noise
        if t in [1,4,16,32,64,128]:
            out[t]={k:{"acc":float(np.mean(z.argmax(-1)==target.argmax(-1))),"rmse":float(np.sqrt(np.mean((z-target)**2)))} for k,z in states.items()}
    return out


def robust_operator(S):
    med=np.median(S,axis=-1,keepdims=True)
    mad=np.median(abs(S-med),axis=-1,keepdims=True)*1.4826
    mask=S>med+3*mad+1e-12
    w=np.maximum(np.exp(S-S.max(-1,keepdims=True))-np.exp(med-S.max(-1,keepdims=True)),0)*mask
    norm=w.sum(-1,keepdims=True)
    return np.where(norm>0,w/np.maximum(norm,1e-20),softmax(S))


def topk(S,k):
    inds=np.argsort(S,axis=-1)[...,-k:]
    mask=np.zeros_like(S,dtype=bool)
    np.put_along_axis(mask,inds,True,axis=-1)
    return softmax(np.where(mask,S,-np.inf))


def exp3(logit_noise,kind):
    rr=np.random.default_rng(123)
    if kind=="det":
        Q=P
    elif kind=="mix":
        P2=np.eye(n)[np.argsort(rr.random((b,n)),axis=1)]
        Q=.75*P+.25*P2
    else:
        Q=rr.dirichlet(np.ones(n),size=(b,n))
    S=np.log(r*Q+(1-r)*J)+logit_noise*rr.normal(size=P.shape)
    A=softmax(S); C=J+(A-J)/r
    mats={"softmax":A,"projected":simplex(C),"robust":robust_operator(S),"top2":topk(S,2),"hard":topk(S,1),"sparsemax":simplex(S)}
    states={k:start.copy() for k in mats}; target=start.copy();out={}
    for t in range(1,17):
        target=evolve(target,Q)
        for k,M in mats.items():states[k]=evolve(states[k],M)
        if t in [1,4,16]:
            out[t]={k:{"rmse":float(np.sqrt(np.mean((z-target)**2))),"tv":float(np.mean(np.sum(abs(z-target),axis=-1)/2))} for k,z in states.items()}
    return out

if __name__ == "__main__":
    r2={f"det_logit_{s}":exp2(s,.01) for s in [0,.15,.5,1.]}
    r2.update({f"mix_logit_{s}":exp2(s,0,True) for s in [0,.15,.5]})
    r3={f"{kind}_{sigma}":exp3(sigma,kind) for kind in ["det","mix","dense"] for sigma in [.15,.5,1.]}
    Path(__file__).with_name("results.json").write_text(json.dumps({"experiment_1":r2,"experiment_2":r3},indent=2))
