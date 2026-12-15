"""Transition estimates from endpoint counts only. See protocol.md."""
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sequences import get, pairs, triples, DATASETS

torch.set_num_threads(1)
SEEDS=range(1300,1332)
ARMS=('cycle','depth','triangles','tri_depth','recouple','shuffle','lag2','unpooled')
LAGS=(1,2,4)


def successor(order,block):
    out=np.empty_like(order)
    out[order]=np.roll(order.reshape(-1,block),-1,axis=1).ravel()
    return out


def fit(A,B,Y,Z,steps=1500):
    # Two blocks with the same number of members. A, B are source shares.
    a,b,y,z=[torch.as_tensor(v,dtype=torch.float64) for v in (A,B,Y,Z)]
    theta=torch.zeros_like(y,requires_grad=True)
    opt=torch.optim.Adam([theta],lr=.08)
    for _ in range(steps):
        p=theta.softmax(-1)
        loss=((a@p-y).square()+(b@p@p-z).square()).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return theta.detach().softmax(-1).numpy()


def block(samples,partners,lag):
    # rows of samples are the two disjoint endpoint streams for each source
    n,h,_=samples.shape
    count=h//2
    ix=np.broadcast_to(np.arange(n)[:,None],(n,count))
    nxt=np.broadcast_to(np.asarray(partners).reshape(n,-1),(n,count))
    assert ((nxt!=ix).all() and (np.sort(nxt,axis=0)==ix).all())
    second=samples[nxt,np.arange(count)+count,lag-1]
    def hist(values):
        return np.bincount((ix*n+values).ravel(),minlength=n*n).reshape(n,n)
    start=(np.eye(n)*count+hist(nxt))/h
    end=(hist(samples[:,:count,lag-1])+hist(second))/h
    return start,end


def designs(data,seed):
    n=len(data)
    rng=np.random.default_rng(seed)
    k=min(map(len,data))//4*4
    sample=np.stack([x[rng.choice(len(x),k,replace=False)] for x in data])
    left,right=np.split(sample,2,axis=1)
    order=rng.permutation(n)
    cyc=successor(order,n)
    tri=successor(order,3)
    other=successor(rng.permutation(n),n)
    def shuffle():
        orders=rng.random((n,k//4)).argsort(axis=0)
        mates=np.empty_like(orders)
        mates[orders,np.arange(k//4)]=np.roll(orders,-1,axis=0)
        return mates
    # Keep each random pair's count separate during fitting by grouping
    # identical unordered pairs, not by the identity of the first source.
    baselines={}
    for kind,one,two,d1,d2 in [('cycle',cyc,cyc,1,1),('depth',cyc,cyc,1,2),
                               ('triangles',tri,tri,1,1),('tri_depth',tri,tri,1,2),
                               ('recouple',cyc,other,1,1),('lag2',cyc,cyc,2,2)]:
        baselines[kind]=(*block(left,one,d1),*block(right,two,d2),d1,d2)
    # For random pairs, factor the exact least squares objective by its
    # sufficient statistics. Columns of Q below are scaled aggregate inputs.
    mats=[]
    for part in [left,right]:
        mate=shuffle()
        eye=np.eye(n)
        x=(eye[:,None,:]+eye[mate]).reshape(-1,n)/2
        y=(eye[part[:,:k//4,0]]+eye[part[mate,np.arange(k//4)+k//4,0]]).reshape(-1,n)/2
        gram=x.T@x/(k//4)
        root=np.linalg.cholesky(gram).T
        target=np.linalg.solve(root.T,x.T@y/(k//4))
        mats.extend([root,target])
    baselines['shuffle']=(*mats,1,1)
    counts=np.stack([np.bincount(row[:,0],minlength=n) for row in sample])/k
    return baselines,counts,k


def train(data,seeds=SEEDS):
    n=len(data)
    pool,labels,measure=[],[],{}
    for seed in seeds:
        bags,counts,k=designs(data,seed)
        measure[seed]=counts
        for arm,(a,y,b,z,t,u) in bags.items():
            # Same-lag terms can be combined by QR. Zero second block has no gradient.
            empty=np.zeros_like(a)
            if t==u:
                q,r=np.linalg.qr(np.vstack([a,b]))
                target=q.T@np.vstack([y,z])
                args=(r,empty,target,empty) if t==1 else (empty,r,empty,target)
            else:
                args=(a,b,y,z)
            pool.append(args)
            labels.append((seed,arm))
    out=fit(*[np.stack(v) for v in zip(*pool)])
    models=dict(zip(labels,out))
    models.update({(s,'unpooled'):p for s,p in measure.items()})
    return models,k


def score(p,counts):
    return np.sum(counts*(1+(p**2).sum(1,keepdims=True)-2*p))/counts.sum()


def evaluate(name):
    n,tr,te=get(name)
    data=triples(tr,n)
    counts={d:pairs(te,n,d) for d in LAGS}
    models,k=train(data)
    assert len(models)==len(ARMS)*len(SEEDS)
    rows=[]
    for (seed,arm),p in sorted(models.items()):
        assert np.allclose(p.sum(1),1) and np.isfinite(p).all() and p.min()>=0
        ref=models[seed,'unpooled']
        rows.append(dict(dataset=name,seed=seed,arm=arm,n=n,train_windows=n*k,
                         units_train=len(tr),units_test=len(te),test_events=counts[1].sum(),
                         training_row_tv=np.abs(p-ref).sum(1).mean()/2,
                         **{f'brier{d}':score(np.linalg.matrix_power(p,d),counts[d]) for d in LAGS}))
    keys=sorted(models)
    np.savez_compressed(f'{name}.npz',p=np.stack([models[key] for key in keys]),
                        arm=[a for s,a in keys],seed=[s for s,a in keys],
                        **{f'lag{d}':counts[d] for d in LAGS})
    print(name,n,k,flush=True)
    return rows


if __name__=='__main__':
    from multiprocessing import get_context
    with get_context('fork').Pool(4) as pool:
        tables=pool.map(evaluate,DATASETS)
    pd.DataFrame(sum(tables,[])).to_csv('fixed.csv',index=False,float_format='%.12g')
