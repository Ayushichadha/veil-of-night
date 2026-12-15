"""Frozen check of two equal-query operator estimators."""
import os
from pathlib import Path
from multiprocessing import get_context

import torch
import pandas as pd
from scipy.linalg import hadamard

from task import draw, solve
from confirm import SEEDS, reset
from models import MODELS


def load(seed,arm='balanced',kind='aligned'):
    net=MODELS[kind]()
    root=Path(os.environ.get('VEIL_CACHE','cache'))
    net.load_state_dict(torch.load(root/f'{kind}-{arm}-{seed}.pt',
                                   map_location='cpu',weights_only=True))
    return net.eval()


def sample(seed,n=16,b=128,d=12,stream=910000,make_basis=True):
    rng=torch.Generator().manual_seed(seed+stream)
    x=draw(rng,b,n,d,'ring')
    edges=torch.randint(n,(1,b,n,2),generator=rng).expand_as(x.edges)
    ptr=x.keys[torch.arange(b)[None,:,None,None],edges].flatten(3)
    iid=x._replace(edges=edges,pointers=ptr,truth=solve(x.reward,edges,x.probs))
    signs=torch.randint(2,(b,n,1),generator=rng).float()*2-1
    basis=signs*torch.tensor(hadamard(n),dtype=torch.float32) if make_basis else None
    return [('ring',x),('fixed_iid',iid)],basis


def simplex(x):
    vals=x.sort(-1,descending=True).values
    ks=torch.arange(1,x.shape[-1]+1,device=x.device)
    level=((vals.cumsum(-1)-1)/ks).amax(-1,keepdim=True)
    return (x-level).clamp_min(0)


def call(net,keys,ptr,context,basis):
    """Evaluate f on the columns of a batch of probe matrices."""
    b,n,count=basis.shape
    idx=torch.arange(b).repeat_interleave(count)
    z=basis.transpose(1,2).reshape(-1,n)
    pred=net(keys[idx],ptr[idx].unsqueeze(0),context[idx].unsqueeze(0),z)
    return pred.reshape(b,count,n).transpose(1,2)


def identify(net,keys,ptr,x,basis):
    b,n,_=keys.shape
    eye=torch.eye(n).expand(b,n,n)
    table={}
    for u in (-1,1):
        context=torch.stack([x,torch.full_like(x,u)],-1)
        def f(z):
            return call(net,keys,ptr,context,z)
        coord=f(eye)
        signed=f(basis)@basis.transpose(-1,-2)/n
        centered=(coord-f(-eye))/2
        table[u]={'coord':simplex(coord),'signed':simplex(signed),
                  'signed_raw':signed,'centered':simplex(centered)}
    return {key:torch.stack([table[u][key] for u in (-1,1)]) for key in table[1]}


def apply(table,features,reward):
    h=reward
    batch=torch.arange(len(h))
    for feat in reversed(features):
        action=(feat[:,0,1]>0).long()
        h=(table[action,batch]@h.unsqueeze(-1)).squeeze(-1)
    return h


def odd_scaled(net,x):
    # Normalize each input interval to [-1,1] and enforce oddness by averaging.
    h=x.reward
    for j in reversed(range(len(x.edges))):
        low=h.amin(-1,keepdim=True)
        high=h.amax(-1,keepdim=True)
        mid=(low+high)/2
        span=(high-low)/2
        centered=(h-mid)/span.clamp_min(1e-8)
        def f(z):
            return net(x.keys,x.pointers[j:j+1],x.features[j:j+1],z)
        h=mid+span*((f(centered)-f(-centered))/2).clamp(-1,1)
    return h


@torch.no_grad()
def run(seed):
    net=load(seed)
    panels,basis=sample(seed)
    rows=[]
    for graph,x in panels:
        assert torch.equal(x.pointers,x.pointers[:1].expand_as(x.pointers))
        assert torch.equal(x.features[:,:, :,0],x.features[:1,:,:,0].expand_as(x.features[:,:,:,0]))
        tables=identify(net,x.keys,x.pointers[0],x.features[0,:,:,0],basis)
        outputs={key:apply(table,x.features,x.reward) for key,table in tables.items()}
        outputs['mean']=x.reward.mean(-1,keepdim=True).expand_as(x.reward)
        outputs['native']=net(*x[:4])
        outputs['reset']=reset(net,x)
        outputs['scaled_odd']=odd_scaled(net,x)
        for key,out in outputs.items():
            assert torch.isfinite(out).all()
            if key in ('coord','signed','centered'):
                assert out.abs().max()<1.00001
            rows.append(dict(seed=seed,graph=graph,method=key,
                            mse=(out-x.truth).square().mean().item(),
                            clipped=(out.clamp(-1,1)-x.truth).square().mean().item()))
    print(seed,rows[0]['mse'],rows[1]['mse'],flush=True)
    return rows


if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:
        rows=pool.map(run,SEEDS,chunksize=1)
    df=pd.DataFrame(sum(rows,[]))
    assert len(df)==320
    df.to_csv('probe.csv',index=False,float_format='%.10g')
    print(df.groupby(['method','graph']).mse.mean().unstack().to_string())
