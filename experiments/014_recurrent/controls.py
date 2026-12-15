"""Post-hoc controls for frozen operators, including an explicit lookup regressor."""
from multiprocessing import get_context

import pandas as pd
import torch

from confirm import SEEDS
from objective import queries, release
from probe import apply, call, identify, load, sample, simplex
from task import draw


def explicit(keys,codes):
    # Additional structural information. Assume dot-product matching and two moves.
    pair=codes.reshape(*codes.shape[:2],2,-1)
    ix=(pair.flatten(1,2)@keys.transpose(1,2)).argmax(-1)
    return ix.reshape(*codes.shape[:2],2)


def features(x,u,mode):
    return torch.stack([u,x if mode=='linear' else x.tanh()],dim=-1)


def fit_regressor(seed):
    # One training batch. The same two group releases, no one-source labels.
    panel=draw(torch.Generator().manual_seed(100000+seed),32,10,1)
    p=queries(panel.rank,9,1)
    y=release(p,panel.truth)
    ix=explicit(panel.keys,panel.pointers[0])
    z=panel.reward.gather(1,ix.flatten(1)).reshape(ix.shape)
    diff=(z[:,:,0]-z[:,:,1]).unsqueeze(-1)
    residual=y-release(p,z.mean(-1))
    x,u=panel.features[0].unbind(-1)
    def fit(mode):
        design=p@(features(x,u,mode)*diff)
        return torch.linalg.lstsq(design.flatten(0,1).double(),residual.flatten().double(),
                                  driver='gelsd').solution.float()
    return {mode:fit(mode) for mode in ('linear','tanh')}


def restrict(matrix):
    # Nearest row of the simplex with support size at most two.
    values,ix=matrix.topk(2,dim=-1)
    return torch.zeros_like(matrix).scatter(-1,ix,simplex(values))


def extra(net,x,basis,reg):
    keys=x.keys
    ptr=x.pointers[0]
    n=keys.shape[1]
    feats=x.features[0,:,:,0]
    routes=explicit(keys,ptr)
    tables=[]
    calibration=[]
    for u in (-1,1):
        instr=torch.full_like(feats,u)
        cond=torch.stack([feats,instr],-1)
        # A single batch of queries. Count each column separately.
        sign=torch.ones_like(basis[:,:,:1])
        z=call(net,keys,ptr,cond,torch.cat([basis,-basis,sign,-sign],-1))
        pos,neg,high,low=z.split([n,n,1,1],-1)
        calibration.append(torch.cat([low,high],-1))
        a=pos@basis.transpose(1,2)/n
        b=((pos-neg)/2)@basis.transpose(1,2)/n
        t={'signed':simplex(a),'top2':restrict(a),
           'odd_signed':simplex(b),'odd_top2':restrict(b)}
        for label in ['unweighted','linear','tanh']:
            w=torch.full_like(feats,.5)
            if label in reg:
                w=(w+features(feats,instr,label)@reg[label]).clamp(0,1)
            t[label]=torch.zeros_like(a).scatter_add(-1,routes,torch.stack([w,1-w],-1))
        tables.append(t)
    tables={label:torch.stack([t[label] for t in tables]) for label in tables[0]}
    out={key:apply(t,x.features,x.reward) for key,t in tables.items()}

    # Affine calibration at constant -1 and +1, with no full operator recovery.
    cal=torch.stack(calibration)
    h=x.reward
    for j in reversed(range(len(x.edges))):
        u=(x.features[j,:,0,1]>0).long()
        lo,hi=cal[u,torch.arange(len(h))].unbind(-1)
        val=net(keys,ptr[None],x.features[j:j+1],h)
        h=((2*val-lo-hi)/(hi-lo).clamp_min(1.e-4)).clamp(-1,1)
    out['anchors']=h
    return out


@torch.no_grad()
def run(seed):
    net=load(seed)
    reg=fit_regressor(seed)
    panels,basis=sample(seed)
    rows=[]
    for graph,x in panels:
        for method,h in extra(net,x,basis,reg).items():
            assert torch.isfinite(h).all()
            rows.append(dict(seed=seed,graph=graph,method=method,
                             mse=float((x.truth-h).square().mean())))
    return rows


if __name__=='__main__':
    with get_context('fork').Pool(3) as pool:
        chunks=pool.map(run,SEEDS)
    df=pd.DataFrame(sum(chunks,[]))
    d=df.query('method=="signed"').merge(pd.read_csv('probe.csv'),on=['seed','method','graph'])
    assert len(d)==40 and (d.mse_x-d.mse_y).abs().max()<1.e-6
    df.to_csv('controls.csv',index=False,float_format='%.10g')
    print(df.groupby(['method','graph']).mse.mean().unstack().to_string())
