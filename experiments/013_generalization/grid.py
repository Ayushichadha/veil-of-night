"""Prospective transfer. The topology is fixed across each rollout."""
from multiprocessing import get_context
from itertools import product
import pandas as pd
import torch as t
import torch.nn.functional as F
import address as ad
from address import D, R, Network, SPIKE

ARMS=['ordinary','two','edit','iid','sparse','mixed']
SEEDS=range(2200,2224)


def basis(s):
    return t.linalg.qr(t.randn(D,D,generator=t.Generator().manual_seed(s))).Q


def graph(wrap):
    cells=t.arange(25)
    xy=t.stack([cells//5,cells%5],1)
    end=xy[:,None]+t.tensor([[0,1],[0,-1],[1,0],[-1,0]])
    end=end%5 if wrap else end.clamp(0,4)
    return end[:,:,0]*5+end[:,:,1]


def training(gen,policy):
    depth=2 if policy=='two' else 1
    mark=gen.get_state()
    args,y,g,m=ad.sample(gen,32,10,depth,policy)
    if policy=='mixed':
        replay=t.Generator().set_state(mark)
        iid_args,iid_y,_,_=ad.sample(replay,32,10,1,'iid')
        args[3][:,:4]=iid_args[3][:,:4]
        y[:4]=iid_y[:4]
    if policy=='sparse':
        change=t.Generator().set_state(gen.get_state())
        p=(t.rand(32,10,generator=change).argsort(1)<3).float()/3
        args=(*args[:4],p)
        y=t.zeros_like(p).scatter_add(1,m[0].flatten(1),(p[...,None]*g[0]).flatten(1))
        # Advance past the support draw to keep it disjoint from later examples.
        gen.set_state(change.get_state())
    return args,y


@t.no_grad()
def evaluate(net,seed):
    out={}
    for wrap in (True,False):
        for condition in ('clean','noise','changed'):
            # Matched features, keys, instructions and innovations across boundary conditions.
            rng=t.Generator().manual_seed(seed+27000)
            m=graph(wrap)
            transform=basis(8642) if condition=='changed' else ad.BASIS
            scale=.125 if condition=='noise' else .025
            vals=[]
            for _ in range(6):
                x=t.randn(32,25,8,generator=rng)
                keys=F.normalize(t.randn(32,25,D,generator=rng),dim=-1)
                u=t.randint(4,(12,32),generator=rng)
                p=(t.rand(32,25,generator=rng).argsort(1)<3).float()/3
                codes=keys[:,m]@transform+scale*t.randn(12,32,25,4,D,generator=rng)
                g=.45*SPIKE[u][:,:,None,:]+.50*(2*x[...,:4]).softmax(-1)+.05/4
                target=p
                for gate in g:
                    target=t.zeros_like(p).scatter_add(1,m.view(1,-1).expand(32,-1),
                        (target[...,None]*gate).flatten(1))
                pred,(first,attn)=net(x,u,keys,codes,p)
                assert t.isfinite(pred).all() and (pred.sum(1)-1).abs().max()<1.e-4
                vals.append(t.stack([(pred-target).abs().sum(-1).mean()/2,
                                     (attn.argmax(-1)==m).float().mean(),
                                     (first-g[0]).abs().sum(-1).mean()/2]))
            prefix=('wrap_' if wrap else 'clip_')+condition
            for field,value in zip(['tv','top1','gate'],t.stack(vals).mean(0)):
                out[f'{prefix}_{field}']=float(value)
    return out


def run(job):
    seed,policy=job
    ad.BASIS=basis(2601)
    t.manual_seed(seed)
    rng=t.Generator().manual_seed(seed+61000)
    net=Network('separate')
    opt=t.optim.AdamW(net.parameters(),lr=.006,weight_decay=.001)
    for _ in range(1200):
        args,y=training(rng,policy)
        pred,_=net(*args)
        loss=(pred-y).square().sum(1).mean()*10
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    out=evaluate(net,seed)
    print(seed,policy,round(out['wrap_clean_tv'],4),flush=True)
    return dict(seed=seed,policy=policy,**out)


if __name__=='__main__':
    with get_context('fork').Pool(7) as pool:
        results=pool.map(run,product(SEEDS,ARMS),chunksize=1)
    pd.DataFrame(results).to_csv('grid.csv',index=False,float_format='%.12g')
