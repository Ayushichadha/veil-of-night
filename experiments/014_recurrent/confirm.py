"""Prospective training and transfer. Run with a name for a fixed set of conditions."""
import os
import sys
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import pandas as pd
import torch
from models import MODELS
from task import draw
from objective import queries,release,loss

torch.set_num_threads(1)
SEEDS=range(5100,5120)
ARMS={'raw':(9,1,False),'balanced':(9,1,True),'single':(1,1,False),
      'uniform':(10,0,False),'halves':(5,5,True)}
PANELS=[('regular',10,1),('regular',10,3),('repeat',20,3),('repeat',20,6),
        ('iid',20,6),('clip',20,6),('repeat',20,12)]


def reset(net,x):
    h=x.reward
    for j in reversed(range(len(x.edges))):
        h=net(x.keys,x.pointers[j:j+1],x.features[j:j+1],h)
    return h


def metrics(h,y):
    e=h-y
    mean=e.mean(-1)
    return torch.stack([e.square().mean(),mean.square().mean(),
                        (e-mean[:,None]).square().mean(),(h.clamp(-1,1)-y).square().mean(),
                        (h.abs()>1).float().mean()])


@torch.no_grad()
def evaluate(net,seed,model,arm):
    rows=[]
    for index,(graph,n,d) in enumerate(PANELS):
        gen=torch.Generator().manual_seed(800000+seed*100+index)
        out=[]
        for _ in range(4):
            x=draw(gen,64,n,d,graph)
            pred=net(*x[:4])
            measures=[metrics(pred,x.truth),metrics(x.reward.mean(-1,keepdim=True).expand_as(x.reward),x.truth),
                      metrics(reset(net,x),x.truth),metrics(net(*x[:4],scale=2.),x.truth)]
            out.append(torch.stack(measures))
        result=torch.stack(out).mean(0)
        assert torch.isfinite(result).all()
        for path,values in zip(['native','mean','reset','sharpen'],result):
            rows.append(dict(seed=seed,model=model,arm=arm,graph=graph,n=n,d=d,path=path,
                **dict(zip(['mse','mean_sq','contrast','clipped','outside'],values.tolist()))))
    return rows


def train(seed,model,arm,steps=1500):
    torch.manual_seed(seed)
    net=MODELS[model]()
    opt=torch.optim.AdamW(net.parameters(),lr=.003 if model=='loop' else .01)
    gen=torch.Generator().manual_seed(100000+seed)
    k,s,corrected=ARMS[arm]
    for i in range(steps):
        x=draw(gen,32,10,1+i%3)
        p=queries(x.rank,k,s)
        target=release(p,x.truth)
        out=net(*x[:4])
        value=loss(out,p,target,corrected,k,s)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return net.eval()


def run(job):
    seed,model,arm=job
    net=train(*job)
    folder=Path(os.environ.get('VEIL_CACHE','cache'))
    folder.mkdir(exist_ok=True,parents=True)
    torch.save(net.state_dict(),folder/f'{model}-{arm}-{seed}.pt')
    rows=evaluate(net,*job)
    print(seed,model,arm,round(rows[8]['mse'],6),round(rows[12]['mse'],6),flush=True)
    return rows


if __name__=='__main__':
    model=sys.argv[1]
    assert model in ('aligned','loop','reader','split')
    arms=list(ARMS) if model=='aligned' else ['raw','balanced','single']
    seeds=SEEDS if model=='aligned' else range(5100,5110)
    jobs=product(seeds,[model],arms)
    with get_context('fork').Pool(7) as pool:
        rows=pool.map(run,jobs,chunksize=1)
    df=pd.DataFrame(sum(rows,[]))
    df.to_csv(model+'.csv',index=False,float_format='%.10g')
