"""Matched cross-over test. Only the route between blocks changes."""
from itertools import product
from multiprocessing import get_context

import pandas as pd
import torch

from task import draw,solve
from objective import queries,release,loss
from models import MODELS
from confirm import reset,metrics
from probe import sample

SEEDS=range(7600,7616)


def train(seed,mode):
    torch.manual_seed(seed)
    net=MODELS['reader' if mode=='reader' else 'aligned']()
    opt=torch.optim.AdamW(net.parameters(),lr=.01)
    gen=torch.Generator().manual_seed(100000+seed)
    for i in range(1500):
        x=draw(gen,32,10,1+i%3)
        p=queries(x.rank,9,1)
        target=release(p,x.truth)
        out=reset(net,x) if mode=='scalar' else net(*x[:4])
        value=loss(out,p,target,True,9,1)
        opt.zero_grad(set_to_none=True)
        value.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
    return net.eval()


@torch.no_grad()
def test(net,seed,mode):
    panels,_=sample(seed,n=24,stream=990000,make_basis=False)
    rows=[]
    for graph,x in panels:
        for d in [3,6,12]:
            y=x._replace(features=x.features[:d],pointers=x.pointers[:d],
                         probs=x.probs[:d],edges=x.edges[:d],
                         truth=solve(x.reward,x.edges[:d],x.probs[:d]))
            pred={mode if mode=='reader' else 'vector':net(*y[:4]),
                  'mean':y.reward.mean(-1,keepdim=True).expand_as(y.reward)}
            if mode!='reader':
                pred['scalar']=reset(net,y)
            for path,h in pred.items():
                m=metrics(h,y.truth)
                assert torch.isfinite(m).all()
                rows.append(dict(seed=seed,train=mode,test=path,d=d,graph=graph,
                    **dict(zip(['mse','mean_sq','contrast','clipped','outside'],m.tolist()))))
    return rows


def run(job):
    seed,mode=job
    net=train(seed,mode)
    rows=test(net,seed,mode)
    print(seed,mode,sum(r['mse']/2 for r in rows if r['test']==mode and r['d']==12),flush=True)
    return rows


if __name__=='__main__':
    with get_context('fork').Pool(7) as pool:
        rows=pool.map(run,product(SEEDS,['scalar','vector','reader']),chunksize=1)
    df=pd.DataFrame(sum(rows,[]))
    df.to_csv('state.csv',index=False,float_format='%.10g')
    print(df.groupby(['train','test','d']).mse.mean().unstack().to_string())
