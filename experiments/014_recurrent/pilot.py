import time
import torch
from itertools import product
from multiprocessing import get_context
import pandas as pd
from task import draw,pooling
from models import MODELS
torch.set_num_threads(1)


def run(job):
    kind,k,seed,steps=job
    torch.manual_seed(seed)
    net=MODELS[kind]()
    gen=torch.Generator().manual_seed(seed+50000)
    opt=torch.optim.AdamW(net.parameters(),lr=.003 if kind=='loop' else .01)
    start=time.monotonic()
    rows=[]
    for i in range(1,steps+1):
        data=draw(gen,32,10,1+(i-1)%3)
        out=net(*data[:4])
        loss=((out-data.truth)*pooling(data.rank,k)).sum(1).square().mean()*k
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        if i in (400,1200,2400,steps):
            with torch.no_grad():
                test=torch.Generator().manual_seed(seed+70000)
                vals={}
                for n,d in [(10,1),(10,3),(10,6),(20,1),(20,6)]:
                    x=draw(test,128,n,d)
                    est=net(*x[:4])
                    vals[f'n{n}d{d}']=float((est-x.truth).square().mean())
                    vals[f'm{n}d{d}']=float((est-x.truth).mean(-1).square().mean())
                rows.append(dict(model=kind,k=k,seed=seed,step=i,**vals))
                print(kind,k,seed,i,round(time.monotonic()-start,1),
                      [round(val,5) for val in vals.values()],flush=True)
    return rows


if __name__=='__main__':
    jobs=product(['loop','reader'],[1,3,10],[401],[2400])
    with get_context('fork').Pool(6) as pool:
        rows=pool.map(run,jobs)
    pd.DataFrame(sum(rows,[])).to_csv('pilot.csv',index=False,float_format='%.10g')
