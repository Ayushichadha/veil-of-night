"""Can a neural model learn noisy addresses and routing together? No map indices in forward."""
import csv
from itertools import product
from multiprocessing import get_context
from time import perf_counter
import torch as t
from torch import nn
import torch.nn.functional as F

t.set_num_threads(1)
D=16
R=4
BASIS=t.linalg.qr(t.randn(D,D,generator=t.Generator().manual_seed(1806))).Q
SPIKE=t.eye(4)[[2,0,3,1]]


def sample(gen,b,n,d,policy,noise=.025,repeat=False,small=False):
    x=t.randn(b,n,8,generator=gen)
    keys=F.normalize(t.randn(b,n,D,generator=gen),dim=-1)
    u=t.randint(R,(d,b),generator=gen)
    src,dst,off=t.rand(3,d,b,n,generator=gen).argsort(-1)
    ix=(src[...,None]+off[...,:R].unsqueeze(2))%n
    m=dst.gather(2,ix.flatten(2)).view(d,b,n,R)
    selected=t.randint(n,(b,1),generator=gen)==t.arange(n)
    amount=t.randint(1,R,(b,1),generator=gen)*selected
    alt=t.randint(n,m.shape,generator=gen)
    if repeat:
        m=m[0:1].expand_as(m).clone()
    if policy=='edit':
        m[-1]=m[-1].gather(2,(t.arange(R)-amount[...,None])%R)
    elif policy=='iid':
        m=alt
    elif policy=='ring':
        m=(t.arange(n)[:,None]+t.arange(R))%n
        m=m.expand(d,b,n,R)
    codes=keys[t.arange(b)[None,:,None,None],m]@BASIS
    codes=codes+noise*t.randn(codes.shape,generator=gen)
    g=.45*SPIKE[u][:,:,None,:]+.50*(2*x[...,:R]).softmax(-1)+.05/R
    p=t.full((b,n),1/n)
    if small:
        p=(t.rand(b,n,generator=gen).argsort(1)<3).float()/3
    y=p
    for j in range(d):
        y=t.zeros_like(y).scatter_add(1,m[j].flatten(1),(y[...,None]*g[j]).flatten(1))
    return (x,u,keys,codes,p),y,g,m


class Network(nn.Module):
    def __init__(self,mode):
        super().__init__()
        self.mode=mode
        self.gate=nn.Sequential(nn.Linear(12,48),nn.GELU(),nn.Linear(48,4))
        self.address=nn.Linear(D,D,bias=False)
        if mode=='coupled':
            self.extra=nn.Sequential(nn.Linear(12+D,32),nn.GELU(),nn.Linear(32,1))

    def forward(self,x,u,keys,codes,p):
        b,n,_=x.shape
        for j in range(len(u)):
            z=t.cat([x,F.one_hot(u[j],4).float()[:,None].expand(-1,n,-1)],-1)
            logits=self.gate(z)
            if self.mode=='coupled':
                ctx=t.cat([z.unsqueeze(2).expand(-1,-1,R,-1),codes[j]],-1)
                logits=logits+self.extra(ctx).squeeze(-1)
            g=logits.softmax(-1)
            q=self.address(codes[j].flatten(1,2))
            a=(q.bmm(keys.transpose(1,2))*8).softmax(-1)
            if j==0:
                first=g,a.view(b,n,R,n)
            p=(p[...,None]*g).view(b,1,n*R).bmm(a).squeeze(1)
        return p,first


@t.no_grad()
def evaluate(model,seed):
    measures={}
    for label,n,d,policy,noise,repeat,small in [
            ('ordinary',10,1,'cycle',.025,False,False),
            ('iid1',10,1,'iid',.025,False,False),
            ('iid8',20,8,'iid',.025,False,True),
            ('repeat8',20,8,'cycle',.025,True,True),
            ('ring8',20,8,'ring',.025,True,True),
            ('noise8',20,8,'iid',.125,False,True)]:
        gen=t.Generator().manual_seed(seed+84000)
        items=[]
        for _ in range(4):
            args,y,g,m=sample(gen,48,n,d,policy,noise,repeat,small)
            pred,(first,attn)=model(*args)
            assert (pred.sum(1)-1).abs().max()<1e-4 and t.isfinite(pred).all()
            vals=[(pred-y).abs().sum(-1).mean()/2,(first-g[0]).abs().sum(-1).mean()/2,
                  (attn.argmax(-1)==m[0]).float().mean(),
                  attn.gather(-1,m[0,...,None]).mean()]
            items.append(t.stack(vals))
        for key,val in zip(['tv','gate','top1','mass'],t.stack(items).mean(0)):
            measures[f'{label}_{key}']=float(val)
    return measures


def run(job):
    seed,model,policy=job
    t.manual_seed(seed)
    gen=t.Generator().manual_seed(seed+61000)
    net=Network(model)
    opt=t.optim.AdamW(net.parameters(),lr=.006,weight_decay=.001)
    start=perf_counter()
    for _ in range(1200):
        args,y,_,_=sample(gen,32,10,2 if policy in ('two','repeat') else 1,policy,
                          repeat=policy=='repeat')
        pred,_=net(*args)
        loss=(pred-y).square().sum(1).mean()*10
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    metrics=evaluate(net,seed)
    print(seed,model,policy,round(perf_counter()-start,1),round(metrics['ordinary_gate'],4),
          round(metrics['iid8_tv'],4),flush=True)
    return dict(seed=seed,model=model,policy=policy,**metrics)


if __name__=='__main__':
    jobs=list(product(range(1520,1532),['separate','coupled'],['ordinary','edit','two','repeat','iid']))
    with get_context('fork').Pool(7) as pool:
        rows=pool.map(run,jobs,chunksize=1)
    with open('address.csv','w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
