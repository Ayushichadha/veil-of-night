"""Check saved checkpoints, transfer implementation and hidden label access."""
import torch
import torch.nn.functional as F
import pandas as pd

from models import MODELS
from confirm import SEEDS, train
from task import draw
from probe import load, sample, simplex, identify, apply
from controls import restrict
from objective import release, queries


def direct(x):
    p=(F.one_hot(x.edges,x.reward.size(1))*x.probs.unsqueeze(-1)).sum(-2)
    kernel=torch.eye(p.size(-1)).expand(p.size(1),-1,-1)
    for op in p:
        kernel=kernel@op
    return torch.einsum('bij,bj->bi',kernel,x.reward)


@torch.no_grad()
def primary():
    # Regenerate panels and score using explicit products of stochastic matrices.
    ref=pd.read_csv('aligned.csv')
    rows=ref.query('path=="native" and graph=="repeat" and d==3 and arm in ["raw","balanced"]')
    worst=0.
    assert len(rows)==40
    for row in rows.itertuples():
        model=load(row.seed,row.arm)
        gen=torch.Generator().manual_seed(800000+100*row.seed+2)
        err=[]
        for _ in range(4):
            x=draw(gen,64,20,3,'repeat')
            y=direct(x)
            torch.testing.assert_close(y,x.truth)
            err.append((model(*x[:4]).double()-y.double()).square())
        worst=max(worst,abs(torch.cat(err).mean().item()-row.mse))
    assert worst<1.e-6
    print('40 primary checkpoint replays, maximum absolute difference',worst)


def algebra():
    # Check the paired objective uses only releases. Equal changes of opposite
    # sign at two common members cannot affect either target.
    p=queries(torch.arange(10).view(1,10),9,1)
    y=torch.randn(1,10)
    z=y.clone()
    z[0,2]+=1
    z[0,3]-=1
    torch.testing.assert_close(release(p,y),release(p,z))
    for n in [4,8,16]:
        panels,h=sample(112,n=n,b=16)
        torch.testing.assert_close(h@h.transpose(-1,-2),n*torch.eye(n).expand(16,n,n))
        for _,x in panels:
            torch.testing.assert_close(direct(x),x.truth)
            m=torch.rand(16,n,n).softmax(-1)
            rec=(m@h)@h.transpose(-1,-2)/n
            torch.testing.assert_close(simplex(rec),m)
            a=torch.randn_like(m)
            proj=simplex(a)
            assert proj.min()>=0
            torch.testing.assert_close(proj.sum(-1),torch.ones_like(proj[:,:,0]))
            assert ((proj-m).square().sum(-1)<=(a-m).square().sum(-1)+1.e-6).all()
            sparse=restrict(a)
            assert ((sparse>0).sum(-1)<=2).all()
            torch.testing.assert_close(sparse.sum(-1),torch.ones_like(sparse[:,:,0]))
            # Recreate the exact operators and test the instruction order.
            w=.5+.15*x.features[0,:,:,0].tanh()
            tables=[]
            for u in [-1,1]:
                prob=w+.325*u
                weights=torch.stack((prob,1-prob),-1)
                tables.append(torch.zeros_like(m).scatter_add(-1,x.edges[0],weights))
            torch.testing.assert_close(apply(torch.stack(tables),x.features,x.reward),x.truth)
    print('Release invariance, projection, signed probes and instruction order passed')


if __name__=='__main__':
    torch.manual_seed(134)
    algebra()
    primary()
