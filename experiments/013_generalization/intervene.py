"""Post-hoc component replacements on three selected support sizes."""
from itertools import product
from multiprocessing import get_context
import sys

import pandas as pd
import torch as t
import torch.nn.functional as F

import grid
from sweep import training


@t.no_grad()
def evaluate(net,seed):
    out={}
    for wrap in (True,False):
        prefix='wrap_' if wrap else 'clip_'
        m=grid.graph(wrap)
        rng=t.Generator().manual_seed(seed+27000)
        rows=[]
        for _ in range(6):
            x=t.randn(32,25,8,generator=rng)
            keys=F.normalize(t.randn(32,25,16,generator=rng),dim=-1)
            u=t.randint(4,(12,32),generator=rng)
            start=(t.rand(32,25,generator=rng).argsort(1)<3).float()/3
            codes=keys[:,m]@grid.ad.BASIS+.025*t.randn(12,32,25,4,16,generator=rng)
            g=.45*grid.SPIKE[u][:,:,None,:]+.50*(2*x[...,:4]).softmax(-1)+.05/4
            full,_=net(x,u,keys,codes,start)
            true=exact_address=exact_gate=both_learned=start
            masses=[]
            for j in range(12):
                z=t.cat((x,F.one_hot(u[j],4).float()[:,None].expand(-1,25,-1)),dim=-1)
                gate=net.gate(z).softmax(-1)
                q=net.address(codes[j].flatten(1,2))
                attention=(q.bmm(keys.transpose(1,2))*8).softmax(-1)
                ix=m.reshape(1,-1).expand(32,-1)
                masses.append(attention.gather(-1,ix[...,None]).mean())
                def oracle(p,h):
                    return t.zeros_like(p).scatter_add(1,ix,(p[...,None]*h).flatten(1))
                def learned(p,h):
                    return (p[...,None]*h).reshape(32,1,-1).bmm(attention).squeeze(1)
                true=oracle(true,g[j])
                exact_address=oracle(exact_address,gate)
                exact_gate=learned(exact_gate,g[j])
                both_learned=learned(both_learned,gate)
            assert t.allclose(full,both_learned)
            def tv(p):
                assert (p.sum(-1)-1).abs().max()<1.e-4
                return (p-true).abs().sum(-1).mean()/2
            rows.append(t.stack([tv(full),tv(exact_address),tv(exact_gate),t.stack(masses).mean()]))
        for label,val in zip(['clean_tv','true_address','true_gate','mass'],t.stack(rows).mean(0)):
            out[prefix+label]=float(val)
    return out


def report(df):
    ref=pd.read_csv('sweep.csv').query('k in [2,9,10]').set_index(['seed','k']).sort_index()
    d=df.set_index(['seed','k']).sort_index()
    assert d.index.equals(ref.index) and d.notna().all().all()
    for side in ['wrap_clean_tv','clip_clean_tv']:
        assert (d[side]-ref[side]).abs().max()<1.e-7
    for metric in ['clean_tv','true_address','true_gate','mass']:
        d[metric]=(d['wrap_'+metric]+d['clip_'+metric])/2
    print(d.groupby(level='k')[['clean_tv','true_address','true_gate','mass']].mean().to_string())
    for key in ['clean_tv','true_address','true_gate','mass']:
        w=d[key].unstack()
        print(key,'seeds with k=2 below k=9',int((w[2]<w[9]).sum()),'ties',int((w[2]==w[9]).sum()))


if __name__=='__main__':
    if '--train' in sys.argv:
        grid.evaluate=evaluate
        grid.training=training
        with get_context('fork').Pool(7) as pool:
            rows=pool.map(grid.run,product(grid.SEEDS,[2,9,10]),chunksize=1)
        frame=pd.DataFrame(rows).rename(columns={'policy':'k'})
        report(frame)
        frame.to_csv('intervene.csv',index=False,float_format='%.12g')
    else:
        report(pd.read_csv('intervene.csv'))
