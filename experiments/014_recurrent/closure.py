"""Post-hoc exact error accounting for vector recurrence on state.py panels."""
from itertools import product
from multiprocessing import get_context
import pandas as pd
import torch
from state import train,SEEDS
from probe import sample


def update(net,h,keys,ptr,feat):
    # Reconstruct exactly one block, and verify against models.py below.
    b,n,d=h.shape
    def heads(t):
        return t.reshape(b,n,net.heads,-1).transpose(1,2)
    q=heads(net.q(ptr))
    k=heads(net.k(keys))
    att=(q@k.transpose(-1,-2)).softmax(-1)
    h=h+net.mix((att@heads(net.value(h))).transpose(1,2).reshape(b,n,d))
    return h+net.ff(h+net.fea(feat))


def sq(x):
    return x.double().square().mean().item()


@torch.no_grad()
def decompose(net,x):
    h=net.inp(x.reward[...,None])
    y=actual=x.reward
    carry=torch.zeros_like(y)
    local=torch.zeros_like(y)
    rows=[]
    for step,j in enumerate(reversed(range(len(x.edges))),1):
        def teacher(z):
            return (z.gather(1,x.edges[j].flatten(1)).view_as(x.probs[j])*x.probs[j]).sum(-1)
        def scalar(z):
            return net(x.keys,x.pointers[j:j+1],x.features[j:j+1],z)
        h=update(net,h,x.keys,x.pointers[j],x.features[j])
        value=net.read(h).squeeze(-1)
        projected=scalar(y)
        defect=value-projected
        fit=projected-teacher(y)
        carry=teacher(carry)+defect
        local=teacher(local)+fit
        target_one=scalar(actual)
        actual=teacher(actual)
        error=value-actual
        residual=float((error-carry-local).abs().max())
        assert residual<2.e-5
        rows.append(dict(step=step,mse=sq(error),hidden=sq(carry),scalar=sq(local),
                         cross=2*float((carry.double()*local.double()).mean()),
                         hidden_step=sq(defect),scalar_step=sq(fit),teacher_input=sq(target_one-actual),
                         identity_error=residual))
        y=value
    torch.testing.assert_close(y,net(*x[:4]))
    return rows


@torch.no_grad()
def chunks(net,x):
    out={}
    for block in [1,2,3,4,6,12]:
        h=x.reward
        for end in range(12,0,-block):
            h=net(x.keys,x.pointers[end-block:end],x.features[end-block:end],h)
        out[str(block)]=sq(h-x.truth)
    return out


def run(seed):
    net=train(seed,'vector')
    panels,_=sample(seed,n=24,stream=990000,make_basis=False)
    terms=[]
    periods=[]
    for graph,x in panels:
        terms.extend(dict(seed=seed,graph=graph,**row) for row in decompose(net,x))
        periods.append(dict(seed=seed,graph=graph,**chunks(net,x)))
    print(seed,flush=True)
    return terms,periods


def report(df,periods):
    ref=pd.read_csv('state.csv').query('train=="vector" and d==12')
    assert len(df)==384 and len(periods)==32
    assert not df.duplicated(['seed','graph','step']).any()
    assert df.identity_error.max()<2.e-5
    assert (df.mse-df.hidden-df.scalar-df.cross).abs().max()<1.e-5
    for col,mode in [('1','scalar'),('12','vector')]:
        paired=periods.merge(ref[ref.test==mode],on=['seed','graph'],validate='one_to_one')
        assert len(paired)==32
        delta=(paired[col]-paired.mse).abs().max()
        print('maximum replay difference',mode,delta)
        assert delta<1.e-5
    print(df.groupby('step').mean(numeric_only=True).drop(columns='seed').round(6).to_string())
    print(periods.drop(columns='seed').groupby('graph').mean())


if __name__=='__main__':
    import sys
    if '--train' in sys.argv:
        with get_context('fork').Pool(7) as pool:
            runs=pool.map(run,SEEDS,chunksize=1)
        df,periods=[pd.DataFrame(sum(xs,[])) for xs in zip(*runs)]
        report(df,periods)
        df.to_csv('closure.csv',index=False,float_format='%.12g')
        periods.to_csv('chunks.csv',index=False,float_format='%.12g')
    else:
        report(pd.read_csv('closure.csv'),pd.read_csv('chunks.csv'))
