"""Frozen group labels on CMUdict pronunciations without stress markers."""
from itertools import product
from multiprocessing import get_context
from pathlib import Path
import re
import sys

import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

from objective import queries, release, loss, weight

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'013_generalization'))
from sequences import archive, holdout

torch.set_num_threads(1)
SEEDS=range(6400,6412)
ARMS=['raw','balanced','uniform','single','all','softmax']
assert weight(4,3,1)==13


def data():
    with archive('cmudict') as z:
        lines=z.read('cmudict/data/cmudict.dict').decode().splitlines()
        vocab={s.split()[0]:i+1 for i,s in enumerate(
            z.read('cmudict/data/cmudict.phones').decode().splitlines())}
    seen=set()
    splits=[[],[]]
    group=[set(),set()]
    for line in lines:
        w,*tokens=line.split('#')[0].split()
        w=re.sub(r'\(\d+\)$','',w)
        if w in seen:
            continue
        seen.add(w)
        pos=[i for i,t in enumerate(tokens) if t[-1].isdigit()]
        if len(pos)!=4 or len(tokens)>16:
            continue
        base=tuple(t.rstrip('012') for t in tokens)
        assert all(not any(c.isdigit() for c in tok) for tok in base)
        index=int(holdout(' '.join(base).encode()))
        group[index].add(base)
        phone=[vocab[t] for t in base]+[0]*(16-len(tokens))
        label=[float(tokens[j].endswith('1')) for j in pos]
        splits[index].append((phone,pos,label))
    assert not group[0]&group[1]
    parts=[tuple(torch.tensor(col) for col in zip(*rows)) for rows in splits]
    for i,(_,_,y) in enumerate(parts):
        print('partition',i,'words',len(y),'unique inputs',len(group[i]),
              'single stress',int((y.sum(1)==1).sum()),flush=True)
    return len(vocab)+1,*parts


class Stress(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.embed=nn.Embedding(n,24,padding_idx=0)
        self.pos=nn.Parameter(torch.randn(16,24)*.25)
        self.norm=nn.LayerNorm(24)
        self.qkv=nn.Linear(24,72)
        self.mix=nn.Linear(24,24)
        self.ff=nn.Sequential(nn.LayerNorm(24),nn.Linear(24,48),nn.GELU(),nn.Linear(48,24))
        self.out=nn.Linear(24,1)

    def forward(self,phones,positions):
        h=self.embed(phones)+self.pos
        mask=(phones!=0)[:,None,None,:]
        for _ in range(2):
            q,k,v=self.qkv(self.norm(h)).reshape(len(h),16,3,3,8).permute(2,0,3,1,4)
            a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
            h=h+self.mix(a.transpose(1,2).reshape(h.shape))
            h=h+self.ff(h)
        return self.out(h).squeeze(-1).gather(1,positions)


def score(out,y):
    acc=(out.argmax(1)==y.argmax(1)).float()[y.sum(1)==1].mean()
    return dict(mse=float((out-y).square().mean()),accuracy=float(acc),
                count_mse=float((out.sum(1)-y.sum(1)).square().mean()))


def labels(rank,y,arm):
    # After this call the trainer uses only the two releases, except for 'all'.
    if arm=='all':
        return None,y
    p=queries(rank,3,1)
    if arm=='single':
        p=1-3*p
    if arm=='uniform':
        p=torch.full_like(p,.25)
    return p,release(p,y)


def run(job):
    seed,arm=job
    vocab,train,test=DATA
    gen=torch.Generator().manual_seed(210000+seed)
    torch.manual_seed(seed)
    net=Stress(vocab)
    opt=torch.optim.AdamW(net.parameters(),lr=.003)
    phones,pos,y=train
    rank=torch.rand(len(phones),4,generator=gen).argsort(-1)
    p,target=labels(rank,y,arm)
    def predict(x,i):
        logits=net(x,i)
        return logits.softmax(-1) if arm=='softmax' else logits.sigmoid()
    for epoch in range(10):
        for ix in torch.randperm(len(phones),generator=gen).split(128):
            out=predict(phones[ix],pos[ix])
            if arm=='all':
                value=(out-target[ix]).square().mean()
            else:
                value=loss(out,p[ix],target[ix],arm=='balanced',3,1)
            opt.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
            opt.step()
    net.eval()
    with torch.no_grad():
        tq,ti,ty=test
        out=torch.cat([predict(a,b) for a,b in zip(tq.split(128),ti.split(128))])
        result=score(out,ty)
        prior=score(y.mean(0).expand_as(ty),ty)
    print(seed,arm,round(result['mse'],6),round(result['accuracy'],5),flush=True)
    return dict(seed=seed,arm=arm,n_train=len(y),n_test=len(ty),
                n_single_test=int((ty.sum(1)==1).sum()),**result,
                **{'prior_'+k:v for k,v in prior.items()})


if __name__=='__main__':
    DATA=data()
    with get_context('fork').Pool(7) as pool:
        rows=pool.map(run,product(SEEDS,ARMS),chunksize=1)
    df=pd.DataFrame(rows)
    df.to_csv('stress.csv',index=False,float_format='%.10g')
    print(df.groupby('arm')[['mse','accuracy','count_mse','prior_mse','prior_accuracy']].mean())
