"""All learned forward paths take only keys, two pointers, features and rewards."""
import math
import torch
from torch import nn
import torch.nn.functional as F
from task import D


class Loop(nn.Module):
    """Recurrent self-attention with a free vector state and injected node context."""
    def __init__(self, width=48, heads=3):
        super().__init__()
        self.heads=heads
        self.reward=nn.Linear(1,width)
        self.context=nn.Linear(3*D+2,width)
        self.norm=nn.LayerNorm(width)
        self.qkv=nn.Linear(width,3*width)
        self.mix=nn.Linear(width,width)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,width*2),
                              nn.GELU(),nn.Linear(width*2,width))
        self.read=nn.Linear(width,1)

    def forward(self,keys,codes,features,reward,scale=1.):
        h=self.reward(reward[...,None])
        b,n,d=h.shape
        for j in reversed(range(len(codes))):
            c=self.context(torch.cat((keys,codes[j],features[j]),-1))
            q,k,v=self.qkv(self.norm(h+c)).reshape(b,n,3,self.heads,-1).permute(2,0,3,1,4)
            a=(q@k.transpose(-2,-1)*(scale/math.sqrt(q.size(-1)))).softmax(-1)
            h=h+self.mix((a@v).transpose(1,2).reshape(b,n,d))
            h=h+self.ff(h+c)
        return self.read(h).squeeze(-1)


class Reader(nn.Module):
    """Two learned attention heads with a scalar value stream and a local MLP."""
    def __init__(self):
        super().__init__()
        self.q=nn.Linear(2*D,2*D,bias=False)
        self.k=nn.Linear(D,2*D,bias=False)
        self.ff=nn.Sequential(nn.Linear(5,64),nn.GELU(),nn.Linear(64,1))

    def forward(self,keys,codes,features,reward,scale=1.):
        b,n,_=keys.shape
        k=self.k(keys).view(b,n,2,D).transpose(1,2)
        h=reward
        for j in reversed(range(len(codes))):
            q=self.q(codes[j]).view(b,n,2,D).transpose(1,2)
            a=(q@k.transpose(-1,-2)*scale).softmax(-1)
            values=(a@h[:,None,:,None]).squeeze(-1).transpose(1,2)
            h=h+self.ff(torch.cat([h[...,None],values,features[j]],-1)).squeeze(-1)
        return h


MODELS={'loop':Loop,'reader':Reader}


class SplitLoop(nn.Module):
    """Attention on address inputs. Values, recurrent dynamics and readout learned."""
    def __init__(self,width=32,heads=2,mode='split'):
        super().__init__()
        self.mode=mode
        self.heads=heads
        self.inp=nn.Linear(1,width)
        self.q=nn.Linear(2*D,width,bias=False)
        self.k=nn.Linear(D,width,bias=False)
        self.value=nn.Linear(width,width)
        self.mix=nn.Linear(width,width)
        self.fea=nn.Linear(2,width)
        self.ff=nn.Sequential(nn.LayerNorm(width),nn.Linear(width,2*width),
                              nn.GELU(),nn.Linear(2*width,width))
        self.read=nn.Linear(width,1)

    def forward(self,keys,codes,features,reward,scale=1.):
        h=self.inp(reward[...,None])
        b,n,d=h.shape
        def heads(x):
            return x.reshape(b,n,self.heads,-1).transpose(1,2)
        k=heads(self.k(keys))
        for j in reversed(range(len(codes))):
            q=heads(self.q(codes[j]))
            a=(q@k.transpose(-1,-2)*scale).softmax(-1)
            v=heads(self.value(h))
            h=h+self.mix((a@v).transpose(1,2).reshape(b,n,d))
            h=h+self.ff(h+self.fea(features[j]))
        return self.read(h).squeeze(-1)


MODELS.update(split=SplitLoop)


class Aligned(SplitLoop):
    """Initialize each query head in the key basis. All projections are then free."""
    def __init__(self):
        super().__init__()
        with torch.no_grad():
            self.k.weight.mul_(2.5)
            self.q.weight.mul_(.25)
            for j,k in enumerate(self.k.weight.chunk(2)):
                self.q.weight[j*len(k):(j+1)*len(k),j*D:(j+1)*D].add_(k)


MODELS.update(aligned=Aligned)
