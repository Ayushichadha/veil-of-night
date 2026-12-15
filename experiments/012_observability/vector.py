"""A vector message model. No per-edge probability normalization or exact state updates."""
import torch as t
from torch import nn
import torch.nn.functional as F


class Vector(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(64,48), nn.GELU(),nn.Linear(48,5*6))
        self.init = nn.Parameter(t.ones(6))
        self.transition = nn.Linear(6,6,bias=False)
        self.readout = nn.Parameter(t.zeros(6))

    def forward(self,x,u,p,maps):
        b,n = p.shape
        features = F.softplus(self.enc(x).view(b,n,5,6))
        h = p[...,None]*F.softplus(self.init)
        for j in range(len(u)):
            idx = ((t.arange(5)-u[j,...,None])%5)[...,None].expand_as(features)
            messages = features.gather(2,idx)*h.unsqueeze(2)
            dest = maps[j].flatten(1).unsqueeze(-1).expand(-1,-1,6)
            agg = t.zeros_like(h).scatter_add(1,dest,messages.flatten(1,2))
            h = F.relu(self.transition(agg))+agg
            h = h / h.sum((1,2),keepdim=True).clamp_min(1.e-12)
        out = h @ F.softplus(self.readout)
        return out/out.sum(-1,keepdim=True),None
