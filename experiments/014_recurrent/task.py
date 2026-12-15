"""Backward evaluation of stochastic programs with terminal reward supervision."""
from typing import NamedTuple
import torch
import torch.nn.functional as F

D = 12

class Batch(NamedTuple):
    keys: torch.Tensor        # b n d
    pointers: torch.Tensor    # t b n 2d
    features: torch.Tensor    # t b n 2 (local preference, instruction)
    reward: torch.Tensor      # b n
    rank: torch.Tensor        # b n
    edges: torch.Tensor       # t b n 2 (teacher only)
    probs: torch.Tensor       # t b n 2 (teacher only)
    truth: torch.Tensor       # b n (individual returns)


def solve(reward, edges, probs):
    h = reward
    for j in reversed(range(len(edges))):
        targets = h.gather(1, edges[j].flatten(1)).view_as(probs[j])
        h = (targets * probs[j]).sum(-1)
    return h


def draw(gen, b, n, depth, graph='regular'):
    keys = F.normalize(torch.randn(b,n,D,generator=gen), dim=-1)
    instruction = torch.randint(2,(depth,b,1),generator=gen).float()*2-1
    x = torch.randn(b,n,generator=gen)
    features = torch.stack([x.expand(depth,-1,-1),instruction.expand(-1,-1,n)],-1)
    w = .5 + .325*instruction + .15*x.tanh()
    probs = torch.stack([w,1-w],-1)
    z = torch.randint(2,(b,n),generator=gen).float()*2-1
    rank = torch.rand(b,n,generator=gen).argsort(-1)
    src, dst = torch.rand(2,depth,b,n,generator=gen).argsort(-1)
    offset = torch.randint(1,n,(depth,b,1),generator=gen)
    ix = torch.stack([src, (src+offset)%n],dim=-1)
    edges = dst.gather(2,ix.flatten(2)).view(depth,b,n,2)
    if graph == 'repeat':
        edges = edges[:1].expand_as(edges)
    elif graph == 'iid':
        edges = torch.randint(n,edges.shape,generator=gen)
    elif graph in ('ring','clip'):
        ix = torch.arange(n)[:,None] + torch.tensor([1,-1])
        ends = ix%n if graph=='ring' else ix.clamp(0,n-1)
        edges = ends.expand_as(edges)
    elif graph != 'regular':
        raise ValueError(graph)
    codes = keys[torch.arange(b)[None,:,None,None],edges].flatten(3)
    return Batch(keys,codes,features,z,rank,edges,probs,solve(z,edges,probs))


def pooling(rank,k):
    return (rank<k).float()/k
