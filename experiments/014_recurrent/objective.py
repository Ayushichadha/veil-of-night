"""Train from two aggregate scalar releases from each program."""
import torch


def queries(rank, k, swap):
    n=rank.size(-1)
    assert 0<k<=n and 0<=swap<=min(k,n-k)
    # Draw two k-subsets with exactly k-swap common members.
    return torch.stack([rank<k, (rank>=swap)&(rank<k+swap)],1).float()/k


def release(p, values):
    return (p @ values.unsqueeze(-1)).squeeze(-1)


def weight(n,k,swap):
    assert swap>0
    q=(n-k)/(k*(n-1))
    return 1+2*(n-1)*k*k*(1-q)/(n*swap)


def loss(pred, p, target, corrected, k, swap):
    """Target has shape (batch, 2). No individual label enters."""
    errors=release(p,pred)-target
    a,b=errors.unbind(1)
    factor=weight(pred.shape[1],k,swap) if corrected else 1.
    return (((a+b)*.5).square()+factor*((a-b)*.5).square()).mean()
