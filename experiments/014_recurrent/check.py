"""Independent checks for task generation, risk, gradients, and equivariance."""
from itertools import combinations
import torch
import torch.nn.functional as F
from models import MODELS
from task import draw
from objective import weight, release, loss

torch.set_num_threads(1)


def exhaustive():
    total=0
    torch.manual_seed(301)
    for n in range(2,11):
        e=torch.randn(n,dtype=torch.float64,requires_grad=True)
        for k in range(1,n):
            all_sets=list(combinations(range(n),k))
            # Fix the first set, then exhaust ordered pairs by broadcasting.
            p=torch.zeros(len(all_sets),n,dtype=torch.float64)
            p.scatter_(1,torch.tensor(all_sets),1/k)
            overlap=(p@p.T*k*k).round()
            for s in range(1,min(k,n-k)+1):
                i,j=torch.where(overlap==k-s)
                both=torch.stack([p[i],p[j]],1)
                val=loss(e.expand(len(i),-1),both,torch.zeros(len(i),2),True,k,s)
                assert torch.allclose(val,e.square().mean(),atol=1e-12,rtol=1e-12)
                grad=torch.autograd.grad(val,e)[0]
                assert torch.allclose(grad,2*e.detach()/n,atol=1e-12,rtol=1e-12)
                total+=1
    print(total,'expected loss and gradient comparisons passed')


def task_check():
    torch.manual_seed(347)
    gen=torch.Generator().manual_seed(340)
    for graph in ['regular','iid','repeat','ring','clip']:
        x=draw(gen,7,11,4,graph)
        mat=(F.one_hot(x.edges,11)*x.probs.unsqueeze(-1)).sum(-2)
        direct=x.reward
        for p in reversed(mat):
            direct=(p@direct.unsqueeze(-1)).squeeze(-1)
        assert torch.allclose(direct,x.truth,atol=1e-6)
        assert torch.all(x.truth.abs()<=1.00001)
        if graph=='regular':
            assert torch.all(x.edges[:,:,:,0]!=x.edges[:,:,:,1])
            assert (x.edges.sort(2).values==torch.arange(11)[:,None]).all()
        perm=torch.randperm(11)
        for model in MODELS.values():
            net=model()
            raw=net(*x[:4])
            after=net(x.keys[:,perm],x.pointers[:,:,perm],x.features[:,:,perm],x.reward[:,perm])
            torch.testing.assert_close(raw[:,perm],after,atol=1e-5,rtol=1e-5)
    print('Teacher and node permutation checks passed')
    print({kind:sum(p.numel() for p in cls().parameters()) for kind,cls in MODELS.items()})
    print('nine-node weight',weight(10,9,1))


if __name__=='__main__':
    exhaustive()
    task_check()
