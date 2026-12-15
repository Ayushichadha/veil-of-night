"""Deterministic small tests of signed operator reconstruction and release noise."""
import torch
from scipy.linalg import hadamard
from itertools import product
from objective import loss,queries,weight
from probe import simplex


def verify():
    torch.manual_seed(214)
    for n in (2,4,8):
        pred=torch.randn(n,n,dtype=torch.float64)
        p=pred.softmax(1)
        h=torch.tensor(hadamard(n),dtype=torch.float64)
        signs=torch.tensor(list(product([-1.,1.],repeat=n)),dtype=torch.float64)
        basis=signs[:,:,None]*h
        def f(x):
            return (pred@x).tanh()+.01*x.square()
        fit=f(basis)@basis.transpose(1,2)/n
        fn=lambda x:x.square().sum(dim=(-2,-1))
        torch.testing.assert_close(fn(fit-p),fn(f(basis)-p@basis)/n)
        torch.testing.assert_close(fn(fit-p).mean(),fn(f(signs.T)-p@signs.T)/len(signs))
        assert (fn(simplex(fit)-p)<=fn(fit-p)+1.e-10).all()
    for n,k,s in [(10,9,1),(4,3,1),(10,5,5),(10,1,1)]:
        x=torch.randn(1,n,dtype=torch.float64).expand(4,-1)
        p=queries(torch.arange(n).expand(4,-1),k,s).double()
        eps=torch.tensor(list(product([-1.,1.],repeat=2)),dtype=torch.float64)
        a=loss(x,p,eps,True,k,s)
        b=loss(x,p,eps*0,True,k,s)
        assert abs(a-b-(1+weight(n,k,s))/2)<1.e-10
    print('Signed operator reconstruction, projection and release noise checks passed')


if __name__=='__main__':
    verify()
