"""Independent checks of the collision formula and finite-depth claims. NumPy only."""
from itertools import permutations, product
import numpy as np


def kernel(g,h):
    n = len(g)
    v = np.sum((g-g.mean(0))*(h-h.mean(0)))/n
    lam = (n*(g.mean(0)@h.mean(0))-1)/(n-1)+(1-1/(n-1)**2)*v
    return v,lam


def risk(g,h,d):
    def moment(a,b):
        v,lam = kernel(a,b)
        return v/(len(a)-1)*sum(lam**k for k in range(d))
    return moment(g,g)+moment(h,h)-2*moment(g,h)


def matrices(g):
    n,r = g.shape
    # Full ensemble of cyclic maps under independent row/column reindexing.
    for src,dst,off in product(permutations(range(n)),permutations(range(n)),
                               permutations(range(n),r)):
        m = np.array(dst)[(np.array(src)[:,None]+off)%n]
        a = np.zeros((n,n))
        a[np.arange(n)[:,None],m] = g
        yield a


def exact(g,h,d):
    # Propagate the full second moment without reducing to two collision states.
    n = len(g)
    p = np.r_[np.ones(n),-np.ones(n)] / n
    moment = np.outer(p,p)
    z = np.zeros((n,n))
    ops = np.array([np.block([[a,z],[z,b]]) for a,b in zip(matrices(g),matrices(h))])
    for _ in range(d):
        moment = (ops.transpose(0,2,1)@moment@ops).mean(0)
    eye = np.vstack([np.eye(n)]*2)
    return np.trace(eye.T@moment@eye)


def check():
    rng = np.random.default_rng(930)
    gaps = []
    for n,r in [(2,2),(3,2),(3,3),(4,3)]:
        g,h = rng.dirichlet(np.ones(r),(2,n))
        for d in [1,2,4,8]:
            gaps.append(abs(exact(g,h,d)-risk(g,h,d)))
    assert max(gaps)<1.e-11
    print('16 enumerated expectations, max discrepancy',max(gaps))
    for n,r in [(2,2),(3,2),(3,3),(4,3)]:
        g,h = rng.dirichlet(np.ones(r),(2,n))
        delta = g-h
        beta = 1-2*r/(n*(r-1))
        shared = n*np.sum(delta.mean(0)**2)
        centered = np.sum((delta-delta.mean(0))**2)
        expected = ((1-beta)*shared+(1+beta/(n-1))*centered)/n**2
        errors = []
        for i,k in product(range(n),range(1,r)):
            shifted = delta.copy()
            shifted[i] = np.roll(delta[i],k)
            errors.extend(np.sum(a.mean(0)**2,axis=0) for a in matrices(shifted))
        assert abs(np.mean(errors)-expected)<1.e-12
    print('4 single-edit expectations verified')
    for i in range(2000):
        n = rng.integers(2,33)
        r = rng.integers(2,n+1)
        g,h = rng.dirichlet(np.ones(r),(2,n))
        v = kernel(g,g)[0]
        delta = g-h
        avg = delta.mean(0)
        c = kernel(delta,delta)[0]
        assert abs(risk(g,h,1)-c/(n-1))<1.e-12
        two = risk(g,h,2)
        assert two>=max(c/(n-1),n*v*(avg@avg)/(2*(n-1)**2))-1.e-12
        assert risk(g,h,16)>=two-1.e-12
        g = .6*g+.4/r
        b = rng.dirichlet(np.ones(r))*.4-.4/r
        assert abs(risk(g,g+b,2)-n*kernel(g,g)[0]*(b@b)/(n-1)**2)<1.e-12
    print('2000 random pairs passed')
    g = np.array([[.8,.2],[.4,.6]])
    h = np.array([[.64,.36],[.64,.36]])
    p = np.ones(2)/2
    assert np.allclose(p@g@g,p@h@h) and risk(g,h,2)>0
    print('fixed-map counterexample verified')


if __name__=='__main__':
    check()
