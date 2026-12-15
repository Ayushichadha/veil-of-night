"""Independent small-system checks for fixed graphs, learned reliability and excited contrasts."""
import numpy as np
from itertools import combinations, permutations, product


def verify_fixed():
    rng=np.random.default_rng(13013)
    for n in (6,12,18):
        u=np.ones((n,n))/n
        v=(-1.)**np.arange(n)
        m=(np.eye(n)+np.roll(np.eye(n),1,axis=1))/2
        tri=np.kron(np.eye(n//3),(np.eye(3)+np.roll(np.eye(3),1,axis=1))/2)
        assert np.linalg.matrix_rank(m)==n-1 and np.allclose(m@v,0)
        assert np.isclose(np.linalg.svd(tri,compute_uv=False).min(),.5)
        # Nonconstant, strictly positive, unexcited P. P v is proportional to v.
        p=.4*np.eye(n)+.6*u
        b=np.zeros(n)
        b[:2]=[.2/n,-.2/n]
        for eps in (0.,.001,.01,.1,.5):
            alt=p.copy()
            alt[[0,1]]=alt[[1,0]]
            f=(1-eps)*p+eps*alt
            q=f+np.outer(v,b)
            assert q.min()>0 and np.allclose(q.sum(1),1)
            assert np.allclose(m@q,m@f)
            assert np.allclose(m@q@q-m@f@f,np.outer(m@f@v,b))
            design=np.vstack([m,m@f])
            assert (np.linalg.matrix_rank(design)==n)==(eps>0)
            if eps==0:
                for d in range(1,33):
                    assert np.allclose(m@np.linalg.matrix_power(q,d),m@np.linalg.matrix_power(f,d))
            else:
                recovered=np.linalg.lstsq(design,np.vstack([m@f,m@f@f]),rcond=None)[0]
                assert np.allclose(recovered,f)
        for _ in range(200):
            p,q=rng.dirichlet(np.ones(n),(2,n))
            d=rng.integers(2,6)
            design=np.vstack([m@np.linalg.matrix_power(p,i) for i in range(d)])
            e=np.stack([m@(np.linalg.matrix_power(p,i)-np.linalg.matrix_power(q,i))
                        for i in range(1,d+1)])
            error=np.linalg.norm(p-q)*np.linalg.svd(design,compute_uv=False).min()
            assert error<=(1+np.linalg.norm(q,2))*np.linalg.norm(e)+1.e-11
    print('Fixed graphs: 15 controlled systems and 600 sensitivity checks passed')


def risk(g,h,a,b,d):
    n=len(g)
    def cross(x,y,s):
        v=((x-x.mean(0))*(y-y.mean(0))).sum()/n
        lam=(n*x.mean(0)@y.mean(0)-1)/(n-1)+(1-(n-1)**-2)*v
        return s*v/(n-1)*sum((s*lam)**j for j in range(d))
    return cross(g,g,a*a)+cross(h,h,b*b)-2*cross(g,h,a*b)


def exact(g,h,a,b,d):
    n,r=g.shape
    def operator(weights,reliability,ix):
        q=np.full((n,n),(1-reliability)/n)
        q[np.arange(n)[:,None],ix]+=reliability*weights
        return q
    ops=[]
    for src,dst,off in product(permutations(range(n)),permutations(range(n)),
                               permutations(range(n),r)):
        ix=np.array(dst)[(np.array(src)[:,None]+off)%n]
        p=operator(g,a,ix)
        q=operator(h,b,ix)
        ops.append(np.block([[p,np.zeros_like(q)],[np.zeros_like(p),q]]))
    ops=np.array(ops)
    v=np.r_[np.ones(n),-np.ones(n)]/n
    moment=np.outer(v,v)
    for _ in range(d):
        moment=(ops.transpose(0,2,1)@moment@ops).mean(0)
    eye=np.vstack([np.eye(n)]*2)
    return np.trace(eye.T@moment@eye)


def verify_address():
    rng=np.random.default_rng(618)
    worst=0.
    for n,r in [(2,2),(3,2),(3,3),(4,3)]:
        g,h=rng.dirichlet(np.ones(r),(2,n))
        a,b=.56,.88
        alias=(a/b)*g+(1-a/b)/r
        for q in [h,alias]:
            for d in [1,2,5]:
                actual=exact(g,q,a,b,d)
                predicted=risk(g,q,a,b,d)
                worst=max(worst,abs(actual-predicted))
                assert worst<1.e-11
        assert abs(risk(g,alias,a,b,1))<1.e-12
        v=((g-g.mean(0))**2).sum()/n
        assert np.isclose(risk(g,alias,a,b,2),a*a*v*(a-b)**2*(n/r-1)/(n-1)**2)
        if n==r:
            assert abs(risk(g,alias,a,b,15))<1.e-12
    print('24 enumerated address risks, maximum discrepancy',worst)


def verify_sparse():
    # Destination renaming leaves the squared distance invariant.
    rng=np.random.default_rng(7183)
    n,r=4,3
    g,h=rng.dirichlet(np.ones(r),(2,n))
    diff=g-h
    common=np.broadcast_to(diff.mean(0),diff.shape)
    worst=0.
    for d in (diff,common,diff-common):
        b=d.mean(0)
        v=((d-b)**2).sum()/n
        for k in range(1,n+1):
            errors=[]
            for subset,src,offset in product(combinations(range(n),k),
                                             permutations(range(n)),
                                             permutations(range(n),r)):
                ix=(np.array(src)[:,None]+offset)%n
                p=np.zeros(n)
                p[list(subset)]=1/k
                delta=np.bincount(ix.ravel(),weights=(p[:,None]*d).ravel(),minlength=n)
                errors.append(delta@delta)
            q=(n-k)/(k*(n-1))
            prediction=q*(b@b)+(n/k-q)*v/(n-1)
            worst=max(worst,abs(np.mean(errors)-prediction))
    assert worst<1.e-12
    print('12 enumerated sparse-start risks, maximum discrepancy',worst)


def verify_weighted():
    # The input-side Gram matrix acts independently on each operation.
    # Compare exact permutation averaging with unequal, biased assignments.
    rng=np.random.default_rng(9235)
    for n in (3,4,5):
        perms=np.array(list(permutations(range(n))))
        for _ in range(40):
            p=rng.dirichlet(np.ones(n))
            q=(n*(p@p)-1)/(n-1)
            gram=(n*np.diag(p**2)-np.outer(p,p))/(n-1)
            family=gram[perms[:,:,None],perms[:,None,:]]
            average=family.mean(0)
            expected=(n*(p@p)-q)/(n*(n-1))
            assert np.allclose(np.linalg.eigvalsh(average),[q/n]+[expected]*(n-1))
            weights=rng.dirichlet(np.ones(len(perms))*.2)
            other=np.einsum('i,ijk->jk',weights,family)
            assert np.linalg.eigvalsh(other).min()<=q/n+1.e-12
            assert np.isclose(other.sum(),q)
    print('120 weighted-start tests of the minimax bound passed')


if __name__=='__main__':
    verify_fixed()
    verify_address()
    verify_sparse()
    verify_weighted()
