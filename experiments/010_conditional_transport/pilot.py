import numpy as np
R,N,B,T=3,12,1024,64
def run(seed,noise,temp,conditional):
    g=np.random.default_rng(seed)
    p=g.random((B,R,N)).argsort(-1)
    ops=g.integers(R,size=(B,T)); s=g.integers(N,size=B)
    truth=s.copy(); state=np.eye(N)[s]; prefix=np.ones(B,bool); row=np.arange(B)
    phase=np.exp(2j*np.pi*np.arange(N)/R); rel=np.exp(2j*np.pi*np.arange(R)/R)
    for t in range(T):
        r=(ops[:,t]+truth%R)%R; truth=p[row,r,truth]
        if conditional:
            scores=(phase[None,:,None]*rel[ops[:,t],None,None]*rel.conj()[None,None,:]).real
            scores=scores+noise*g.normal(size=(B,N,R))
        else:
            z=(state@phase)*rel[ops[:,t]]
            scores=(z[:,None]*rel.conj()).real+noise*g.normal(size=(B,R))
        a=scores*temp; a=np.exp(a-a.max(-1,keepdims=True)); a/=a.sum(-1,keepdims=True)
        nxt=np.zeros_like(state)
        for j in range(R):
            w=a[:,:,j] if conditional else a[:,j,None]
            np.add.at(nxt,(row[:,None],p[:,j,:]),state*w)
        state=nxt; ok=state.argmax(1)==truth; prefix &= ok
    return np.array([ok.mean(),prefix.mean(),state[row,truth].mean()])
if __name__=='__main__':
    for noise in (0,.2):
        for temp in (2,4,8):
            for conditional in (False,True):
                a=np.mean([run(s,noise,temp,conditional) for s in (91,92,93,94)],axis=0)
                print(noise,temp,conditional,a)
