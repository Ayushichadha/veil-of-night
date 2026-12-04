import sys,json, time
from pathlib import Path
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'007_compositional_fidelity'))
from pilot import Core,N,R,D,B,DEPTHS

def batch(g,b,t,kind):
    p=torch.rand(b,R,N,generator=g).argsort(-1) if kind=='perm' else torch.randint(N,(b,R,N),generator=g)
    s=torch.randint(N,(b,),generator=g);ops=torch.randint(R,(b,t),generator=g);y=s; ys=[];rels=[];i=torch.arange(b)
    for j in range(t):
        r=(ops[:,j]+y%R)%R;rels.append(r);y=p[i,r,y];ys.append(y)
    return p,s,ops,torch.stack(ys,1),torch.stack(rels,1)

class Conditional(Core):
    def forward(self,p,s,ops):
        x=self.emb(s);kn=self.k(self.emb.weight);kr=self.kr(self.rel.weight);v=self.v(self.emb(p));out=[];mass=[]
        for t in range(ops.shape[1]):
            qn=self.q(x);qr=self.qr(self.rel(ops[:,t]))
            if self.mode=='joint': score=torch.einsum('bd,rnd->brn',qn+qr,kn[None,:,:]+kr[:,None,:])/D**.5
            else:
                rq=qr+qn*qr if self.mode=='conditional' else qr
                score=((qn@kn.T)[:,None,:]+(rq@kr.T)[:,:,None])/D**.5
            a=score.flatten(1).softmax(-1).reshape_as(score);z=self.o(torch.einsum('brn,brnd->bd',a,v));x=self.n1(x+z);x=self.n2(x+self.ff(x));out.append(self.read(x));mass.append(a.sum(-1))
        return torch.stack(out,1),torch.stack(mass,1)

def run(seed,mode):
    torch.manual_seed(seed);m=Conditional(mode);g=torch.Generator().manual_seed(3000+seed);opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for j in range(700):
        p,s,ops,y,rel=batch(g,B,1+j%4,'perm');z,_=m(p,s,ops);loss=F.cross_entropy(z[:,-1],y[:,-1]);opt.zero_grad();loss.backward();opt.step()
    results={};m.eval()
    with torch.no_grad():
        for kind in ('perm','random'):
            p,s,ops,y,rel=batch(torch.Generator().manual_seed(9008),512,32,kind);z,mass=m(p,s,ops);ok=z.argmax(-1)==y;rs=mass.argmax(-1)==rel
            results[kind]={d:[float(ok[:,d-1].float().mean()),float(ok[:,:d].all(-1).float().mean()),float(rs[:,:d].float().mean())] for d in DEPTHS}
    return results
if __name__=='__main__':
    out={};start=time.monotonic()
    for mode in ('joint','split','conditional'):
        out[mode]=[]
        for seed in range(32,36):
            r=run(seed,mode);out[mode].append(r);print(mode,seed,{k:{d:[round(x,3) for x in v[d]] for d in (1,4,32)} for k,v in r.items()},flush=True)
        Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2))
    print('seconds',time.monotonic()-start)
