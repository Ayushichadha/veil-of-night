import torch, json, time, argparse
from torch import nn
from torch.nn import functional as F
from pathlib import Path
torch.set_num_threads(1)
N,R,D,B,STEPS=12,3,24,64,350
DEPTHS=(1,4,8,16,32)

def batch(g,b,t,schedule,kind='perm'):
    p=torch.rand(b,R,N,generator=g).argsort(-1) if kind=='perm' else torch.randint(N,(b,R,N),generator=g)
    s=torch.randint(N,(b,),generator=g)
    if schedule=='same': ops=torch.randint(R,(b,1),generator=g).expand(b,t)
    elif schedule=='alternate': ops=(torch.randint(R,(b,1),generator=g)+torch.arange(t)[None,:])%R
    else: ops=torch.randint(R,(b,t),generator=g)
    y=s; ys=[]; i=torch.arange(b)
    for j in range(t):
        y=p[i,ops[:,j],y];ys.append(y)
    return p,s,ops,torch.stack(ys,1)

class Core(nn.Module):
    def __init__(self,mode):
        super().__init__();self.mode=mode
        self.emb=nn.Embedding(N,D);self.rel=nn.Embedding(R,D)
        self.q=nn.Linear(D,D);self.k=nn.Linear(D,D);self.qr=nn.Linear(D,D);self.kr=nn.Linear(D,D)
        self.v=nn.Linear(D,D);self.o=nn.Linear(D,D);self.n1=nn.LayerNorm(D);self.n2=nn.LayerNorm(D)
        self.ff=nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D));self.read=nn.Linear(D,N)
        with torch.no_grad():
            self.k.load_state_dict(self.q.state_dict());self.kr.load_state_dict(self.qr.state_dict())
    def forward(self,p,s,ops):
        x=self.emb(s);kn=self.k(self.emb.weight);kr=self.kr(self.rel.weight);v=self.v(self.emb(p));out=[];mass=[]
        for t in range(ops.shape[1]):
            qn=self.q(x);qr=self.qr(self.rel(ops[:,t]))
            if self.mode=='joint': score=torch.einsum('bd,rnd->brn',qn+qr,kn[None,:,:]+kr[:,None,:])/D**.5
            else:
                score=((qn@kn.T)[:,None,:]+(qr@kr.T)[:,:,None])/D**.5
                if self.mode=='indexed': score=score.masked_fill(torch.arange(R)[None,:,None]!=ops[:,t,None,None],-torch.inf)
            a=score.flatten(1).softmax(-1).reshape_as(score)
            z=self.o(torch.einsum('brn,brnd->bd',a,v));x=self.n1(x+z);x=self.n2(x+self.ff(x));out.append(self.read(x))
            mass.append(a.sum(-1).gather(1,ops[:,t,None]).squeeze(1))
        return torch.stack(out,1),torch.stack(mass,1)

def run(seed,mode,schedule,steps):
    torch.manual_seed(seed);m=Core(mode);g=torch.Generator().manual_seed(1000+seed);opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for j in range(steps):
        p,s,ops,y=batch(g,B,1+j%4,schedule);z,_=m(p,s,ops);loss=F.cross_entropy(z[:,-1],y[:,-1]);opt.zero_grad();loss.backward();opt.step()
    results={};m.eval()
    with torch.no_grad():
        for kind in ('perm','random'):
            for sched in ('same','mixed','alternate'):
                p,s,ops,y=batch(torch.Generator().manual_seed(9007),512,32,sched,kind);z,mass=m(p,s,ops);ok=z.argmax(-1)==y
                results[kind+'_'+sched]={d:[float(ok[:,d-1].float().mean()),float(ok[:,:d].all(-1).float().mean()),float(mass[:,:d].mean())] for d in DEPTHS}
    return results,sum(x.numel() for x in m.parameters())
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--schedule',choices=['same','mixed'],default='same');parser.add_argument('--steps',type=int,default=STEPS);parser.add_argument('--seeds',type=int,default=4);parser.add_argument('--first',type=int,default=20);args=parser.parse_args();out={};start=time.monotonic()
    for mode in ('joint','split','indexed'):
        out[mode]=[]
        for seed in range(args.first,args.first+args.seeds):
            r,n=run(seed,mode,args.schedule,args.steps);out[mode].append(r);print(mode,seed,n,{k:[round(x,3) for x in v[32]] for k,v in r.items()},flush=True)
        Path(__file__).with_name(f'{args.schedule}_{args.first}_{args.steps}.json').write_text(json.dumps(out,indent=2))
    print('seconds',time.monotonic()-start)
