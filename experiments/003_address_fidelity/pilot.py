import json, time, argparse
from pathlib import Path
import torch
from torch import nn
import torch.nn.functional as F

torch.set_num_threads(1)
N,D,B,STEPS=16,24,96,500
DEPTHS=(1,4,8,16,32,64)

def batch(g,b,depth,kind='perm'):
    p=torch.rand(b,N,generator=g).argsort(1) if kind=='perm' else torch.randint(N,(b,N),generator=g)
    s=torch.randint(N,(b,),generator=g); y=s; ys=[]
    for _ in range(depth):
        y=p.gather(1,y[:,None]).squeeze(1); ys.append(y)
    return p,s,torch.stack(ys,1)

class Core(nn.Module):
    def __init__(self,mode):
        super().__init__(); self.mode=mode
        self.emb=nn.Embedding(N,D); self.q=nn.Linear(D,D); self.k=nn.Linear(D,D); self.v=nn.Linear(D,D)
        self.o=nn.Linear(D,D); self.ff=nn.Sequential(nn.Linear(D,2*D),nn.GELU(),nn.Linear(2*D,D)); self.norm=nn.LayerNorm(D); self.norm2=nn.LayerNorm(D); self.read=nn.Linear(D,N)
    def forward(self,p,s,depth):
        x=self.emb(s); k=self.k(self.emb.weight); v=self.v(self.emb(p)); out=[]
        for _ in range(depth):
            a=(self.q(x)@k.T/D**.5).softmax(-1); z=self.o(torch.bmm(a[:,None,:],v).squeeze(1)); x=self.norm(z+x if self.mode=='residual' else z); x=self.norm2(x+self.ff(x)); out.append(self.read(x))
        return torch.stack(out,1)

def run(seed,mode,loss,train_kind="perm", aligned=False):
    torch.manual_seed(seed); m=Core(mode)
    if aligned:
        with torch.no_grad():
            m.k.weight.copy_(m.q.weight); m.k.bias.copy_(m.q.bias)
    opt=torch.optim.AdamW(m.parameters(),lr=.003); g=torch.Generator().manual_seed(100+seed)
    for i in range(STEPS):
        depth=1+i%4; p,s,y=batch(g,B,depth,train_kind); z=m(p,s,depth)
        l=F.cross_entropy(z.flatten(0,1),y.flatten()) if loss=='dense' else F.cross_entropy(z[:,-1],y[:,-1]); opt.zero_grad(); l.backward(); opt.step()
    m.eval(); result={}
    with torch.no_grad():
        for kind in ('perm','random'):
            g=torch.Generator().manual_seed(9000); p,s,y=batch(g,1024,max(DEPTHS),kind); pred=m(p,s,max(DEPTHS)).argmax(-1); ok=pred==y
            result[kind]={str(d):{'acc':float(ok[:,d-1].float().mean()),'prefix':float(ok[:,:d].all(1).float().mean())} for d in DEPTHS}
    return result,sum(p.numel() for p in m.parameters())

def initialization():
    rows={}
    for aligned in (False,True):
        values=[]
        for seed in range(10):
            torch.manual_seed(seed); m=Core('residual')
            with torch.no_grad():
                if aligned:
                    m.k.weight.copy_(m.q.weight); m.k.bias.copy_(m.q.bias)
                a=(m.q(m.emb.weight)@m.k(m.emb.weight).T/D**.5).softmax(-1)
                values.append({'mass':a.diag().mean().item(),'argmax':(a.argmax(-1)==torch.arange(N)).float().mean().item()})
        rows[str(aligned)]=values
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--group',choices=['base','random','aligned','init','all'],default='all')
    args=parser.parse_args(); start=time.monotonic()
    groups={
        'base':[(m,l,'perm',False,10) for m in ('residual','overwrite') for l in ('final','dense')],
        'random':[(m,'dense','random',False,5) for m in ('residual','overwrite')],
        'aligned':[('residual',l,'perm',True,10) for l in ('dense','final')]
    }
    if args.group in ('init','all'):
        print(json.dumps(initialization(),indent=2))
    for group,configs in groups.items():
        if args.group not in (group,'all'): continue
        out={}
        for mode,loss,kind,aligned,num in configs:
            key=mode+'_'+loss; out[key]=[]
            for seed in range(num):
                r,n=run(seed,mode,loss,kind,aligned); out[key].append(r)
                print(group,key,seed,n,[round(r['perm'][str(d)]['acc'],3) for d in DEPTHS],flush=True)
            Path(__file__).with_name(group+'_results.json').write_text(json.dumps(out,indent=2)+'\n')
    print('seconds',time.monotonic()-start,flush=True)
