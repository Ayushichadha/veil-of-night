import json, argparse, sys
from pathlib import Path
import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'003_address_fidelity'))
from pilot import Core, batch, N,D,B,STEPS,DEPTHS

class RoleCore(Core):
    def __init__(self, seed, init):
        super().__init__('residual')
        g=torch.Generator().manual_seed(500+seed)
        u,_,v=torch.linalg.svd(torch.randn(D,D,generator=g))
        self.register_buffer('rot',u@v)
        with torch.no_grad():
            if init=='naive': self.k.weight.copy_(self.q.weight); self.k.bias.copy_(self.q.bias)
            if init=='compensated': self.k.weight.copy_(self.q.weight@self.rot); self.k.bias.copy_(self.q.bias)
    def forward(self,p,s,depth):
        x=self.emb(s); k=self.k(self.emb.weight@self.rot); v=self.v(self.emb(p)); out=[]
        for _ in range(depth):
            a=(self.q(x)@k.T/D**.5).softmax(-1); z=self.o(torch.bmm(a[:,None,:],v).squeeze(1)); x=self.norm(z+x); x=self.norm2(x+self.ff(x)); out.append(self.read(x))
        return torch.stack(out,1)

def trial(seed,init):
    torch.manual_seed(seed); m=RoleCore(seed,init)
    with torch.no_grad():
        a=(m.q(m.emb.weight)@m.k(m.emb.weight@m.rot).T/D**.5).softmax(-1)
        addr=float((a.argmax(-1)==torch.arange(N)).float().mean()); mass=float(a.diag().mean())
    opt=torch.optim.AdamW(m.parameters(),lr=.003); g=torch.Generator().manual_seed(100+seed)
    for i in range(STEPS):
        depth=1+i%4; p,s,y=batch(g,B,depth); z=m(p,s,depth)
        l=F.cross_entropy(z[:,-1],y[:,-1]); opt.zero_grad(); l.backward(); opt.step()
    result={'addr':addr,'mass':mass}
    with torch.no_grad():
        for kind in ('perm','random'):
            g=torch.Generator().manual_seed(9001); p,s,y=batch(g,1024,max(DEPTHS),kind); ok=m(p,s,max(DEPTHS)).argmax(-1)==y
            result[kind]={str(d):{'acc':float(ok[:,d-1].float().mean()),'prefix':float(ok[:,:d].all(1).float().mean())} for d in DEPTHS}
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('init',choices=['independent','naive','compensated']);args=p.parse_args()
    out=[]
    for seed in range(10,15):
        r=trial(seed,args.init);out.append(r);print(seed,r['addr'],r['perm']['64'],r['random']['64'],flush=True)
    Path(__file__).with_name('role_'+args.init+'.json').write_text(json.dumps(out,indent=2)+'\n')
