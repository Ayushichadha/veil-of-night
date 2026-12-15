"""Exploratory follow-up with fresh seeds. Only training targets use hidden labels."""
from study import (t, X, Y, R, S, TRAIN, TEST, Router, regular, move, shift,
                   time, csv, Path, itertools, argparse)


def data(gen, split, b, n, d, policy, h, groups, transfer=False):
    index = split[t.randint(len(split),(b,n),generator=gen)]
    x, y = X[index], Y[index]
    if groups == 2:
        y = y % 2
    g = h*(y[...,None]==S).float()+.4*(S==0).float()+(.6-h)/R
    u = t.randint(R,(d,b,1),generator=gen)
    masks = t.rand(b,n,generator=gen).argsort(-1)
    k = 4 if transfer or policy=='sparse' else n
    p = (masks<k).float()/k
    maps = regular(b*d,n,gen).view(d,b,n,R)
    rot = t.randint(1,R,(b,1),generator=gen)
    rotations = t.randint(R,(b,n),generator=gen)
    draws = t.rand(b,1,generator=gen)
    if transfer:
        maps = t.randint(n,maps.shape,generator=gen)
    elif policy == 'repeat':
        maps = maps[:1].expand_as(maps)
    elif policy.startswith('edit'):
        maps[-1] = shift(maps[-1],rot*(masks==0))
    elif policy == 'local':
        maps[-1] = shift(maps[-1],rotations)
    target = p
    for j in range(d):
        target = move(target,shift(g,u[j]),maps[j])
    if not transfer and policy.endswith('sample'):
        sample = (target.cumsum(1)<draws).sum(1).clamp_max(n-1)
        target = (sample[:,None]==t.arange(n)).float()
    return (x,u,p,maps),target,shift(g,u[0])


def run(model,policy,d,h,groups,seed,steps):
    gen = t.Generator().manual_seed(20000+seed)
    t.manual_seed(seed)
    net = Router(model)
    opt = t.optim.AdamW(net.parameters(),lr=.006,weight_decay=.001)
    records = []
    for step in range(1,steps+1):
        args,target,_ = data(gen,TRAIN,32,10,d,policy,h,groups)
        out,_ = net(*args)
        loss = 10*(out-target).square().sum(1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (300,1200,steps):
            with t.no_grad():
                rec = dict(model=model,policy=policy,depth=d,h=h,groups=groups,seed=seed,step=step)
                for is_shift in [False,True]:
                    test = t.Generator().manual_seed(30000+seed)
                    a,y,g = data(test,TEST,256,20,16 if is_shift else 1,'regular',h,groups,is_shift)
                    pred,gate = net(*a)
                    assert t.isfinite(pred).all() and (pred.sum(1)-1).abs().max()<1.e-4
                    rec['transfer' if is_shift else 'regular'] = (pred-y).abs().sum(-1).mean().item()/2
                    if not is_shift:
                        delta = gate-g
                        avg = delta.mean(1,keepdim=True)
                        rec.update(gate=delta.abs().sum(-1).mean().item()/2,
                                   common=avg.square().sum(-1).mean().item(),
                                   contrast=(delta-avg).square().sum(-1).mean().item())
                records.append(rec)
    path = Path('fresh')/f'{model}-{policy}-{d}-{h}-{groups}-{seed}.csv'
    with path.open('w') as f:
        w = csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    print(path,round(records[-1]['gate'],4),flush=True)


def tasks():
    for seed in range(530,540):
        for d,h,pol in itertools.product([1,2],[0.,.1,.55],['regular','edit']):
            yield 'direct',pol,d,h,5,seed,1200
        for d,pol in itertools.product([1,2],['local','sparse','regular-sample','edit-sample']):
            yield 'direct',pol,d,.55,5,seed,1200
        yield 'direct','repeat',2,.55,5,seed,1200
        for mode,groups in itertools.product(['mix2','mix5'],[2,5]):
            yield mode,'regular',2,.55,groups,seed,3600


if __name__=='__main__':
    from multiprocessing import get_context
    Path('fresh').mkdir(exist_ok=True)
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers',type=int,default=6)
    with get_context('fork').Pool(ap.parse_args().workers) as pool:
        pool.starmap(run,list(tasks()),chunksize=1)
