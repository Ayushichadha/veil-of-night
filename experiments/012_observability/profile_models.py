"""One CPU forward pass. Profiler FLOPs cover supported operators only."""
from study import Router, sample, TRAIN, t
from vector import Vector
from torch.profiler import profile, ProfilerActivity
args = sample(t.Generator().manual_seed(2),TRAIN,32,10,4,'regular')[:4]
with t.inference_mode():
    for mode in ('direct','attention','mix2','mix5','pooled','vector'):
        t.manual_seed(2)
        net = Vector() if mode=='vector' else Router(mode)
        net(*args)
        with profile(activities=[ProfilerActivity.CPU],with_flops=True,
                     record_shapes=True,profile_memory=True) as prof:
            out = net(*args)
        print(mode,sum(e.flops or 0 for e in prof.events()),
              sum(max(e.self_cpu_memory_usage,0) for e in prof.events()))
        del out
