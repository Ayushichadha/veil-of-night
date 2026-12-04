"""Mixed recurrent dynamics: one-step system identification, not a transformer."""
import json
from pathlib import Path
import numpy as np

D, K, N, TEST, RUNS = 16, 8, 48, 128, 64
DEPTHS = (1, 8, 32, 128)

def orth(a):
    u, _, v = np.linalg.svd(a, full_matrices=False)
    return u @ v

def clip(a, cap=1.):
    u, s, v = np.linalg.svd(a, full_matrices=False)
    return (u * np.minimum(s, cap)) @ v

def split(a, basis, unit=True):
    b = basis.T @ a @ basis
    out = np.zeros_like(b)
    out[:K, :K] = orth(b[:K, :K]) if unit else clip(b[:K, :K])
    out[K:, K:] = clip(b[K:, K:])
    return basis @ out @ basis.T

def spectral(a, unit=False):
    # Eigenvalue clipping preserves nonorthogonal invariant directions.
    w, v = np.linalg.eig(a)
    mag = abs(w)
    scale = np.minimum(mag, 1.) / np.maximum(mag, 1e-12)
    if unit:
        # Magnitude threshold, not fixed rank: preserve conjugate pairs.
        scale = np.where(mag > .85, 1. / np.maximum(mag, 1e-12), scale)
    out = (v * (w * scale)) @ np.linalg.inv(v)
    assert np.max(abs(out.imag)) < 1e-8
    return out.real

def trial(seed, regime):
    rng = np.random.default_rng(seed)
    q = orth(rng.normal(size=(D, D)))
    p, r = (orth(rng.normal(size=(K,K))) for _ in range(2))
    b = np.zeros((D,D)); b[:K,:K] = p * (.97 if regime == 'damped' else 1.)
    b[K:,K:] = .7*r
    if regime == 'coupled':
        b[:K,K:] = .35*orth(rng.normal(size=(K,K)))
    a = q @ b @ q.T
    x = rng.normal(size=(N,D)); y = x@a + .15*rng.normal(size=(N,D))
    fit = np.linalg.solve(x.T@x + .1*np.eye(D), x.T@y)
    _, _, v = np.linalg.svd(fit)
    est = v.T
    models = {'ridge':fit, 'clip':clip(fit), 'orthogonal':orth(fit),
              'learned_split':split(fit,est), 'learned_split_soft':split(fit,est,False),
              'spectral_clip':spectral(fit), 'spectral_unit':spectral(fit,True),
              'oracle_split':split(fit,q), 'oracle_split_soft':split(fit,q,False)}
    z = rng.normal(size=(TEST,D)); truth = z.copy(); pred = {k:z.copy() for k in models}
    denom = np.mean(z*z); out = {}
    for t in range(1,max(DEPTHS)+1):
        truth = truth@a
        for k,m in models.items(): pred[k] = pred[k]@m
        if t in DEPTHS:
            out[t] = {k:float(np.mean((s-truth)**2)/denom) for k,s in pred.items()}
    return out

def main():
    out={}
    for regime in ('matched','damped','coupled'):
        runs=[trial(i,regime) for i in range(RUNS)]
        out[regime]={}
        for t in DEPTHS:
            out[regime][t]={}
            for k in runs[0][t]:
                v=np.array([r[t][k] for r in runs]); delta=v-np.array([r[t]['clip'] for r in runs])
                out[regime][t][k]={'median':float(np.median(v)), 'mean':float(v.mean()), 'wins_vs_clip':int(np.sum(delta<0)), 'mean_paired_delta_vs_clip':float(delta.mean())}
    Path(__file__).with_name('results.json').write_text(json.dumps(out,indent=2)+'\n')
    for regime, values in out.items():
        print(regime)
        for t, methods in values.items():
            print(t, ' '.join(f'{k}={v["median"]:.4f}' for k,v in methods.items()))

if __name__=='__main__': main()
