"""from the best configuration of sysopt: optimize further, then add kicks one at a time; how large can the excess F/sigma^2 get, and how does it grow with the number of kicks?  usage: sysgrow.py OUT.json FROM.json HBAR NMAX"""
from sysopt import *
import sysopt, sys as _s
out, src, hb, nmax = _s.argv[1], _s.argv[2], float(_s.argv[3]), int(_s.argv[4]); rng = np.random.default_rng(44); best = max(json.load(open(src)), key=lambda r: r['F'] / r['hb']); w = np.array(best['w']); rows = []
def local(w, m):
    for k in range(2):
        s = minimize(value, w, args=(hb,), method='Nelder-Mead', options=dict(maxfev=m, xatol=1e-4, fatol=1e-5, adaptive=True, initial_simplex=w + np.r_[np.zeros((1, len(w))), 0.15 * np.eye(len(w))])); w = s.x
    return -s.fun, w
while True:
    n = (len(w) - 3) // 5; t0 = time.time(); f, w = local(w, 700); r = value(w, hb, True); rows.append(dict(w=list(w), hb=hb, **r)); json.dump(rows, open(out, 'w'))
    print('kicks %d  F/sigma^2 %+.4f  F %+.5f  dS %.3f  E[L] %.3f  norm %.0e  %.0fs' % (n, f, r['F'], r['dS'], r['L'], max(map(abs, r['norm'])), time.time() - t0), flush=True)
    if n == nmax: break
    T = []
    for k in range(25):
        a = np.array([rng.uniform(-2, 2), rng.uniform(0, 6.28), rng.uniform(-.3, .3), rng.uniform(0, 6.28), rng.uniform(0, 1.)]); u = np.concatenate([w[:5 * n], a, w[5 * n:]]) if k % 2 else np.concatenate([a, w]); T.append((value(u, hb), u))
    w = min(T, key=lambda t: t[0])[1]
