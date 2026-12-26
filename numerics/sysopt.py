"""family F10: also the SYSTEM is searched.  Two or three kicks V = K_j (cos(x + a_j) + c_j cos(2x + e_j)) with drifts tau_j; state of F8 with centre z, half-length L.
Random start, then Nelder-Mead on F / sigma^2.  Looks for an excess, however small.   usage: sysopt.py OUT.json HBAR SEED NRANDOM NLOCAL"""
from leaf import *
import sys as _s, json, time
from scipy.optimize import minimize


def make(v):
    out = []
    for K, a, c, e, tau in np.reshape(v, (-1, 5)):
        # step (tau, V): kick strength K means tau*V' = K(...)
        tau = 0.1 + abs(tau); k = K / tau
        out.append((tau, lambda x, k=k, a=a, c=c, e=e: k * (np.cos(x + a) + c * np.cos(2 * x + e)), lambda x, k=k, a=a, c=c, e=e: -k * (np.sin(x + a) + 2 * c * np.sin(2 * x + e)), lambda x, k=k, a=a, c=c, e=e: -k * (np.cos(x + a) + 4 * c * np.cos(2 * x + e))))
    return out


EMIN = 0.5  # the net stretching may not shrink to nothing (the first three runs, so_1..3, had EMIN = 0 and mostly slid to E[Lambda] = 0.005)


def value(w, hb, full=False):
    n = (len(w) - 3) // 5; v, z, L = w[:5 * n], w[5 * n:5 * n + 2], 0.15 + abs(w[-1]); sys = make(v); sg = sqrt(hb / 2)
    if L > 4 or abs(np.reshape(v, (-1, 5))[:, [0, 2, 4]]).max() > 4:
        return 1.0 if not full else None
    c = curve(sys, z, L, 0.5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3
    G = Grid.for_cloud(hb, sys, c[:, 0], c[:, 1]); P = Problem(G, sys, state(G, c, a)); r = P.parts(np.ones((1, 1)))
    return r if full else -r['F'] / sg ** 2 + 20 * max(0, EMIN - r['L'])


if __name__ == '__main__':
    out, hb, seed, nr, nl = _s.argv[1], float(_s.argv[2]), int(_s.argv[3]), int(_s.argv[4]), int(_s.argv[5]); rng = np.random.default_rng(seed); W = []
    for i in range(nr):
        n = 2 + rng.integers(2); w = np.concatenate([[rng.uniform(-3, 3), rng.uniform(0, 6.28), rng.uniform(-.5, .5), rng.uniform(0, 6.28), rng.uniform(0, 1.5)] for _ in range(n)] + [rng.uniform(-3, 3, 2), [rng.uniform(0.3, 2.5)]])
        W.append((value(w, hb), w))
    W.sort(key=lambda t: t[0]); print('random: best F/sigma^2', [-round(t[0], 3) for t in W[:8]], flush=True); rows = []
    for f, w in W[:nl]:
        t0 = time.time(); s = minimize(value, w, args=(hb,), method='Nelder-Mead', options=dict(maxfev=900, xatol=1e-3, fatol=1e-4, adaptive=True)); r = value(s.x, hb, True)
        rows.append(dict(w=list(s.x), hb=hb, **r)); print('F/sigma^2 %+.4f -> %+.4f  F %+.6f  E[L] %.3f  half-length %.2f  kicks %d  %.0fs' % (-f, -s.fun, r['F'], r['L'], 0.15 + abs(s.x[-1]), (len(w) - 3) // 5, time.time() - t0), flush=True); json.dump(rows, open(out, 'w'))
