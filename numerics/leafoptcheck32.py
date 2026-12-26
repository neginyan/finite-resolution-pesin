"""the positive cases of leafopt.py once more: same optimization, but the average of Lambda_t on a fine grid already during the optimization, then finer grids.  (single precision in the optimization, to save memory)  usage: leafoptcheck32.py SYSTEM CENTER HALFLENGTH HBAR..."""
from leaf import *
import sys as _s, wehrl
name, cn, L = _s.argv[1], _s.argv[2], float(_s.argv[3]); sys = SYS[name]; z = centers(name, sys)[cn]
for hb in map(float, _s.argv[4:]):
    sg = sqrt(hb / 2); c = curve(sys, z, L, 0.5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3
    tg = np.gradient(c, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; no = np.c_[-tg[:, 1], tg[:, 0]]; al = np.concatenate([c + k * 4 * sg * no for k in (-1, 0, 1)])
    G = Grid.for_cloud(hb, sys, al[:, 0], al[:, 1]); G = Grid(hb, G.X, max(G.P, pi * hb / (0.25 * sg))); F = [state(G, c, a)] + [G.coh(*(c[i] + k * 1.6 * sg * no[i])) for k in (-1, 0, 1) for i in range(0, len(c), 3)]
    wehrl.DT = np.complex64; P = Problem(G, sys, np.array(F), step=0.55, step0=0.25); c0 = P.coef(F[0]); r0 = P.parts(c0); c2, f = P.maximize(c0, 250); r = P.parts(c2); psi = c2.T @ P.F; del P; wehrl.DT = np.complex128; r2 = Problem(G, sys, psi, step=0.35, step0=0.2).parts(np.ones((1, 1)))
    print('single precision: %s %s L %.2f hbar %.0e | leaf %+.5f | optimized %+.5f | finer grids %+.5f (%+.1f sg^2; dS %.3f, E[L] %.3f) norm %.0e' % (name, cn, L, hb, r0['F'], r['F'], r2['F'], r2['F'] / sg ** 2, r2['dS'], r2['L'], max(map(abs, r2['norm']))), flush=True)
