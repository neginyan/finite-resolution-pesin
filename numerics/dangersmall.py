"""pendulum, hbar = 10^-3.5 and t = 5..9: optimization of dangeropt.py in single precision (memory), checked in double precision on finer grids.  usage: dangersmall.py OUT.json"""
from leaf import *
import sys as _s, json, time
rows = []; z = (np.pi - 1e-3, 0.); hb = 10 ** -3.5; sg = sqrt(hb / 2)
for T in (5., 6., 7., 8., 9.):
    t0 = time.time(); sys = pendulum(T); c = curve(sys, z, 0.8, 0.5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3
    tg = np.gradient(c, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; no = np.c_[-tg[:, 1], tg[:, 0]]; al = np.concatenate([c + k * 3 * sg * no for k in (-1, 0, 1)])
    G = Grid.for_cloud(hb, sys, al[:, 0], al[:, 1]); G = Grid(hb, G.X, max(G.P, pi * hb / (0.25 * sg))); F = [state(G, c, a)] + [G.coh(*(c[i] + k * 1.6 * sg * no[i])) for k in (-1, 0, 1) for i in range(0, len(c), 3)]
    P = Problem(G, sys, np.array(F), step=0.5, step0=0.25); P.B0 = P.B0.astype(np.complex64); P.B1 = P.B1.astype(np.complex64); c0 = P.coef(F[0]); r0 = P.parts(c0); c2, f = P.maximize(c0, 150); psi = c2.T @ P.F; del P
    r2 = Problem(G, sys, psi, step=0.35, step0=0.25).parts(np.ones((1, 1))); rows.append(dict(T=T, hb=hb, F0=r0['F'], Fopt=f, Fcheck=r2['F'], dS=r2['dS'], EL=r2['L'], norm=r2['norm']))
    print('pend t %.0f hbar %.0e leaf %+.4f optimized %+.4f finer grids %+.4f (dS %.3f, E[L] %.3f) norm %.0e %.0fs' % (T, hb, r0['F'], f, r2['F'], r2['dS'], r2['L'], max(map(abs, r2['norm'])), time.time() - t0), flush=True); json.dump(rows, open(_s.argv[1], 'w'))
