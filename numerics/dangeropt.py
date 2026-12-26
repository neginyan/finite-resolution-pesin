"""optimization started from the most dangerous state (pendulum, leaf of half-length 0.6 at the unstable point, long times), with the average of Lambda_t on a fine grid.
usage: dangeropt.py OUT.json [scan]   (scan: pendulum only, t = 3..9, hbar down to 3e-4)"""
from leaf import *
import sys as _s, json, time
rows = []; z = (np.pi - 1e-3, 0.); SCAN = len(_s.argv) > 2
for sysname, mk in (('pend', lambda T: pendulum(T)), ('shaken', lambda T: pendulum(T, .5)))[:1 if SCAN else 2]:
    for T in (tuple(map(float, os.environ['SCAN_T'].split(','))) if 'SCAN_T' in os.environ else (3., 4., 5., 7., 8.) if SCAN else (6., 9., 12.)):
        for hb in (tuple(map(float, os.environ['SCAN_HB'].split(','))) if 'SCAN_HB' in os.environ else (1e-2, 10 ** -2.5, 1e-3)):
            t0 = time.time(); sys = mk(T); sg = sqrt(hb / 2); c = curve(sys, z, 0.8, 0.5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3
            tg = np.gradient(c, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; no = np.c_[-tg[:, 1], tg[:, 0]]; al = np.concatenate([c + k * 3 * sg * no for k in (-1, 0, 1)]); X = max(np.abs(al[:, 0]).max(), 0); P = np.abs(al[:, 1]).max()
            G = Grid.for_cloud(hb, sys, al[:, 0], al[:, 1]); G = Grid(hb, G.X, max(G.P, pi * hb / (0.2 * sg))); F = [state(G, c, a)] + [G.coh(*(c[i] + k * 1.6 * sg * no[i])) for k in (-1, 0, 1) for i in range(0, len(c), 3)]
            P = Problem(G, sys, np.array(F), step=0.5, step0=0.2); c0 = P.coef(F[0]); r0 = P.parts(c0); c2, f = P.maximize(c0, 200); r = P.parts(c2)
            psi = c2.T @ P.F; P2 = Problem(G, sys, psi, step=0.35, step0=0.1 if G.dx < 0.11 * sg else 0.2); r2 = P2.parts(np.ones((1, 1))); rows.append(dict(sys=sysname, T=T, hb=hb, F0=r0['F'], Fopt=r['F'], Fcheck=r2['F'], dS=r2['dS'], EL=r2['L'], dim=P.dim, norm=r2['norm']))
            print('%-6s t %4.1f hbar %.0e dim %d | leaf %+.4f | optimized %+.4f, finer grids %+.4f (%+.1f sg^2; dS %.3f, E[L] %.3f) norm %.0e %.0fs' % (sysname, T, hb, P.dim, r0['F'], r['F'], r2['F'], r2['F'] / sg ** 2, r2['dS'], r2['L'], max(map(abs, r2['norm'])), time.time() - t0), flush=True); json.dump(rows, open(_s.argv[1], 'w'))
