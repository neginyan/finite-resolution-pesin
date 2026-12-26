"""follow up any case with F > 0: same optimization, then the value again on finer Husimi grids and on a finer x grid.  usage: excess.py HBAR SYSTEM CENTER [n basis] [width factor]"""
from search import *
import sys as _s
hb, name, cn = float(_s.argv[1]), _s.argv[2], _s.argv[3]; nb = int(_s.argv[4]) if len(_s.argv) > 4 else 30; wf = float(_s.argv[5]) if len(_s.argv) > 5 else 1.0
n = int(name.split('n=')[1]); sys = kicked(float(name[4:].split()[0]), n) if name.startswith('kick') else SYS[name]; sg = sqrt(hb / 2); z = centers(name, sys)[cn]; v = right_singular(sys, z)
G = Grid.for_cloud(hb, sys, *cloud(z, sg * 21 * wf)); P = Problem(G, sys, G.fock(z[0], z[1], nb, 1.0)); best = None
for b in (-1., 0., 1., 1.5):
    c, f = P.maximize(P.coef(squeezed(G, z, v, b)), 400); print('start b=%+.1f F %+.6f' % (b, f), flush=True)
    if best is None or f > best[1]: best = (c, f)
c = best[0]; r = P.parts(c); print(name, cn, 'hb', hb, 'L0 %.4f' % classical(sys, [z[0]], [z[1]])[2][0], {k: r[k] for k in ('F', 'dS', 'L', 'S0', 'lncosh', 'sup', 'norm')}, 'last coefficients', float((abs(c[-3:]) ** 2).sum()))
psi = (c.T @ P.F)
for st in (0.35, 0.25):
    r = Problem(G, sys, psi, step=st).parts(np.ones((1, 1))); print('Husimi spacing %.2f sigma: F %+.6f' % (st, r['F']), r['norm'], flush=True)
G2 = Grid(hb, G.X * 1.15, G.P * 1.3); F2 = G2.fock(z[0], z[1], nb, 1.0); P2 = Problem(G2, sys, (c.T @ P.T.T) @ F2); r = P2.parts(np.ones((1, 1))); print('finer x grid: F %+.6f' % r['F'], r['norm'])
