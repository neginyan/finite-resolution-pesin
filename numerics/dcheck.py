"""S_W(U_t|z>) - S_W(|z>) - ln cosh Lambda_t(z) against sigma.   usage: dcheck.py OUT.json"""
from wehrl import *
from search import SYS
import sys as _s, json
rows = []
for name, z in (('kick0.5 n=3', (0.7, 0.4)), ('kick2 n=2', (0.7, 0.4)), ('kick5 n=2', (0.7, 0.4)), ('kick5 n=3', (2., 1.)), ('pend t=3', (2.6, 0.3)), ('shaken t=3', (2.6, 0.3))):
    sys = SYS[name]; L = classical(sys, [z[0]], [z[1]])[2][0]; E = []
    for hb in (1e-2, 1e-3, 1e-4):
        sg = sqrt(hb / 2); rng = np.random.default_rng(5); r = np.sqrt(rng.random(8000)) * 14 * sg; th = rng.uniform(0, 6.283, 8000); G = Grid.for_cloud(hb, sys, z[0] + r * np.cos(th), z[1] + r * np.sin(th)); P = Problem(G, sys, G.coh(*z)).parts(np.ones((1, 1))); E.append(P['dS'] - np.log(np.cosh(L))); rows.append(dict(sys=name, z=z, hb=hb, L0=L, dS=P['dS'], EL=P['L'], err=E[-1]))
    print('%-12s z=%s Lambda_t(z)=%.4f ln cosh=%.4f  error: ' % (name, z, L, np.log(np.cosh(L))) + '  '.join('%.0e: %+.6f (%+.2f sg^2)' % (h, e, 2 * e / h) for h, e in zip((1e-2, 1e-3, 1e-4), E)), flush=True)
s = kicked(.5, 24); hb = 1e-2   # the weak example: weak kicks, regular motion near the stable point; instantaneous strain against net stretching
for z in ((np.pi + 0.3, 0.2), (np.pi - 0.8, 0.)):
    rng = np.random.default_rng(5); r = np.sqrt(rng.random(8000)); th = rng.uniform(0, 6.283, 8000); G = Grid.for_cloud(hb, s, z[0] + r * np.cos(th), z[1] + r * np.sin(th)); P = Problem(G, s, G.coh(*z)).parts(np.ones((1, 1)))
    x, p = np.array([z[0]]), np.array([z[1]]); T = 0
    for step in s: a = classical([step], x, p); T += float(a[2][0]); x, p = a[0], a[1]
    print('weak example, K=0.5, 24 kicks, start %s: dS %.4f, E[Lambda_t] %.4f, sum of Lambda of the 24 single steps %.3f' % (tuple(np.round(z, 3)), P['dS'], P['L'], T)); rows.append(dict(sys='K=0.5 n=24', z=z, hb=hb, dS=P['dS'], EL=P['L'], single=T))
json.dump(rows, open(_s.argv[1], 'w'))
