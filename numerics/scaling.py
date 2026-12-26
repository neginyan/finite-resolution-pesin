"""take the configurations of sysopt with F > 0: grid check and F as a function of hbar with the classical system and the curve fixed.  usage: scaling.py OUT.json FILE..."""
from sysopt import *
import sys as _s
import sysopt
rows = []
for f in _s.argv[2:]:
    for r in json.load(open(f)):
        if r['F'] <= 0: continue
        w = np.array(r['w']); n = (len(w) - 3) // 5; print(f, 'kicks', n, 'E[L] %.3f' % r['L'], 'w', [round(float(a), 4) for a in w]); sys = make(w[:5 * n]); z = w[5 * n:5 * n + 2]; L = 0.15 + abs(w[-1])
        for hb in (3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
            sg = sqrt(hb / 2); c = curve(sys, z, L, 0.5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3; G = Grid.for_cloud(hb, sys, c[:, 0], c[:, 1]); psi = state(G, c, a)
            v = [Problem(G, sys, psi, step=st).parts(np.ones((1, 1))) for st in (0.5, 0.3)]; rows.append(dict(w=list(w), hb=hb, F=[q['F'] for q in v], L=v[1]['L'], dS=v[1]['dS'], norm=v[1]['norm']))
            print('  hbar %.0e  F %+.7f (spacing .5) %+.7f (.3)   F/sigma^2 %+.4f   F/sigma %+.4f  norm %.0e' % (hb, v[0]['F'], v[1]['F'], v[1]['F'] / sg ** 2, v[1]['F'] / sg, max(map(abs, v[1]['norm']))), flush=True)
        json.dump(rows, open(_s.argv[1], 'w'))
