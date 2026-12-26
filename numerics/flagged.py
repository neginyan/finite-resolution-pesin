"""the squeezed states b = +-2, +-3 of family F1 once more on a box that holds them (in search.py some lost up to 8% of their norm at small hbar: those rows are not used).  usage: flagged.py OUT.json"""
from search import *
import sys as _s
rows = []
for hb in (1e-2, 10 ** -2.5, 1e-3, 1e-4):
    sg = sqrt(hb / 2)
    for name, sys in SYS.items():
        for cn, z in centers(name, sys).items():
            v = right_singular(sys, z)
            for b in (-3, -2, 2, 3) + ((-1, 0, 1) if hb < 5e-4 and name in ('kick5 n=2', 'kick5 n=3') else ()):  # these two cases did not fit into memory in search.py
                R = 7 * sg * np.exp(abs(b))
                if R > 4.0 or (hb < 5e-4 and name == 'kick5 n=3' and abs(b) == 3): continue
                G = Grid.for_cloud(hb, sys, *cloud(z, R, 6000)); r = Problem(G, sys, squeezed(G, z, v, b)).parts(np.ones((1, 1))); rows.append(dict(sys=name, center=cn, z=z, hb=hb, state='F1 squeezed b=%+d' % b, kind='direct', L0=classical(sys, [z[0]], [z[1]])[2][0], **r))
    sel = [r for r in rows if r['hb'] == hb]
    if not sel: continue
    m = max(sel, key=lambda r: r['F']); print('hbar %.0e: %d states, largest F %+.6f (%s %s %s, F/sigma^2 %+.3f), largest norm error %.0e' % (hb, len(sel), m['F'], m['sys'], m['center'], m['state'], m['F'] / sg ** 2, max(abs(np.array(r['norm'])).max() for r in sel)), flush=True)
    json.dump(rows, open(_s.argv[1], 'w'))
