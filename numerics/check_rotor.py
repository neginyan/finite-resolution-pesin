"""Kicked rotor: (1) the mean growth of the 48 coherent states of Fig. 1 for K = 5, hbar = 1e-2 and 1-3 kicks, recomputed and compared with the stored values;
(2) Theorem 10: the growth of a coherent state against ln cosh Lambda_t(z) at two values of hbar; the leading term Lambda_t(z) itself (a wrong version) must miss."""
import csv, sys
from torus import *
bad = 0
def check(name, ok): global bad; bad += not ok; print('%-110s %s' % (name, 'ok' if ok else 'FAILED'), flush=True)
r = [float(x['mean_growth']) for x in csv.DictReader(open('../figures/fig1_data.csv')) if float(x['K']) == 5 and x['hbar'] == '1e-2'][:3]
S = [growth(z, 5., 3, 1e-2) for z in points(48)]; m = np.mean([s for s, e in S], 0)
check('Fig. 1, K = 5, hbar = 1e-2, 1-3 kicks: recomputed %s, stored %s' % (m.round(5), np.round(r, 5)), np.abs(m - r).max() < 1e-4 and max(e for s, e in S) < 1e-8)
Z = points(6); d = {}
for hb in (1e-3, 1e-4):
    L = lam(Z, 5., 2); G = np.array([growth(z, 5., 2, hb)[0] for z in Z]).T; d[hb] = np.abs(G - np.log(np.cosh(L))).max(1); w = np.abs(G - L).max(1)
    print('hbar %.0e: largest |growth - ln cosh Lambda| after 1, 2 kicks: %s; largest |growth - Lambda|: %s' % (hb, d[hb].round(5), w.round(3)))
check('Theorem 10: the difference after one kick is below 2e-3 at hbar = 1e-3 and decreases with hbar', d[1e-3][0] < 2e-3 and d[1e-4][0] < d[1e-3][0])
check('wrong version Lambda_t instead of ln cosh Lambda_t is rejected', w[0] > .05)
sys.exit(bool(bad))
