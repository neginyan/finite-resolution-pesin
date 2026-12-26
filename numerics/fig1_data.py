"""data of figure 1.  usage: fig1_data.py OUT.json K HBAR NPOINTS NMAX [processes]"""
from torus import *
import sys, json, time
out, K, hb, N, n = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); Z = points(N); L = lam(Z, K, n); t0 = time.time(); S = []; e = 0
from multiprocessing import Pool
from functools import partial
with Pool(int(sys.argv[6]) if len(sys.argv) > 6 else 1) as pool:
    for s, r in pool.imap(partial(growth, K=K, n=n, hb=hb), Z): S.append(s.tolist()); e = max(e, r)
S = np.array(S); json.dump(dict(K=K, hb=hb, z=Z.tolist(), S=S.tolist(), L=L.T.tolist(), err=e), open(out, 'w')); print('K %.1f hbar %.0e points %d norm error %.0e %.0fs' % (K, hb, N, e, time.time() - t0)); lc = np.logaddexp(L.T, -L.T) - np.log(2)
for j in range(n): print('  t %2d  mean growth %.4f  ln cosh %.4f  Lambda %.4f' % (j + 1, S[:, j].mean(), lc[:, j].mean(), L[j].mean()))
