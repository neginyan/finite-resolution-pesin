"""Numerical observation 12 and the remark after it: for the optimized states of the pendulum at hbar = 1e-2 the growth exceeds E_{Q_0}[Lambda_t] (one step),
but stays far below the sum over unit steps of Corollary 9.   Values of the paper: growth 2.26, 2.18, 2.06; sums 4.26, 5.13, 5.96 for t = 6, 7, 8."""
import sys
from classical_transport import *
from wehrl import *
bad = 0


def ent(G, psi, r, step=.4):
    q, p, B, dA = G.amplitudes(psi, step); Q = abs(B[:, 0]) ** 2; n = Q.sum() * dA; return -xlnx(Q).sum() * dA / n + np.log(n), (Q * classical(pendulum(r), q, p)[2]).sum() * dA / n


for t, dS, tot in ((6., 2.263, 4.264), (7., 2.179, 5.125), (8., 2.061, 5.961)):
    G, psi, res, al = dangerous(t, 1e-2); cur = np.asarray(psi)[None]; S0 = None; s = 0
    for j in range(int(t)):
        S, e = ent(G, cur, 1.); S0 = S if S0 is None else S0; s += e; cur = G.evolve(pendulum(1.), cur)
    g = ent(G, cur, 1.)[0] - S0; ok = abs(g - dS) < .02 and abs(s - tot) < .02 and res['F'] > .05 and g < s; bad += not ok
    print('t = %g: growth %.3f, excess over one step %+.3f, sum over unit steps %.3f  %s' % (t, g, res['F'], s, 'ok' if ok else 'FAILED'), flush=True)
sys.exit(bool(bad))
