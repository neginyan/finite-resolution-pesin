"""Corollary 9 for coherent states of the kicked rotor.  At each time u the net stretching E_{Q_u}[Lambda_r] over the next r kicks is computed at the state that has been reached.
Checked: (1) every single step, S_W(u + r) - S_W(u) <= E_{Q_u}[Lambda_r]; (2) the total growth is at most the sum over the steps; both without the error terms.
usage: steps_rotor.py [number of points]"""
import sys
from torus import *


def run(z, K, n, hb, rs, rad=8., step=.5):
    """S_W at times 0..n (minus S_W at time 0), the table E[u, i] = E_{Q_u}[Lambda_{rs[i]}], and the largest norm error"""
    sg = sqrt(hb / 2); r = np.linspace(0, rad, 60)[1:]; th = np.linspace(0, 2 * pi, 181)[:-1]; cx = [z[0] + sg * np.outer(r, np.cos(th)).ravel()]; cp = [z[1] + sg * np.outer(r, np.sin(th)).ravel()]
    for _ in range(n): x, p = cmap(cx[-1], cp[-1], K); cx.append(x); cp.append(p)
    m = 9 * sqrt(hb); W = max(np.ptp(x) for x in cx) * 1.3 + 2 * m; H = max(np.ptp(p) for p in cp) * 1.3 + 2 * m; dx = 2 * pi * hb / H; mm = max(1, int(step * sg / dx)); N = mm * sf.next_fast_len(int(W / dx / mm) + 1); W = N * dx; H = 2 * pi * hb / dx
    j = np.arange(N) * dx; k = 2 * pi * hb * sf.fftfreq(N, dx); mid = lambda a: (a.max() + a.min()) / 2; rep = lambda a, c, L: a + L * np.round((c - a) / L)   # rep: representative of a modulo L next to c
    X = rep(j, z[0], W); f = np.exp(-(X - z[0]) ** 2 / (2 * hb) + 1j * z[1] * (X - z[0]) / hb); f /= sqrt((abs(f) ** 2).sum() * dx)
    w = int(7.5 * sqrt(hb) / dx) + 1; Nf = 2 ** int(np.ceil(np.log2(max(2 * w + 1, 2 * pi * hb / (step * sg * dx))))); y = np.arange(-w, w + 1); g = (pi * hb) ** -.25 * np.exp(-(y * dx) ** 2 / (2 * hb)) * dx / sqrt(2 * pi * hb); hp = 2 * pi * hb / (Nf * dx); S = []; E = []; err = 0
    for t in range(n + 1):
        if t:
            X = rep(j, mid(cx[t - 1]), W); f = f * np.exp(-1j * K * np.cos(X) / hb); P = rep(k, mid(cp[t]), H); f = sf.ifft(sf.fft(f) * np.exp(-.5j * P * P / hb))
        c0 = np.arange(0, N, mm); q = s = 0.; e = np.zeros(len(rs)); cell = mm * dx * hp; blk = max(1, int(4e6 // Nf)); dens = np.concatenate([[0], np.cumsum(np.tile(abs(f) ** 2, 3))]) * dx; c0 = c0[dens[c0 + N + w + 1] - dens[c0 + N - w] > 1e-13]
        xs = rep(c0 * dx, mid(cx[t]), W); ps = rep(2 * pi * hb * sf.fftfreq(Nf, dx), mid(cp[t]), H)
        for i in range(0, len(c0), blk):
            Q = abs(sf.fft(f[(c0[i:i + blk, None] + y) % N] * g, Nf, axis=1)) ** 2; q += Q.sum(); s -= (Q * np.log(np.maximum(Q, 1e-300))).sum()
            a, b = np.nonzero(Q > 1e-9 * Q.max() + 1e-300); la = lam(np.c_[xs[i:i + blk][a], ps[b]], K, max(rs)); e += (la[[r - 1 for r in rs]] * Q[a, b]).sum(1)
        q *= cell; S.append(s * cell / q + np.log(q)); E.append(e * cell / q); err = max(err, abs(q - 1))
    return np.array(S) - S[0], np.array(E), err


if __name__ == '__main__':
    pts = points(int(sys.argv[1]) if len(sys.argv) > 1 else 12); bad = 0; power = 0
    z = pts[2]; d = np.abs(run(z, 1.5, 6, 1e-2, (1,))[0][1:] - growth(z, 1.5, 6, 1e-2)[0]).max(); ok = d < 1e-6; bad += not ok; print('growth against torus.growth (separate loop): largest difference %.1e  %s' % (d, 'ok' if ok else 'FAILED'))
    for K, hb, n, rs in ((5., 1e-2, 8, (1, 2, 3)), (5., 1e-1, 12, (1, 2, 3)), (1.5, 1e-2, 12, (1, 2, 3)), (.5, 1e-2, 30, (1, 2, 5))):
        A = [run(z, K, n, hb, rs) for z in pts]; S = np.array([a[0] for a in A]); E = np.array([a[1] for a in A]); err = max(a[2] for a in A)
        for i, r in enumerate(rs):
            J = np.arange(0, n - r + 1); single = (S[:, J + r] - S[:, J] - E[:, J, i]).max(); wrong = (S[:, J + r] - S[:, J] - .8 * E[:, J, i]).max(); total = min((E[:, 0:t:r, i].sum(1) - S[:, t]).min() for t in range(r, n + 1, r)); power += wrong > 0
            ok = single < 0 < total and err < 1e-8; bad += not ok
            print('K %.1f hbar %.0e, %2d kicks, steps of %d: largest (growth - bound) of a step %+.4f, smallest (sum of bounds - growth) %+.3f  %s | with 0.8 of the bound: %+.4f' % (K, hb, n, r, single, total, 'ok' if ok else 'FAILED', wrong), flush=True)
    print('the wrong bound 0.8 E[Lambda_r] is broken in %d of 12 rows  %s' % (power, 'ok' if power else 'FAILED')); sys.exit(bool(bad or not power))
