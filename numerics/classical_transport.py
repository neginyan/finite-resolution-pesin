"""how much of the excess of the most dangerous states is produced by the classical flow alone.
The optimized state is made again as in dangeropt.py, its Wigner function is carried by the classical map only and blurred.  usage: classical_transport.py OUT.json T:HBAR ..."""
from leaf import *
from scipy.ndimage import spline_filter, gaussian_filter
import sys as _s, json, time, ctypes
lib = ctypes.CDLL('./libpush.so'); lib.push.restype = ctypes.c_double; dp_ = np.ctypeslib.ndpointer(dtype=np.float64, flags='C'); l, d = ctypes.c_long, ctypes.c_double
lib.push.argtypes = [dp_, l, l, d, d, d, d, d, d, d, d, l, d, d, l, ctypes.c_int, d, dp_, l, l, d, d, d, d]


def dangerous(T, hb):
    sys = pendulum(T); z = (np.pi - 1e-3, 0.); sg = sqrt(hb / 2); c = curve(sys, z, 0.8, 0.5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3
    tg = np.gradient(c, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; no = np.c_[-tg[:, 1], tg[:, 0]]; al = np.concatenate([c + k * 3 * sg * no for k in (-1, 0, 1)]); G = Grid.for_cloud(hb, sys, al[:, 0], al[:, 1]); G = Grid(hb, G.X, max(G.P, pi * hb / (0.2 * sg)))
    F = [state(G, c, a)] + [G.coh(*(c[i] + k * 1.6 * sg * no[i])) for k in (-1, 0, 1) for i in range(0, len(c), 3)]; P = Problem(G, sys, np.array(F), step=0.5, step0=0.2); c2, f = P.maximize(P.coef(F[0]), 200); psi = c2.T @ P.F; r = Problem(G, sys, psi, step=0.35, step0=0.1 if G.dx < 0.11 * sg else 0.2).parts(np.ones((1, 1))); return G, psi[0] if psi.ndim > 1 else psi, r, al


def wigner(G, psi, q0, q1, p0, p1):
    """W on q = grid points in [q0, q1], p from the FFT over y in (q - y, q + y)"""
    hb, dx = G.hb, G.dx; i = np.nonzero((G.x > q0) & (G.x < q1))[0]; m = int(1.1 / dx); N = 2 ** int(np.ceil(np.log2(2 * m + 1))); y = np.arange(-m, m + 1); pf = pi * hb * sfft.fftfreq(N, dx); o = np.argsort(pf); o = o[(pf[o] > p0) & (pf[o] < p1)]; W = np.zeros((len(i), len(o))); ph = np.exp(2j * pi * np.arange(N) * m / N)[None]
    for a in range(0, len(i), 64):
        k = i[a:a + 64, None]; s = np.conj(psi[np.clip(k - y, 0, G.n - 1)]) * psi[np.clip(k + y, 0, G.n - 1)]; W[a:a + 64] = np.real(sfft.fft(s, N, axis=1, workers=2) * ph)[:, o] * dx / (pi * hb)
    return G.x[i], pf[o], W


if __name__ == '__main__':
    rows = []
    for a in _s.argv[2:]:
        T, hb = map(float, a.split(':')); sg = sqrt(hb / 2); t0 = time.time(); G, psi, r, al = dangerous(T, hb); q, p, W = wigner(G, psi, al[:, 0].min() - 6 * sg, al[:, 0].max() + 6 * sg, al[:, 1].min() - 6 * sg, al[:, 1].max() + 6 * sg); dq, dpp = q[1] - q[0], p[1] - p[0]; n0 = W.sum() * dq * dpp; C = np.ascontiguousarray(spline_filter(W / n0, order=3)); steps = int(round(T / 0.05)); xc, pc = np.pi, 0.0
        u = ((al[:, 0] - xc) + al[:, 1]) / sqrt(2); s = (al[:, 1] - (al[:, 0] - xc)) / sqrt(2); u0, u1, s0, s1 = u.min() - 5 * sg, u.max() + 5 * sg, s.min() - 5 * sg, s.max() + 5 * sg; dx = sg / 6; x0, y0 = -np.pi * 3 - 1, -3.6; nx, ny = int(8 * np.pi / dx) + 1, int(7.2 / dx) + 1; res = []
        for fac in (2.0, 1.0):
            hu = fac * sg / (2.5 * min(np.exp(T), 60 / sg)); hs = min(6 * hu, sg / 12); D = np.zeros(nx * ny); nu, ns = int((u1 - u0) / hu), int((s1 - s0) / hs); lost = lib.push(C, len(q), len(p), q[0], p[0], dq, dpp, xc, pc, u0, hu, nu, s0, hs, ns, steps, 0.05, D, nx, ny, x0, y0, dx, dx)
            Q = gaussian_filter(D.reshape(nx, ny) / dx ** 2, sqrt(sg ** 2 - dx ** 2 / 6) / dx, truncate=7, mode='constant'); neg = -Q[Q < 0].sum() * dx * dx; Q = np.maximum(Q, 0); n1 = Q.sum() * dx * dx; S1 = -xlnx(Q / n1).sum() * dx * dx; res.append(S1)
        q0, p0, B, dA = G.amplitudes(psi, 0.35); Q0 = abs(B[:, 0]) ** 2; S0 = -xlnx(Q0).sum() * dA; Fc = [x - S0 - r['L'] for x in res]
        rows.append(dict(T=T, hb=hb, quantum=r['F'], classical=Fc, negative=neg, lost=lost, norm=n1, W0norm=n0)); print('t %.0f hbar %.1e: excess quantum %+.4f, classical transport %+.4f (coarser grid %+.4f), share %.2f; negative mass %.1e lost %.1e norm %.5f; points %.1e %.0fs' % (T, hb, r['F'], Fc[1], Fc[0], Fc[1] / r['F'], neg, lost, n1, nu * ns, time.time() - t0), flush=True); json.dump(rows, open(_s.argv[1], 'w'))
