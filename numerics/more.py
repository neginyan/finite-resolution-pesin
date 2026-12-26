"""further checks of the searches.   usage: more.py long | local | twodof"""
from leaf import *
import sys as _s, json
rng = np.random.default_rng(441)

if _s.argv[1] == 'long':   # times far beyond ln(1/sigma): coherent, squeezed and leaf states
    rows = []
    for name, mk, ts in (('kick5', lambda n: kicked(5., n), (4, 6, 8)), ('kick2', lambda n: kicked(2., n), (6, 10, 15)), ('kick0.5', lambda n: kicked(.5, n), (10, 24, 40)), ('shaken', lambda T: pendulum(float(T), .5), (6, 12)), ('pend', lambda T: pendulum(float(T)), (6, 12))):
        for hb in (1e-2, 3e-3):
            for n in ts:
                sys = mk(n); sg = sqrt(hb / 2); R = []
                for k in range(8):
                    z = (np.pi - 1e-3, 0.) if (k == 0 and name in ('shaken', 'pend')) else tuple(rng.uniform(-np.pi, np.pi, 2) * (1, .5)); v = vfield(sys, z, np.array([1., 1e-3])); c = curve(sys, z, 0.6, 0.5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3
                    S = np.exp(2) * np.outer(v, v) + np.exp(-2) * np.outer((-v[1], v[0]), (-v[1], v[0])); r0 = np.sqrt(rng.random(4000)) * (14 * sg); th = rng.uniform(0, 6.283, 4000)
                    G = Grid.for_cloud(hb, sys, np.r_[c[:, 0], z[0] + r0 * np.cos(th)], np.r_[c[:, 1], z[1] + r0 * np.sin(th)])
                    for nm, f in (('coherent', G.coh(*z)), ('squeezed b=1', G.coh(z[0], z[1], (1 - 1j * S[0, 1]) / S[0, 0])), ('leaf 0.6', state(G, c, a))):
                        r = Problem(G, sys, f).parts(np.ones((1, 1))); R.append(dict(sys=name, n=n, hb=hb, z=z, state=nm, **r))
                rows += R; m = max(R, key=lambda r: r['F']); print('%-8s n or t = %2d hbar %.0e: largest F %+.4f (%s), dS %.3f, E[L] %.3f; norm %.0e' % (name, n, hb, m['F'], m['state'], m['dS'], m['L'], max(max(map(abs, r['norm'])) for r in R)), flush=True); json.dump(rows, open('../data/long.json', 'w'))

if _s.argv[1] == 'local':  # the local Gaussian picture behind the proof: int |Q_t(Phi_t z) - q_{C(z)}(z)| dz for a coherent state, q_C = Gaussian density with covariance sigma^2 + C(z), C = sigma^2 (M^T M)^{-1}
    for name in ('kick2 n=2', 'kick5 n=2', 'pend t=3', 'shaken t=3'):
        sys = SYS[name]
        for z0 in ((0.7, 0.4), (2.6, 0.3)):
            E = []
            for hb in (1e-2, 1e-3, 1e-4):
                sg = sqrt(hb / 2); m0 = tangent(sys, np.array([z0[0]]), np.array([z0[1]]))[:, :, 0]; C0 = sg ** 2 * (np.eye(2) + np.linalg.inv(m0.T @ m0)); Cp = 1.7 * C0; N = 6000; X = np.array(z0) + rng.normal(size=(N, 2)) @ np.linalg.cholesky(Cp).T
                h = np.exp(-0.5 * np.einsum('ni,ij,nj->n', X - z0, np.linalg.inv(Cp), X - z0)) / (2 * pi * sqrt(np.linalg.det(Cp))); m = tangent(sys, X[:, 0], X[:, 1]); MM = np.einsum('kin,kjn->nij', m, m); C = sg ** 2 * (np.eye(2) + np.linalg.inv(MM)); y = X - z0
                qC = np.exp(-0.5 * np.einsum('ni,nij,nj->n', y, np.linalg.inv(C), y)) / (2 * pi * np.sqrt(np.linalg.det(C))); G = Grid.for_cloud(hb, sys, X[:, 0], X[:, 1]); psi = G.evolve(sys, G.coh(*z0))[0]; a, b, _, _ = classical(sys, X[:, 0], X[:, 1], False)
                w = int(8 * sqrt(hb) / G.dx) + 1; o = np.arange(-w, w + 1); i = np.rint((a + G.X) / G.dx).astype(int); J = i[:, None] + o; xx = J * G.dx - G.X; J = np.clip(J, 0, G.n - 1)
                A = ((pi * hb) ** -.25 * np.exp((-(xx - a[:, None]) ** 2 / 2 - 1j * b[:, None] * (xx - a[:, None])) / hb) * psi[J]).sum(1) * G.dx; Q = abs(A) ** 2 / (2 * pi * hb); E.append((hb, (abs(Q - qC) / h).mean(), (Q / h).mean()))
            print('%-10s z0 %s ' % (name, z0) + ' '.join('hbar %.0e: L1 error %.4f = %.2f sigma (norm %.3f)' % (h, e, e / sqrt(h / 2), n) for h, e, n in E), flush=True)

if _s.argv[1] == 'twodof':  # V = K (cos x1 + cos x2 + cos(x1 + x2)/2), one and two kicks; Monte Carlo with importance sampling, both entropies and E[Lambda]
    from scipy import fft as sf
    N = 30000; rows = []
    for hb in (0.04, 0.01):
        sg = sqrt(hb / 2)
        for K in (1.0, 2.5):
            for n in (1, 2):
                for k in range(4):
                    z0 = rng.uniform(-2, 2, 4) * (1, 1, .5, .5)
                    def cl(X):
                        x, p = X[:, :2].copy(), X[:, 2:].copy(); M = np.broadcast_to(np.eye(4), (len(X), 4, 4)).copy(); mx = 0
                        for _ in range(n):
                            c1, c2, c3 = np.cos(x[:, 0]), np.cos(x[:, 1]), np.cos(x.sum(1)) / 2; s3 = np.sin(x.sum(1)) / 2; H = K * np.stack([np.stack([c1 + c3, c3], 1), np.stack([c3, c2 + c3], 1)], 1)
                            p = p + K * np.stack([np.sin(x[:, 0]) + s3, np.sin(x[:, 1]) + s3], 1); M[:, 2:] = M[:, 2:] + H @ M[:, :2]; x = x + p; M[:, :2] = M[:, :2] + M[:, 2:]; mx = max(mx, abs(p).max())
                        return np.c_[x, p], M, mx
                    M0 = cl(z0[None])[1][0]; U, s, Vt = np.linalg.svd(M0)
                    for st in ('coherent', 'squeezed b=1'):
                        # symplectic squeezing along the two stretched directions: W covariance (sigma^2)(e^{2b} on v_i, e^{-2b} on contracted partners)
                        J = np.block([[np.zeros((2, 2)), np.eye(2)], [-np.eye(2), np.zeros((2, 2))]]); v = Vt[:2]; w = np.array([J @ a for a in v]); b = 0. if st == 'coherent' else 1.
                        W0 = sg ** 2 * (np.exp(2 * b) * v.T @ v + np.exp(-2 * b) * w.T @ w); C0 = W0 + sg ** 2 * np.eye(4); Ct = W0 + sg ** 2 * np.linalg.inv(M0.T @ M0)
                        S0 = 0.5 * np.log(np.linalg.det(2 * pi * np.e * C0)); X = z0 + rng.normal(size=(N, 4)) @ np.linalg.cholesky(C0).T; Lam = np.log(np.linalg.svd(cl(X)[1], compute_uv=False)[:, :2]).sum(1); EL = Lam.mean()
                        Y = rng.normal(size=(N, 4)); Y = z0 + np.where(rng.random(N) < 0.5, sqrt(1.5), sqrt(5.0))[:, None] * (Y @ np.linalg.cholesky(Ct).T); u = np.einsum('ni,ij,nj->n', Y - z0, np.linalg.inv(Ct), Y - z0); h = (0.5 * np.exp(-u / 3) / 2.25 + 0.5 * np.exp(-u / 10) / 25) / ((2 * pi) ** 2 * sqrt(np.linalg.det(Ct))); Z, _, P = cl(Y)
                        # wave function on a grid
                        Aq, Bq, D = W0[:2, :2], W0[:2, 2:], W0[2:, 2:]; Gm = np.linalg.inv(Aq) * hb / 2; Gm = Gm - 1j * np.linalg.inv(Aq) @ Bq   # psi ~ exp(-y Gm y / 2 hbar)
                        Xb = np.abs(np.r_[Y[:, :2], Z[:, :2]]).max() + 1.0; Pb = P + 1.0; ng = sf.next_fast_len(int(2 * Xb * Pb / (pi * hb)) + 2); dx = 2 * Xb / ng; g = np.arange(ng) * dx - Xb; pp = 2 * pi * hb * sf.fftfreq(ng, dx)
                        if ng > 5000: continue
                        y1, y2 = np.meshgrid(g - z0[0], g - z0[1], indexing='ij'); f = np.exp((-(Gm[0, 0] * y1 ** 2 + 2 * Gm[0, 1] * y1 * y2 + Gm[1, 1] * y2 ** 2) / 2 + 1j * (z0[2] * y1 + z0[3] * y2)) / hb); f /= sqrt((abs(f) ** 2).sum()) * dx
                        x1, x2 = np.meshgrid(g, g, indexing='ij'); kick = np.exp(-1j * K * (np.cos(x1) + np.cos(x2) + .5 * np.cos(x1 + x2)) / hb); T = np.exp(-0.5j * pp ** 2 / hb)
                        for _ in range(n): f = sf.ifft2(sf.fft2(f * kick, workers=2) * T[:, None] * T[None, :], workers=2)
                        ww = int(6.5 * sqrt(hb) / dx) + 1; o = np.arange(-ww, ww + 1); Q = np.empty(N)
                        for i in range(N):
                            a = np.rint((Z[i, :2] + Xb) / dx).astype(int); i1, i2 = np.clip(a[0] + o, 0, ng - 1), np.clip(a[1] + o, 0, ng - 1); u1 = g[i1] - Z[i, 0]; u2 = g[i2] - Z[i, 1]
                            Q[i] = abs(np.exp((-u1 ** 2 / 2 - 1j * Z[i, 2] * u1) / hb) @ f[np.ix_(i1, i2)] @ np.exp((-u2 ** 2 / 2 - 1j * Z[i, 3] * u2) / hb)) ** 2
                        Q *= dx ** 4 / (pi * hb) / (2 * pi * hb) ** 2; r = Q / h; nm = r.mean(); l = r * np.log(np.maximum(Q, 1e-300)); S1 = -l.mean() ; err = (l - l.mean() - (np.log(1 / hb)) * 0).std() / sqrt(N); err = float((r * (np.log(np.maximum(Q, 1e-300)) + S1)).std() / sqrt(N)); S1n = S1 / nm + np.log(nm)
                        rows.append(dict(hb=hb, K=K, n=n, z=list(z0), state=st, dS=S1n - S0, EL=EL, F=S1n - S0 - EL, err=float(np.hypot(err, Lam.std() / sqrt(N))), norm=nm - 1)); print('hbar %.2f K %.1f kicks %d %-12s dS %.3f  E[L] %.3f  F %+.3f +- %.3f  norm-1 %+.3f  grid %d' % (hb, K, n, st, S1n - S0, EL, S1n - S0 - EL, rows[-1]['err'], nm - 1, ng), flush=True)
    json.dump(rows, open('../data/twodof.json', 'w'))
