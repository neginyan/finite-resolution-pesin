"""|S_W(U_M rho U_M*) - S_W(rho)| <= Lambda(M) = sum ln s_i(M), hbar = 1, checked on states in d = 1 and d = 2.
Q is computed from matrix elements: states are sums of Gaussians or finite Fock sums; for U_M rho U_M* the amplitude <phi_z, U_M psi> = <U_M* phi_z, psi> is a
Gaussian overlap.  d = 1: grid; S = O1 diag(s,1/s) O2, only the squeezing part and the angle of O2 matter."""
from wehrl import *
from scipy.optimize import minimize
import sys as _s, json, time
rng = np.random.default_rng(44)


# ---- d = 1 on the grid of wehrl.py (hbar = 1): squeezing psi -> r^{-1/2} psi(x/r); rotations act on Fock states by phases
def fock1(n, r=1.0, X=None):
    G = Grid(1.0, X or 9 * max(r, 1 / r) + 6, (X or 9 * max(r, 1 / r) + 6)); return G, G.fock(0, 0, n, r)


class A1:
    def __init__(self, n, s):
        X = sqrt(2 * n) * s + 7 * s + 3; self.G = Grid(1.0, X, X); self.f0, self.f1 = self.G.fock(0, 0, n, 1.0), self.G.fock(0, 0, n, s); self.n = n; self.s = s
        self.q0 = self.G.amplitudes(self.f0, 0.45); self.q1 = self.G.amplitudes(self.f1, 0.45)

    def fg(self, v, r, sign):
        c = (v[:self.n * r] + 1j * v[self.n * r:]).reshape(self.n, r); N = np.linalg.norm(c); c = c / N; f = 0; g = 0
        for (q, p, B, dA), s in ((self.q1, sign), (self.q0, -sign)):
            A = B @ c; Q = (abs(A) ** 2).sum(1); lq = np.log(np.maximum(Q, 1e-300)); f -= s * (Q * lq).sum() * dA; g = g - 2 * s * (B.conj().T @ ((lq + 1)[:, None] * A)) * dA
        g = (g - np.real(np.vdot(c, g)) * c) / N; return -f, -np.concatenate([g.real.ravel(), g.imag.ravel()])

    def gain(self, c, sign=1):
        return -self.fg(np.concatenate([c.real.ravel(), c.imag.ravel()]), c.shape[1], sign)[0]


out = {'d1': [], 'squeezed': [], 'd2': []}
t0 = time.time()
for s in (1.05, 1.5, 3.0, 6.0):
    P = A1(24, s); L = np.log(s); R = []
    for k in range(60):
        r = 1 + k % 4; c = (rng.normal(size=(24, r)) + 1j * rng.normal(size=(24, r))) * rng.choice([0.6, 0.8, 0.95]) ** np.arange(24)[:, None]; g = P.gain(c); R.append(abs(g) / L)
    O = []
    for k in range(8):
        r = 1 + k % 2; c = (rng.normal(size=(24, r)) + 1j * rng.normal(size=(24, r))) * 0.8 ** np.arange(24)[:, None]
        for sign in (1, -1):
            m = minimize(P.fg, np.concatenate([c.real.ravel(), c.imag.ravel()]), args=(r, sign), jac=True, method='L-BFGS-B', options=dict(maxiter=200)); O.append(-m.fun / L)
    out['d1'].append(dict(s=s, random=max(R), optimized_up=max(O[::2]), optimized_down=max(O[1::2])))
    print('d=1 s=%.2f ln s=%.3f: |gain|/ln s  random max %.4f, optimized: up %.4f, down %.4f   %.0fs' % (s, L, max(R), max(O[::2]), max(O[1::2]), time.time() - t0), flush=True)
    for b in (0, 1, 2, 3, -1, -3):
        G = Grid(1.0, 8 * s * np.exp(abs(b)) + 9, 8 * s * np.exp(abs(b)) + 9); S = lambda r: (lambda q, p, B, dA: -xlnx(abs(B[:, 0]) ** 2).sum() * dA)(*G.amplitudes(G.fock(0, 0, 1, r), 0.45)) if G.n < 1e6 else np.nan
        g = S(s * np.exp(b)) - S(np.exp(b)); e = np.log(np.cosh(b + L)) - np.log(np.cosh(b)); out['squeezed'].append(dict(s=s, b=b, gain=g, exact=e, ratio=g / L)); print('   squeezed state b=%+d (b>0: wide along the stretched direction): gain/ln s %.4f, exact %.4f' % (b, g / L, e / L), flush=True)


# ---- d = 2: rho = pure state sum_j c_j Gaussian_j (general complex squeezed, displaced); Q in closed form, entropy by importance sampling-free tensor grid is too big: use Gauss-free Monte Carlo with
# common random numbers from the mixture of the components' own Q, for BOTH entropies
def sympl(d, big):
    """random M = O1 diag(s,1/s) O2"""
    def U():
        a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d)); q, _ = np.linalg.qr(a); return np.block([[q.real, -q.imag], [q.imag, q.real]])
    s = np.exp(rng.uniform(0, big, d)); return U() @ np.diag(np.r_[s, 1 / s]) @ U(), np.log(s).sum()


def gauss_state(C, z):
    return C, z


def Qpure(comp, c, Z):
    """Q(Z) of sum_j c_j g_j, hbar=1; g_j(x) = N exp(i (x-q)A(x-q)/2 + i p(x-q)), Im A > 0.  amplitude <phi_Z, g_j>"""
    d = Z.shape[1] // 2; q, p = Z[:, :d], Z[:, d:]; tot = 0
    for (A, z), cj in zip(comp, c):
        a, b = z[:d], z[d:]; Mx = np.eye(d) - 1j * A; Mi = np.linalg.inv(Mx)
        # exponent: -(x-q)^2/2 - i p(x-q) + i (x-a)A(x-a)/2 + i b(x-a);  y = x-a:  -y Mx y/2 + y.(u) + const, u = (q-a) - i p + i b
        w = q - a; u = w - 1j * p + 1j * b; e = 0.5 * np.einsum('ni,ij,nj->n', u, Mi, u) - 0.5 * (w ** 2).sum(1) + 1j * (p * w).sum(1)
        tot = tot + cj * np.linalg.det(A.imag) ** 0.25 * (np.linalg.det(Mx) ** -0.5) * 2 ** (d / 2) * np.exp(e)
    return abs(tot) ** 2 / (2 * pi) ** d


def act(M, comp):
    """U_M on Gaussians (up to a phase each, which is returned by continuity of the metaplectic path: M = exp path is avoided by using |.| only for single Gaussians and a common linear path otherwise)"""
    d = len(comp[0][1]) // 2; a, b, c, e = M[:d, :d], M[:d, d:], M[d:, :d], M[d:, d:]; new = []; ph = []
    for A, z in comp:
        D = a + b @ A; new.append(((c + e @ A) @ np.linalg.inv(D), M @ z)); ph.append(np.linalg.det(D))
    return new, np.array(ph)


def ent(comp, c, X, logh, n):
    """- int Q ln Q by importance sampling: X samples with log density logh; Q normalized by the same samples"""
    Q = Qpure(comp, c, X); w = Q / np.exp(logh); N = w.mean(); l = np.log(np.maximum(Q / N, 1e-300)); return -(w * l).mean() / N, N, (w * (l - (w * l).mean() / N) / N).std() / sqrt(n)


def sampler(comp, n):
    """mixture of the Q-Gaussians of the components, a bit widened"""
    d = len(comp[0][1]) // 2; pr = []; k = len(comp)
    for A, z in comp:
        Y = np.linalg.inv(A.imag); W = 0.5 * np.block([[Y, Y @ A.real], [A.real @ Y, A.imag + A.real @ Y @ A.real]]); C = 1.25 * (W + 0.5 * np.eye(2 * d)); pr.append((z, C, np.linalg.cholesky(C)))
    j = rng.integers(k, size=n); g = rng.normal(size=(n, 2 * d)); X = np.empty((n, 2 * d))
    for i, (z, C, L) in enumerate(pr):
        X[j == i] = z + g[j == i] @ L.T
    h = 0
    for z, C, L in pr:
        u = np.linalg.solve(L, (X - z).T); h = h + np.exp(-0.5 * (u ** 2).sum(0)) / np.prod(np.diag(L)) / (2 * pi) ** d / k
    return X, np.log(h)


bad = 0; best = (-1, None); n = 60000; t0 = time.time()
for k in range(240):
    d = 2; m = 1 + k % 3; M, L = sympl(d, rng.choice([0.5, 1.5])); u0, s0, v0 = np.linalg.svd(M); comp = []
    for j in range(m):
        K, _ = sympl(d, rng.choice([0.3, 1.5])); 
        if k % 4 == 0:  # aligned: wide along the directions that M stretches: K = O2^T diag(e^b, e^-b)
            O2 = np.linalg.svd(M)[2]; Oh = None
        A0, _p = act(K, [(1j * np.eye(d), np.zeros(2 * d))]); comp.append((A0[0][0], rng.normal(size=2 * d) * 1.5))
    c = rng.normal(size=m) + 1j * rng.normal(size=m); new, ph = act(M, comp)
    # phases of the metaplectic images: followed along the path M_t = O1(t) S(t) O2(t) is avoided: use the exact action on each Gaussian: factor det(a+bA)^{-1/2} with one common branch
    # path from 1 to M through M_t = exp(t X1) exp(t X2) (polar decomposition), branch by continuity
    from scipy.linalg import logm, expm, polar
    Ur, Ps = polar(M); X2 = logm(Ps).real; q = Ur[:d, :d] + 1j * Ur[d:, :d]; lw, V = np.linalg.eig(q); th = np.angle(lw); cj = []
    for A, z in comp:
        tot = 0; prev = None
        for t in np.linspace(0, 1, 161):
            qt = V @ np.diag(np.exp(1j * t * th)) @ np.linalg.inv(V); Mt = np.block([[qt.real, -qt.imag], [qt.imag, qt.real]]) @ expm(t * X2); D = np.linalg.det(Mt[:d, :d] + Mt[:d, d:] @ A); tot += 0 if prev is None else np.angle(D / prev); prev = D
        cj.append(tot)
    # state g_{A,z} (phase exp(i p(x-q))) = W(z) g_{A,0} e^{-i ...}: with this convention W-phase: g = e^{ipq/2...}; U_M W(z) = W(Mz) U_M, and g_{A,z} = e^{-i p.q/2} W(z) g_{A,0}  up to the sign convention
    c2 = np.array([c[j] * np.exp(-0.5j * cj[j]) * np.exp(-0.5j * comp[j][1][:d] @ comp[j][1][d:] + 0.5j * new[j][1][:d] @ new[j][1][d:]) for j in range(m)])
    c2b = np.array([c[j] * np.exp(-0.5j * cj[j]) * np.exp(+0.5j * comp[j][1][:d] @ comp[j][1][d:] - 0.5j * new[j][1][:d] @ new[j][1][d:]) for j in range(m)])
    X, h = sampler(comp, n); S0, N0, e0 = ent(comp, c, X, h, n); X, h = sampler(new, n); S1, N1, e1 = ent(new, c2, X, h, n); S1b, N1b, _ = ent(new, c2b, X, h, n)
    out['d2'].append(dict(m=m, L=L, gain=S1 - S0, err=float(np.hypot(e0, e1)), N0=N0, N1=N1, N1b=N1b))
D = out['d2']; print('d=2 norm check: |N1/N0-1| max, convention 1: %.3f, convention 2: %.3f' % (max(abs(r['N1'] / r['N0'] - 1) for r in D), max(abs(r['N1b'] / r['N0'] - 1) for r in D)))
rat = [(abs(r['gain']) / r['L'], r) for r in D]; m = max(rat, key=lambda t: t[0]); print('d=2: %d random states, largest |gain|/Lambda %.4f (Monte Carlo error %.4f), worst (|gain|-Lambda)/error %.1f   %.0fs' % (len(D), m[0], m[1]['err'] / m[1]['L'], max((abs(r['gain']) - r['L']) / r['err'] for r in D), time.time() - t0))
json.dump(out, open('../data/check_linear.json', 'w'))
