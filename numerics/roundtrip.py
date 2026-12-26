"""sum of the entropy gains under the squeezing |M| = diag(s,1/s) and its inverse, one mode, hbar = 1, against
 proved bound ln s + ln cosh ln s,  Gaussian-sharp value ln cosh(2 ln s).   usage: roundtrip.py OUT.json"""
from wehrl import *
from scipy.optimize import minimize
import sys as _s, json, time
rng = np.random.default_rng(46)


class RT:
    def __init__(self, n, s, step=0.45):
        self.n = n; self.A = []
        for r, w in ((s, 1.), (1 / s, 1.), (1., -2.)):
            X = (sqrt(2 * n) + 6) * max(r, 1) + 8; P = (sqrt(2 * n) + 6) * max(1 / r, 1) + 8; G = Grid(1.0, X, P); q, p, B, dA = G.amplitudes(G.fock(0, 0, n, r), step); self.A.append((B, dA, w))

    def fg(self, v, r):
        n = self.n; c = (v[:n * r] + 1j * v[n * r:]).reshape(n, r); N = np.linalg.norm(c); c = c / N; f = 0; g = 0
        for B, dA, w in self.A:
            a = B @ c; Q = (abs(a) ** 2).sum(1); lq = np.log(np.maximum(Q, 1e-300)); f -= w * (Q * lq).sum() * dA; g = g - 2 * w * (B.T @ ((lq + 1)[:, None] * a).conj()).conj() * dA
        g = (g - np.real(np.vdot(c, g)) * c) / N; return -f, -np.concatenate([g.real.ravel(), g.imag.ravel()])

    def val(self, c): c = np.atleast_2d(c.T).T; return -self.fg(np.concatenate([c.real.ravel(), c.imag.ravel()]), c.shape[1])[0]

    def opt(self, c, it=300):
        c = np.atleast_2d(c.T).T; m = minimize(self.fg, np.concatenate([c.real.ravel(), c.imag.ravel()]), args=(c.shape[1],), jac=True, method='L-BFGS-B', options=dict(maxiter=it)); return -m.fun, m.x


def sq45(n, b):
    """squeezed vacuum at 45 degrees in the Fock basis: c_{2k} ~ (-i tanh b)^k sqrt((2k)!)/(2^k k!)"""
    c = np.zeros(n, complex); a = 1.0
    for k in range((n + 1) // 2): c[2 * k] = a; a = a * (-1j * np.tanh(b)) * sqrt((2 * k + 1) / (2 * k + 2))
    return c / np.linalg.norm(c)


if __name__ == '__main__':
    out = []; n = 40
    for s in (1.2, 1.5, 2., 3., 6.):
        t0 = time.time(); R = RT(n, s); l = np.log(s); sharp = np.log(np.cosh(2 * l)); proved = l + np.log(np.cosh(l)); gau = max(R.val(sq45(n, b)) for b in (.4, .8, 1.2, 1.6)); rnd = []; res = []
        for k in range(120):
            r = 1 + k % 3; c = (rng.normal(size=(n, r)) + 1j * rng.normal(size=(n, r))) * rng.choice([.6, .8, .95]) ** np.arange(n)[:, None]; rnd.append(R.val(c))
        st = {'random %d r%d' % (k, 1 + k % 3): (rng.normal(size=(n, 1 + k % 3)) + 1j * rng.normal(size=(n, 1 + k % 3))) * rng.choice([.7, .85]) ** np.arange(n)[:, None] for k in range(9)}
        for m in (1, 2, 4, 7): st['Fock %d' % m] = np.eye(n)[m] + 0.02 * (rng.normal(size=n) + 1j * rng.normal(size=n)) * .8 ** np.arange(n)
        for a in (1.5, 2.5):
            z = np.array([a ** k / sqrt(float(np.prod(np.arange(1., k + 1)))) for k in range(n)]); st['cat %.1f' % a] = z * (1 + (-1.) ** np.arange(n)); st['compass %.1f' % a] = z * (np.arange(n) % 4 == 0)
        st['squeezed 45'] = sq45(n, .6)
        for k, c in st.items(): f, x = R.opt(np.asarray(c, complex)); res.append((f, k))
        res.sort(reverse=True); out.append(dict(s=s, proved=proved, sharp=sharp, squeezed45=gau, random=max(rnd), optimized=res[0][0], start=res[0][1], all=res))
        print('s %.1f: proved bound %.4f, ln cosh(2 ln s) %.4f | squeezed at 45 deg %.4f, random %.4f, optimized %.4f (%s), second %.4f (%s) ; optimized/sharp %.4f ; one-way ln s %.4f  %.0fs' % (s, proved, sharp, gau, max(rnd), *res[0], *res[1], res[0][0] / sharp, l, time.time() - t0), flush=True); json.dump(out, open(_s.argv[1], 'w'))
    # M with a rotation: M = R(90 deg) diag(s, 1/s); the state wide along q gains under M and under M^-1
    s = 3.; b = 2.
    print('M = rotation by 90 deg times diag(3,1/3), state squeezed with b = 2 (wide along q): gain under M %.4f, under M^-1 %.4f, sum %.4f; proved bound for |M|, |M|^-1 would be %.4f' % ((lambda g: (g, g, 2 * g, np.log(s) + np.log(np.cosh(np.log(s)))))(np.log(np.cosh(b + np.log(s))) - np.log(np.cosh(b)))))
