"""Theorem 16(b): for Gaussian densities of d = 1..4 modes the sum of the gains under |M| and |M|^-1 is at most sum_i ln cosh(2 ln s_i); states squeezed at 45 degrees approach it.  0.98 of the bound must be broken.
The statement for the pair (M, M^-1) is false with a rotation (Remark 17): the example is evaluated too."""
import sys
import numpy as np
from scipy.optimize import minimize
rng = np.random.default_rng(1); ld = lambda A: np.linalg.slogdet(A)[1]; bad = 0


def gain(V, s): K = np.r_[s ** -2., s ** 2.]; I = np.eye(len(K)); return .5 * (ld(V + np.diag(K)) + ld(V + np.diag(1 / K)) - 2 * ld(V + I))


worst = 9; broken = n = 0
for d in (1, 2, 3, 4):
    for _ in range(5000):
        s = np.exp(rng.uniform(0, 2, d)); rk = rng.integers(1, 2 * d + 1); B = rng.normal(size=(2 * d, rk)) * np.exp(rng.uniform(-3, 4, rk))
        if rng.random() < .5: B = np.r_[np.eye(d), np.eye(d)] * np.exp(rng.uniform(0, 6, d)) + rng.normal(size=(2 * d, d)) * np.exp(rng.uniform(-6, 0))
        g = gain(B @ B.T, s); b = np.log(np.cosh(2 * np.log(s))).sum(); worst = min(worst, b - g); broken += g > .98 * b; n += 1
ok = worst > -1e-9 and broken > 0; bad += not ok; print('%d random covariances, all ranks: smallest margin %.1e; 0.98 of the bound broken %d times  %s' % (n, worst, broken, 'ok' if ok else 'FAILED'))
for d in (1, 2, 3):
    s = np.exp(rng.uniform(.2, 1.6, d)); b = np.log(np.cosh(2 * np.log(s))).sum(); best = max(-minimize(lambda x: -gain(x.reshape(2 * d, -1) @ x.reshape(2 * d, -1).T, s), rng.normal(size=4 * d * d) * np.exp(rng.uniform(-1, 3)), method='L-BFGS-B', options=dict(maxiter=3000)).fun for _ in range(12))
    ok = .98 * b < best <= b + 1e-9; bad += not ok; print('d = %d, direct maximization: %.6f, bound %.6f  %s' % (d, best, b, 'ok' if ok else 'FAILED'))
s, b = 3., 6.; g = np.log(np.cosh(b + np.log(s))) - np.log(np.cosh(b)); ok = 2 * g > np.log(np.cosh(2 * np.log(s))) and 2 * g > np.log(s) + np.log(np.cosh(np.log(s))); bad += not ok
print('M = rotation by 90 degrees times diag(3, 1/3): the gains under M and M^-1 add to %.4f, above both bounds for |M|, |M|^-1  %s' % (2 * g, 'ok' if ok else 'FAILED')); sys.exit(bool(bad))
