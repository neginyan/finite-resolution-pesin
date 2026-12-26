"""Wehrl entropy along one-degree-of-freedom quantum maps, and the net stretching Lambda_t of the same classical map.
A system is a list of steps (tau, V, dV, ddV): p <- p - tau V'(x), x <- x + tau p; quantum: exp(-i tau V/hbar) then exp(-i tau p^2/2hbar).
Q(q,p) = |<phi_(q,p), psi>|^2/(2 pi hbar), sigma^2 = hbar/2."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np
from scipy import fft as sfft
from math import pi, sqrt


# ------------------------------------------------------------------------------------------------------------------ systems
def kicked(K, n):
    return [(1.0, lambda x: K * np.cos(x), lambda x: -K * np.sin(x), lambda x: -K * np.cos(x))] * n


def pendulum(T, a=0.0, w=2.3, h=0.05):
    """V = -(1 + a cos(w t)) cos x, cut into kicks of length h (the cut system is the system; no time-step error between quantum and classical)"""
    n = int(round(T / h)); out = []
    for j in range(n):
        g = 1 + a * np.cos(w * (j + 0.5) * h)
        out.append((h, lambda x, g=g: -g * np.cos(x), lambda x, g=g: g * np.sin(x), lambda x, g=g: g * np.cos(x)))
    return out


def classical(sys, x, p, tangent=True):
    """returns the final point and Lambda = ln s of the tangent map; also max |x|, |p| on the way"""
    x = np.array(x, float); p = np.array(p, float); m = [np.ones_like(x), np.zeros_like(x), np.zeros_like(x), np.ones_like(x)]  # rows: (dx: xx xp), (dp: px pp)
    X, P = np.abs(x).max(), np.abs(p).max()
    for st in sys:
        a, tau, V, dV, ddV = st if len(st) == 5 else (st[0],) + tuple(st)   # five entries: kick strength a, drift tau
        if tangent:
            k = -a * ddV(x); m[2] = m[2] + k * m[0]; m[3] = m[3] + k * m[1]
        p = p - a * dV(x); x = x + tau * p
        if tangent:
            m[0] = m[0] + tau * m[2]; m[1] = m[1] + tau * m[3]
        X, P = max(X, np.abs(x).max()), max(P, np.abs(p).max())
    if not tangent:
        return x, p, X, P
    F = sum(a * a for a in m) / 2
    return x, p, 0.5 * np.arccosh(np.maximum(F, 1.0)), X, P


def inverse(sys, x, p):
    for tau, V, dV, ddV in reversed(sys):
        x = x - tau * p; p = p + tau * dV(x)
    return x, p


# ------------------------------------------------------------------------------------------------------------------- quantum
DT = np.complex128  # np.complex64 in leafoptcheck32.py, to save memory


class Grid:
    def __init__(self, hb, X, P):
        """|x| <= X, |p| <= P with margin"""
        self.hb = hb; self.sg = sqrt(hb / 2); dx = pi * hb / P; n = sfft.next_fast_len(int(2 * X / dx) + 1)
        self.n, self.X = n, X; self.dx = 2 * X / n; self.x = np.arange(n) * self.dx - X; self.p = 2 * pi * hb * sfft.fftfreq(n, self.dx); self.P = pi * hb / self.dx

    @classmethod
    def for_cloud(cls, hb, sys, x, p, back=None):
        _, _, X, P = classical(sys, x, p, False)
        if back is not None:
            X, P = max(X, back[0]), max(P, back[1])
        m = 12 * sqrt(hb); return cls(hb, X + m + 0.05, P + m + 0.05)

    def coh(self, q, p, G=1.0):
        """Gaussian exp(-G (x-q)^2/2hbar + i p (x-q)/hbar), Re G > 0"""
        y = self.x - q; f = np.zeros(self.n, complex); w = abs(y) < 9 * sqrt(self.hb / np.real(G)); f[w] = np.exp((-G * y[w] ** 2 / 2 + 1j * p * y[w]) / self.hb)
        return self.norm(f)

    def norm(self, f):
        return f / sqrt((abs(f) ** 2).sum() * self.dx)

    def fock(self, q, p, n, r=1.0):
        """oscillator functions 0..n-1 at (q, p), width factor r, as rows"""
        y = (self.x - q) / (r * sqrt(self.hb)); f = [np.exp(-y * y / 2).astype(complex)]
        if n > 1:
            f.append(sqrt(2) * y * f[0])
        for k in range(2, n):
            f.append(sqrt(2 / k) * y * f[-1] - sqrt((k - 1) / k) * f[-2])
        ph = np.exp(1j * p * (self.x - q) / self.hb); return np.array([self.norm(a * ph) for a in f])

    def evolve(self, sys, F):
        F = np.atleast_2d(F).astype(complex)
        for st in sys:
            a, tau, V, dV, ddV = st if len(st) == 5 else (st[0],) + tuple(st)
            F = F * np.exp(-1j * a * V(self.x) / self.hb)
            F = sfft.ifft(sfft.fft(F, axis=1, workers=2) * np.exp(-0.5j * tau * self.p ** 2 / self.hb), axis=1, workers=2)
        return F

    def back(self, sys, F):
        F = np.atleast_2d(F).astype(complex)
        for tau, V, dV, ddV in reversed(sys):
            F = sfft.ifft(sfft.fft(F, axis=1, workers=2) * np.exp(0.5j * tau * self.p ** 2 / self.hb), axis=1, workers=2)
            F = F * np.exp(1j * tau * V(self.x) / self.hb)
        return F

    def amplitudes(self, F, step=0.5, thr=1e-12):
        """rows of F: functions.  Returns q, p, B (points x functions) with |B c|^2 = Q for the state sum c_j f_j, and the cell area.
        Only points with 2 pi hbar sum_j |B_j|^2 > thr are kept."""
        F = np.atleast_2d(F); hb, dx = self.hb, self.dx; m = max(1, int(step * self.sg / dx)); w = int(7.5 * sqrt(hb) / dx) + 1
        Nf = 2 ** int(np.ceil(np.log2(max(2 * w + 1, 2 * pi * hb / (step * self.sg * dx))))); hp = 2 * pi * hb / (Nf * dx)
        y = np.arange(-w, w + 1) * dx; g = (pi * hb) ** -0.25 * np.exp(-y * y / (2 * hb)) * dx / sqrt(2 * pi * hb)
        dens = (abs(F) ** 2).sum(0); cs = np.concatenate([[0], np.cumsum(dens)]) * dx; c0 = np.arange(w, self.n - w, m)
        c0 = c0[cs[c0 + w + 1] - cs[c0 - w] > 1e-14]; pf = 2 * pi * hb * sfft.fftfreq(Nf, dx); qs, ps, Bs = [], [], []
        blk = max(1, int(3e7 // (Nf * F.shape[0])))
        for i in range(0, len(c0), blk):
            c = c0[i:i + blk]; seg = F[:, c[:, None] + np.arange(-w, w + 1)[None, :]] * g                   # (n, nq, window)
            A = sfft.fft(seg, Nf, axis=2, workers=2); tot = (abs(A) ** 2).sum(0) * 2 * pi * hb; iq, ip = np.nonzero(tot > thr)
            qs.append(self.x[c[iq]]); ps.append(pf[ip]); Bs.append(A[:, iq, ip].T.astype(DT))
        return np.concatenate(qs), np.concatenate(ps), np.concatenate(Bs), m * dx * hp


xlnx = lambda a: a * np.log(np.where(a > 0, a, 1.0))


class Problem:
    """F(c) = S_W(rho_t) - S_W(rho_0) - E_{Q_0}[Lambda_t] for rho = sum_r |psi_r><psi_r|, psi_r = sum_j c_{jr} f_j, f_j orthonormal rows"""

    def __init__(self, G, sys, F, step=0.5, step0=None):
        F = np.atleast_2d(F); M = F.conj() @ F.T * G.dx; w, U = np.linalg.eigh(M); keep = w > 1e-10 * w.max()
        self.T = U[:, keep] / np.sqrt(w[keep]); self.F = self.T.T @ F; self.G, self.sys = G, sys
        # rows of self.F are orthonormal
        self.q0, self.p0, self.B0, self.dA0 = G.amplitudes(self.F, step0 or step)
        self.Ft = G.evolve(sys, self.F); self.q1, self.p1, self.B1, self.dA1 = G.amplitudes(self.Ft, step)
        self.x1, self.y1, self.L, _, _ = classical(sys, self.q0, self.p0); self.dim = self.F.shape[0]

    def coef(self, psi):
        """coefficients of functions (rows) in the orthonormal basis"""
        return (self.F.conj() @ np.atleast_2d(psi).T) * self.G.dx

    def parts(self, c):
        c = c / np.linalg.norm(c); Q0 = (abs(self.B0 @ c) ** 2).sum(1); Q1 = (abs(self.B1 @ c) ** 2).sum(1)
        n0, n1 = Q0.sum() * self.dA0, Q1.sum() * self.dA1
        S0, S1, L = -xlnx(Q0).sum() * self.dA0, -xlnx(Q1).sum() * self.dA1, (Q0 * self.L).sum() * self.dA0
        ctr = ((Q0 * self.q0).sum() * self.dA0, (Q0 * self.p0).sum() * self.dA0)
        lc = (Q0 * np.logaddexp(self.L, -self.L)).sum() * self.dA0 - np.log(2)
        return dict(dS=S1 - S0, L=L, F=S1 - S0 - L, S0=S0 - 1 - np.log(2 * pi * self.G.hb), lncosh=lc, mean=ctr, norm=(n0 - 1, n1 - 1), sup=float(self.L[Q0 > 1e-6 * Q0.max()].max()))

    def fg(self, v, r, a=1.0, sign=1.0):
        """value and gradient of sign*(S_1 - S_0) - a L for maximization; v real vector"""
        n = self.dim; c = (v[:n * r] + 1j * v[n * r:]).reshape(n, r); N = np.linalg.norm(c); c = c / N; f = 0; g = 0
        for B, dA, s, lin in ((self.B1, self.dA1, sign, None), (self.B0, self.dA0, -sign, -a * self.L)):
            A = B @ c; Q = (abs(A) ** 2).sum(1); lq = np.log(np.maximum(Q, 1e-300)); W = -s * (lq + 1)
            f += -s * (Q * lq).sum() * dA
            if lin is not None:
                f += (lin * Q).sum() * dA; W = W + lin
            g = g + 2 * (B.T @ (W[:, None] * A).conj()).conj() * dA
        g = (g - np.real(np.vdot(c, g)) * c) / N
        return -f, -np.concatenate([g.real.ravel(), g.imag.ravel()])

    def maximize(self, c0, maxiter=150, a=1.0, sign=1.0):
        from scipy.optimize import minimize
        c0 = np.atleast_2d(c0); r = c0.shape[1]; v = np.concatenate([c0.real.ravel(), c0.imag.ravel()])
        s = minimize(self.fg, v, args=(r, a, sign), jac=True, method='L-BFGS-B', options=dict(maxiter=maxiter, maxcor=20)); v = s.x; k = self.dim * r
        c = (v[:k] + 1j * v[k:]).reshape(self.dim, r); return c / np.linalg.norm(c), -s.fun
