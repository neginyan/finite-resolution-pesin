"""coherent states under kicked maps on a moving periodic box: the box follows the classical cloud, so long times and small hbar stay cheap.
One kick: p <- p + K sin x (V = K cos x), x <- x + p.  Q = |<phi_z, psi>|^2/(2 pi hbar), sigma^2 = hbar/2."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"): os.environ.setdefault(_v, "1")
import numpy as np
from scipy import fft as sf
from math import pi, sqrt


def cmap(x, p, K):
    p = p + K * np.sin(x); return x + p, p


def lam(z, K, n):
    """Lambda_1..Lambda_n (natural log of the stretching of the tangent map) along the orbits of z (N x 2)"""
    x, p = z[:, 0].copy(), z[:, 1].copy(); a, b, c, d = np.ones_like(x), np.zeros_like(x), np.zeros_like(x), np.ones_like(x); out = []; ls = np.zeros_like(x)
    for _ in range(n):
        k = K * np.cos(x); c, d = c + k * a, d + k * b; a, b = a + c, b + d; x, p = cmap(x, p, K); f = np.sqrt(a * a + b * b + c * c + d * d); ls = ls + np.log(f); a, b, c, d = a / f, b / f, c / f, d / f
        with np.errstate(over='ignore'): F = np.exp(np.minimum(2 * ls, 700)) / 2
        out.append(np.where(ls > 20, ls, 0.5 * np.arccosh(np.maximum(F, 1))))
    return np.array(out)


def growth(z, K, n, hb, rad=8.0, step=0.5):
    """S_W(U^j|z>) - S_W(|z>), j = 1..n, and the largest norm error"""
    sg = sqrt(hb / 2); r = np.linspace(0, rad, 60)[1:]; th = np.linspace(0, 2 * pi, 181)[:-1]; cx = [z[0] + sg * np.outer(r, np.cos(th)).ravel()]; cp = [z[1] + sg * np.outer(r, np.sin(th)).ravel()]
    for _ in range(n):
        x, p = cmap(cx[-1], cp[-1], K); cx.append(x); cp.append(p)
    m = 9 * sqrt(hb); W = max(np.ptp(x) for x in cx) + 2 * m; H = max(max(np.ptp(p) for p in cp), 0) + 2 * m; dx = 2 * pi * hb / H; mm = max(1, int(step * sg / dx)); N = mm * sf.next_fast_len(int(W / dx / mm) + 1); W = N * dx
    j = np.arange(N) * dx; k = 2 * pi * hb * sf.fftfreq(N, dx); mid = lambda a: (a.max() + a.min()) / 2; rep = lambda a, c, L: a + L * np.round((c - a) / L)
    X = rep(j, z[0], W); f = np.exp(-(X - z[0]) ** 2 / (2 * hb) + 1j * z[1] * (X - z[0]) / hb); f /= sqrt((abs(f) ** 2).sum() * dx); S = []; err = 0
    w = int(7.5 * sqrt(hb) / dx) + 1; Nf = 2 ** int(np.ceil(np.log2(max(2 * w + 1, 2 * pi * hb / (step * sg * dx))))); y = np.arange(-w, w + 1); g = (pi * hb) ** -0.25 * np.exp(-(y * dx) ** 2 / (2 * hb)) * dx / sqrt(2 * pi * hb); hp = 2 * pi * hb / (Nf * dx)
    for t in range(1, n + 1):
        X = rep(j, mid(cx[t - 1]), W); f = f * np.exp(-1j * K * np.cos(X) / hb); P = rep(k, mid(cp[t]), H); f = sf.ifft(sf.fft(f) * np.exp(-0.5j * P * P / hb))
        c0 = np.arange(0, N, mm); s = q = 0.0; blk = max(1, int(6e6 // Nf)); cell = mm * dx * hp; dens = np.concatenate([[0], np.cumsum(np.tile(abs(f) ** 2, 3))]) * dx; c0 = c0[dens[c0 + N + w + 1] - dens[c0 + N - w] > 1e-15]
        for i in range(0, len(c0), blk):
            Q = abs(sf.fft(f[(c0[i:i + blk, None] + y) % N] * g, Nf, axis=1)) ** 2; q += Q.sum(); s -= (Q * np.log(np.maximum(Q, 1e-300))).sum()
        q *= cell; s *= cell; err = max(err, abs(q - 1)); S.append(s / q + np.log(q) - 1 - np.log(2 * pi * hb))
    return np.array(S), err


def points(N, seed=0.5):
    g = 1.32471795724474602596; i = np.arange(1, N + 1); return 2 * pi * np.c_[(seed + i / g) % 1, (seed + i / g ** 2) % 1]
