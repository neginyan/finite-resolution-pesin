"""family F8 (added after the first results had shown that the margin of the bound closes for states drawn out along the stretched direction).
Superpositions of coherent states along an integral curve of the most-stretched direction field v(z) of D Phi_t, with the phase that makes neighbours add up.
Here  S_t - S_0 - E[Lambda_t]  is a small number of either sign: this is where an excess can show.   usage: leaf.py OUT.json HBAR..."""
from wehrl import *
from search import SYS, centers
import sys as _s, json, time


def tangent(sys, x, p):
    m = np.array([[np.ones_like(x), np.zeros_like(x)], [np.zeros_like(x), np.ones_like(x)]]); x = x.copy(); p = p.copy()
    for tau, V, dV, ddV in sys:
        m[1] = m[1] - tau * ddV(x) * m[0]; p = p - tau * dV(x); x = x + tau * p; m[0] = m[0] + tau * m[1]
    return m


def vfield(sys, z, old):
    m = tangent(sys, np.array([z[0]]), np.array([z[1]]))[:, :, 0]; v = np.linalg.svd(m)[2][0]; return v if v @ old > 0 else -v


def curve(sys, z, L, h):
    """integral curve of v of half-length L through z, by midpoint steps of length h; stops where the net stretching is below 0.05"""
    out = {1: [], -1: []}
    for sg in (1, -1):
        y = np.array(z, float); v = sg * vfield(sys, y, np.array([1., 1e-3]))
        for k in range(int(L / h)):
            v = vfield(sys, y, v); w = vfield(sys, y + h / 2 * v, v); y = y + h * w; v = w; out[sg].append(y.copy())
    return np.array(out[-1][::-1] + [np.array(z, float)] + out[1])


def state(G, c, a):
    th = np.concatenate([[0], np.cumsum((c[1:, 1] + c[:-1, 1]) / 2 * np.diff(c[:, 0]))]); f = np.zeros(G.n, complex); w = 9 * sqrt(G.hb)
    for (q, p), t, A in zip(c, th, a):
        i0, i1 = np.searchsorted(G.x, (q - w, q + w)); y = G.x[i0:i1] - q; f[i0:i1] += A * np.exp((-y * y / 2 + 1j * (p * y + t)) / G.hb)
    return G.norm(f)


def run(name, z, hb, L):
    sys = SYS[name]; sg = sqrt(hb / 2); c = curve(sys, z, L, 0.5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3
    G = Grid.for_cloud(hb, sys, c[:, 0], c[:, 1]); P = Problem(G, sys, state(G, c, a)); return P.parts(np.ones((1, 1)))


if __name__ == '__main__':
    rows = []
    for hb in map(float, _s.argv[2:]):
        for name, sys in SYS.items():
            for cn, z in centers(name, sys).items():
                best = None
                for L in (0.25, 0.5, 1.0, 2.0):
                    r = run(name, z, hb, L); rows.append(dict(sys=name, center=cn, z=z, hb=hb, half=L, **r)); best = r['F'] if best is None else max(best, r['F'])
                print('%-11s %-6s hb %.0e ' % (name, cn, hb) + ' '.join('L=%.2f %+.4f (E %.2f)' % (r['half'], r['F'], r['L']) for r in rows[-4:]), flush=True); json.dump(rows, open(_s.argv[1], 'w'))
