"""family F9: optimization inside the span of coherent states along the leaf of F8 and at +-1.6 sigma beside it, started from the F8 state,
and (second start) from F8 with random changes.  usage: leafopt.py OUT.json HBAR HALFLENGTH [names]"""
from leaf import *
import sys as _s, json, time, zlib

if __name__ == '__main__':
    out, hb, L = _s.argv[1], float(_s.argv[2]), float(_s.argv[3]); sg = sqrt(hb / 2); rows = []
    for name in _s.argv[4:] or list(SYS):
        sys = SYS[name]
        for cn, z in centers(name, sys).items():
            t0 = time.time(); c = curve(sys, z, L, 0.5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3
            tg = np.gradient(c, axis=0); tg /= np.linalg.norm(tg, axis=1)[:, None]; no = np.c_[-tg[:, 1], tg[:, 0]]; th = np.concatenate([[0], np.cumsum((c[1:, 1] + c[:-1, 1]) / 2 * np.diff(c[:, 0]))])
            G = Grid.for_cloud(hb, sys, np.r_[c[:, 0], c[:, 0] + 2 * sg * no[:, 0], c[:, 0] - 2 * sg * no[:, 0]], np.r_[c[:, 1], c[:, 1] + 2 * sg * no[:, 1], c[:, 1] - 2 * sg * no[:, 1]])
            F = [state(G, c, a)] + [G.coh(*(c[i] + k * 1.6 * sg * no[i])) for k in (-1, 0, 1) for i in range(0, len(c), 3)]
            P = Problem(G, sys, np.array(F), step=0.6); c0 = P.coef(F[0]); r0 = P.parts(c0); rng = np.random.default_rng(zlib.crc32((name + cn).encode()))
            for st, c1 in (('leaf', c0), ('leaf + random, rank 2', np.c_[c0 / np.linalg.norm(c0), np.zeros(P.dim)] + 0.5 / sqrt(P.dim) * (rng.normal(size=(P.dim, 2)) + 1j * rng.normal(size=(P.dim, 2))))):
                c2, f = P.maximize(c1, 250); r = P.parts(c2); rows.append(dict(sys=name, center=cn, z=z, hb=hb, half=L, start=st, F0=r0['F'], dim=P.dim, **r))
            print('%-11s %-6s hb %.0e L %.1f dim %d | leaf %+.5f | optimized %+.6f %+.6f (E %.2f) norm %.0e | %.0fs' % (name, cn, hb, L, P.dim, r0['F'], rows[-2]['F'], rows[-1]['F'], rows[-2]['L'], max(map(abs, r['norm'])), time.time() - t0), flush=True)
            json.dump(rows, open(out, 'w'))
