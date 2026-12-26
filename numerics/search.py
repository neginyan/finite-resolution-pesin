"""try to break  F = S_W(rho_t) - S_W(rho_0) - E_{Q_0}[Lambda_t] <= eps -> 0.   usage: search.py OUT.json HBAR [system names]"""
from wehrl import *
import sys as _s, json, time, zlib

SYS = {'kick0.5 n=3': kicked(0.5, 3), 'kick2 n=1': kicked(2., 1), 'kick2 n=2': kicked(2., 2), 'kick2 n=3': kicked(2., 3), 'kick5 n=1': kicked(5., 1), 'kick5 n=2': kicked(5., 2), 'kick5 n=3': kicked(5., 3),
       'pend t=1': pendulum(1.), 'pend t=3': pendulum(3.), 'shaken t=1': pendulum(1., .5), 'shaken t=3': pendulum(3., .5)}


def right_singular(sys, z):
    """unit vector that is stretched most by M_t(z)"""
    e = 1e-6; f = lambda x, p: np.array(classical(sys, [x], [p], False)[:2])[:, 0]
    M = np.array([(f(z[0] + e, z[1]) - f(z[0] - e, z[1])) / 2 / e, (f(z[0], z[1] + e) - f(z[0], z[1] - e)) / 2 / e]).T
    return np.linalg.svd(M)[2][0]


def squeezed(G, z, v, b):
    v = np.asarray(v) / np.linalg.norm(v); w = np.array([-v[1], v[0]]); S = np.exp(2 * b) * np.outer(v, v) + np.exp(-2 * b) * np.outer(w, w); return G.coh(z[0], z[1], (1 - 1j * S[0, 1]) / S[0, 0])


def centers(name, sys):
    lim = (np.pi, np.pi) if name.startswith('kick') else (np.pi, 2.4)
    g = [np.linspace(-l, l, 401) for l in lim]; X, P = np.meshgrid(*g, indexing='ij'); L = classical(sys, X.ravel(), P.ravel())[2]; o = np.argsort(L); z = np.c_[X.ravel(), P.ravel()]
    gr = np.hypot(*np.gradient(L.reshape(X.shape), g[0], g[1])).ravel(); c = {'min': z[o[0]], 'max': z[o[-1]], 'mid': z[o[len(o) // 2]], 'steep': z[np.argmax(gr)]}
    if name.startswith(('pend', 'shaken')):
        c['saddle'] = np.array([np.pi - 1e-3, 0.0])
    return {k: tuple(map(float, v)) for k, v in c.items()}


def cloud(z, r, n=3000):
    rng = np.random.default_rng(7); a = rng.normal(size=(n, 2)); a = a / np.linalg.norm(a, axis=1)[:, None] * r * np.sqrt(rng.random(n))[:, None]; return z[0] + a[:, 0], z[1] + a[:, 1]


def families(G, sys, z, hb, full):
    """named states as lists of (weight, function)"""
    sg = sqrt(hb / 2); v = right_singular(sys, z); w = np.array([-v[1], v[0]]); out = {}
    for b in (-3, -2, -1, 0, 1, 2, 3):
        if sg * np.exp(abs(b)) < 0.35:
            out['F1 squeezed b=%+d' % b] = [(1., squeezed(G, z, v, b))]
    pt = lambda a, c: (z[0] + a * v[0] + c * w[0], z[1] + a * v[1] + c * w[1])
    for nm, u in (('stretched', (1, 0)), ('contracted', (0, 1))):
        for sp in (1.0, 2.5, 1 / sqrt(sg) / 2):
            a = (np.arange(9) - 4) * sp * sg
            if a.max() < 0.8:
                f = [G.coh(*pt(t * u[0], t * u[1])) for t in a]; out['F4 mixture line %s, spacing %.1f sigma' % (nm, sp)] = [(1 / 9, g) for g in f]; out['F5 superposed line %s, spacing %.1f sigma' % (nm, sp)] = [(1., G.norm(sum(f)))]
    th = np.linspace(0, 4 * np.pi, 24); rr = np.linspace(2, 9, 24) * sg
    out['F4 mixture spiral'] = [(1 / 24, G.coh(*pt(r * np.cos(t), r * np.sin(t)))) for r, t in zip(rr, th)]
    out['F4 mixture ring of squeezed'] = [(1 / 12, squeezed(G, pt(6 * sg * np.cos(t), 6 * sg * np.sin(t)), v, 1.0)) for t in np.arange(12) * np.pi / 6]
    f = G.fock(z[0], z[1], 16); out['F5 Fock 1'] = [(1., f[1])]; out['F5 Fock 5'] = [(1., f[5])]; out['F5 Fock 15'] = [(1., f[15])]; out['F5 mixed Fock 0..15'] = [(1 / 16, g) for g in f]
    out['F5 cat 8 sigma'] = [(1., G.norm(G.coh(*pt(4 * sg, 0)) + G.coh(*pt(-4 * sg, 0))))]
    if full:
        out['F5 cat 2 sqrt(sigma)'] = [(1., G.norm(G.coh(*pt(sqrt(sg), 0)) + G.coh(*pt(-sqrt(sg), 0))))]
        for T, nm in ((sys, 'same time'), (sys[:max(1, len(sys) // 2)], 'half time')):
            y = classical(T, [z[0]], [z[1]], False); g = G.back(T, G.coh(y[0][0], y[1][0]))[0]; out['F2 returned coherent, ' + nm] = [(1., g)]
            hs = [G.coh(y[0][0] + a * sg, y[1][0] + c * sg) for a in (-2, 0, 2) for c in (-2, 0, 2)]; out['F2 returned mixture, ' + nm] = [(1 / 9, h) for h in G.back(T, np.array(hs))]
    return out


NB = int(os.environ.get('SEARCH_NB', 30))  # size of the optimization space (12 for the two largest cases at hbar = 1e-4, for memory)


def main(out, hb, names):
    rows = []; sg = sqrt(hb / 2)
    for name in names:
        sys = SYS[name]
        for cn, z in centers(name, sys).items():
            t0 = time.time(); rad = max(16 * sg, 1.2 * sqrt(sg)) + 0.02; bx = [z[0], z[1]]
            G = Grid.for_cloud(hb, sys, *cloud(z, min(max(rad, sg * 21), 1.3)), back=None); L0 = classical(sys, [z[0]], [z[1]])[2][0]
            fam = families(G, sys, z, hb, True)
            for k, st in fam.items():
                P = Problem(G, sys, np.array([f for _, f in st])); c = P.coef(np.array([f * sqrt(w) for w, f in st])); r = P.parts(c)
                rows.append(dict(sys=name, center=cn, z=z, hb=hb, state=k, L0=L0, kind='direct', **r))
            # optimization in a 30-dimensional space around z, started from the families and at random
            P = Problem(G, sys, G.fock(z[0], z[1], NB)); rng = np.random.default_rng(zlib.crc32((name + cn).encode())); v = right_singular(sys, z); w = np.array([-v[1], v[0]])
            st = {'squeezed b=1': P.coef(squeezed(G, z, v, 1.)), 'squeezed b=-1': P.coef(squeezed(G, z, v, -1.)), 'cat': P.coef(fam['F5 cat 8 sigma'][0][1]), 'Fock 5': P.coef(G.fock(z[0], z[1], 6)[5])}
            for r in (1, 2, 4):
                for j in range(2):
                    st['random rank %d #%d' % (r, j)] = (rng.normal(size=(P.dim, r)) + 1j * rng.normal(size=(P.dim, r))) * 0.93 ** np.arange(P.dim)[:, None]
                    rr = P.parts(st['random rank %d #%d' % (r, j)]); rows.append(dict(sys=name, center=cn, z=z, hb=hb, state='random rank %d #%d' % (r, j), L0=L0, kind='random', **rr))
            for k, c in st.items():
                for sgn in (1., -1.):
                    if sgn < 0 and not k.startswith(('squeezed', 'random rank 1 #0', 'random rank 2 #0')):
                        continue
                    c1, f = P.maximize(c, 120, sign=sgn); r = P.parts(c1); rows.append(dict(sys=name, center=cn, z=z, hb=hb, state='from ' + k, L0=L0, kind='optimized' if sgn > 0 else 'optimized backward', value=f, tail=float((abs(c1[-3:]) ** 2).sum()), **r))
            sel = [r for r in rows if r['sys'] == name and r['center'] == cn]; mx = lambda kd: max((r['F'], r['state']) for r in sel if r['kind'] == kd)
            bk = max(r['value'] for r in sel if r['kind'] == 'optimized backward')
            print('%-11s %-6s hb %.0e L0 %.3f | direct %+.4f (%s) | random %+.4f | optimized %+.5f (%s) | backward %+.5f | norm %.0e | %.0fs' % (name, cn, hb, L0, *mx('direct'), mx('random')[0], *mx('optimized'), bk, max(abs(np.array(r['norm'])).max() for r in sel), time.time() - t0), flush=True)
            json.dump(rows, open(out, 'w'))


if __name__ == '__main__':
    main(_s.argv[1], float(_s.argv[2]), _s.argv[3:] or list(SYS))
