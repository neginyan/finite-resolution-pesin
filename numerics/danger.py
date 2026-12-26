"""the positive values found at long times (more.py long), followed in hbar and in t.  usage: danger.py OUT.json"""
from leaf import *
import sys as _s, json
R = [r for r in json.load(open('../data/long.json')) if r['F'] > 0]; R.sort(key=lambda r: -r['F'])
for r in R: print('%-8s %3d hbar %.0e z (%.4f, %.4f) %-13s F %+.4f dS %.3f E[L] %.3f' % (r['sys'], r['n'], r['hb'], *r['z'], r['state'], r['F'], r['dS'], r['L']))
mk = {'pend': lambda T: pendulum(float(T)), 'kick0.5': lambda n: kicked(.5, int(n)), 'shaken': lambda T: pendulum(float(T), .5), 'kick2': lambda n: kicked(2., int(n)), 'kick5': lambda n: kicked(5., int(n))}


def one(name, n, z, st, hb, step=0.5, fine=0.1):
    """S_t, S_0 on Husimi grids of spacing step*sigma; E_{Q_0}[Lambda_t] on a grid of spacing fine*sigma, because Lambda_t varies on scales far below sigma at long times"""
    sys = mk[name](n); sg = sqrt(hb / 2); v = vfield(sys, z, np.array([1., 1e-3]))
    if st.startswith('leaf'):
        c = curve(sys, z, float(st.split()[1]), 0.5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3; make = lambda G: state(G, c, a); X = c
    else:
        S = np.exp(2) * np.outer(v, v) + np.exp(-2) * np.outer((-v[1], v[0]), (-v[1], v[0])) if 'b=1' in st else np.eye(2); make = lambda G: G.coh(z[0], z[1], (1 - 1j * S[0, 1]) / S[0, 0]); X = np.array([z])
    rng = np.random.default_rng(3); R = (6 if st.startswith('leaf') else 16) * sg; r0 = np.sqrt(rng.random(40)) * R; th = rng.uniform(0, 6.283, 40); C = (X[:, None] + np.stack([r0 * np.cos(th), r0 * np.sin(th)], 1)[None]).reshape(-1, 2)
    if len(X) == 1: r0 = np.sqrt(rng.random(6000)) * R; th = rng.uniform(0, 6.283, 6000); C = X + np.stack([r0 * np.cos(th), r0 * np.sin(th)], 1)
    G = Grid.for_cloud(hb, sys, C[:, 0], C[:, 1]); r = Problem(G, sys, make(G), step=step).parts(np.ones((1, 1)))
    G0 = Grid(hb, np.abs(C[:, 0]).max() + 12 * sqrt(hb), max(pi * hb / (fine * sg), np.abs(C[:, 1]).max() + 12 * sqrt(hb))); q, p, B, dA = G0.amplitudes(make(G0), fine); Q = abs(B[:, 0]) ** 2; k = Q > 1e-10 * Q.max(); q, p, Q = q[k], p[k], Q[k]
    L = np.concatenate([classical(sys, q[i:i + 400000], p[i:i + 400000])[2] for i in range(0, len(q), 400000)]); r['Lgrid'] = r['L']; r['L'] = float((Q * L).sum() * dA); r['F'] = r['dS'] - r['L']; r['n0'] = float(Q.sum() * dA) - 1; return r


if __name__ == '__main__':
    out = []; seen = set()
    for r in R:
        key = (r['sys'], tuple(np.round(r['z'], 6)), r['state'])
        if key in seen or len(seen) >= 4: continue
        seen.add(key); print(key)
        for n in ((r['n'] * 2 // 3, r['n'], r['n'] * 4 // 3)):
            L = []
            for hb in (1e-2, 10 ** -2.5, 1e-3, 10 ** -3.5, 1e-4):
                q = one(r['sys'], n, r['z'], r['state'], hb); L.append((hb, q['F'], q['L'])); out.append(dict(sys=r['sys'], z=r['z'], state=r['state'], n=n, hb=hb, **q))
            print('   t %3d: ' % n + '  '.join('%.0e: F %+.5f (%+.1f sg^2, E %.2f)' % (h, F, F / (h / 2), E) for h, F, E in L), flush=True)
        q = one(r['sys'], r['n'], r['z'], r['state'], r['hb'], 0.3, 0.05); print('   grid check at the found point, spacings 0.3 and 0.05 sigma: %+.6f, norms %.0e %.0e' % (q['F'], max(map(abs, q['norm'])), q['n0']), flush=True)
        json.dump(out, open(_s.argv[1], 'w'))
