"""collect the results of the searches.   usage: tables.py > ../data/tables.txt"""
import json, glob, os, numpy as np
O = '../data/'; rows = []
for f in ('s_1e-2', 's_3e-3', 's_1e-3', 's_1e-4', 's_1e-4b', 's_1e-4c'):
    if os.path.exists(O + f + '.json'): rows += json.load(open(O + f + '.json'))
bad = [r for r in rows if max(map(abs, r['norm'])) > 1e-6]; good = [r for r in rows if max(map(abs, r['norm'])) <= 1e-6]
fl = json.load(open(O + 'flagged.json')); good += fl; lf = json.load(open(O + 'leaf.json')) if os.path.exists(O + 'leaf.json') else []
for r in lf: r['state'] = 'F8 leaf %.2f' % r['half']; r['kind'] = 'leaf'
good += [r for r in lf if max(map(abs, r['norm'])) <= 1e-6]
print('rows: %d used, %d left out because the box lost more than 1e-6 of the norm (the squeezed ones among them were repeated in flagged.json)' % (len(good), len(bad)))
print('largest F among the rows left out: %+.4f (norm error %.0e)' % max((r['F'], max(map(abs, r['norm']))) for r in bad))
H = sorted({r['hb'] for r in good}, reverse=True); fam = lambda r: r['kind'] if r['kind'] not in ('direct',) else r['state'].split()[0]
print('\nlargest F = dS - E[Lambda_t] by family (columns: hbar)\n| family | n | ' + ' | '.join('%.0e' % h for h in H) + ' |')
for k in ('F1', 'F2', 'F4', 'F5', 'random', 'optimized', 'leaf'):
    s = [r for r in good if fam(r) == k]; print('| %s | %d | ' % (k, len(s)) + ' | '.join('%+.4f' % max([r['F'] for r in s if r['hb'] == h], default=np.nan) for h in H) + ' |')
b = [r for r in good if r['kind'] == 'optimized backward']; print('| backward (S_0 - S_t - E) | %d | ' % len(b) + ' | '.join('%+.4f' % max(r['value'] for r in b if r['hb'] == h) for h in H) + ' |')
print('states of the main search with F > 0:', [(r['sys'], r['center'], r['hb'], r['state'], round(r['F'], 6)) for r in good if r['F'] > 0])
g = [r for r in good if r['kind'] != 'optimized backward']
import sys; sys.path.insert(0, '.')
from wehrl import classical
from search import SYS
for h in H:
    s = [(r['dS'] - float(classical(SYS[r['sys']], [r['z'][0]], [r['z'][1]])[2][0]), r['sys'], r['center'], r['half']) for r in lf if r['hb'] == h and max(map(abs, r['norm'])) <= 1e-6]; m = max(s); print('P2 on the leaf states of fixed length, hbar %.0e: %d of %d above by more than 0.01, largest %+.3f (%s, %s, half-length %.2f)' % (h, sum(x[0] > .01 for x in s), len(s), *m))
print('\nfalse claims: largest excess, and number of states above by more than 0.01\n| claim | ' + ' | '.join('%.0e' % h for h in H) + ' |')
for nm, fn, sel in (('P1: 0.9 E[Lambda]', lambda r: r['dS'] - .9 * r['L'], lambda r: True), ('P1: 0.95 E[Lambda]', lambda r: r['dS'] - .95 * r['L'], lambda r: True), ('P2: Lambda_t(z0) at the centre, all states', lambda r: r['dS'] - r['L0'], lambda r: 'L0' in r),
                    ('P2: the same, coherent states only', lambda r: r['dS'] - r['L0'], lambda r: r['state'] == 'F1 squeezed b=+0'), ('P2: the same, squeezed |b| = 1', lambda r: r['dS'] - r['L0'], lambda r: r['state'] in ('F1 squeezed b=+1', 'F1 squeezed b=-1')), ('P3: E[ln cosh Lambda]', lambda r: r['dS'] - r['lncosh'], lambda r: True)):
    out = []
    for h in H:
        s = [r for r in g if r['hb'] == h and sel(r)]; v = np.array([fn(r) for r in s]); i = int(v.argmax()); out.append('%+.3f (%d of %d; %s, %s)' % (v[i], (v > .01).sum(), len(v), s[i]['sys'], s[i]['state'].replace('squeezed ', '')))
    print('| %s | ' % nm + ' | '.join(out) + ' |')
D = json.load(open(O + 'dangerscan.json')) + [r for r in json.load(open(O + 'dangeropt.json')) if r['sys'] == 'pend'] + json.load(open(O + 'dangersmall.json'))
T = sorted({r['T'] for r in D}); h4 = sorted({round(np.log10(r['hb']), 2) for r in D}, reverse=True); val = {(r['T'], round(np.log10(r['hb']), 2)): r['Fcheck'] for r in D}
print('\nmost dangerous example: pendulum, optimized near the unstable point, F on the finer grids\n| t | ' + ' | '.join('hbar = 10^%.1f' % h for h in h4) + ' |')
for t in T: print('| %g | ' % t + ' | '.join('%+.4f' % val[t, h] if (t, h) in val else '' for h in h4) + ' |')
c = sorted((np.sqrt(10 ** h / 2) * np.exp(t), v, t, h) for (t, h), v in val.items()); print('the same numbers ordered by x = sigma e^t:\n' + '  '.join('x=%.1f:%+.4f(t=%g)' % (x, v, t) for x, v, t, h in c))
print('\nfixed systems of family F10, F/sigma^2 for hbar = 3e-2 ... 1e-4')
R = json.load(open(O + 'scal_1.json')) + json.load(open(O + 'scal_2.json')); W = []
for r in R:
    if r['w'] not in W: W.append(r['w'])
for w in W: s = [r for r in R if r['w'] == w]; print('kicks %d, E[Lambda] %.2f: ' % ((len(w) - 3) // 5, s[-1]['L']) + '  '.join('%.0e: %+.6f (%+.2f)' % (r['hb'], r['F'][1], 2 * r['F'][1] / r['hb']) for r in s))
L = [r for f in ('lo_1e-2', 'lo_3e-3') if os.path.exists(O + f + '.json') for r in json.load(open(O + f + '.json'))]
for h in sorted({r['hb'] for r in L}, reverse=True): s = [r for r in L if r['hb'] == h]; m = max(s, key=lambda r: r['F']); print('F9 (optimization along the leaves) hbar %.0e: %d runs, largest F %+.5f (%s %s), number with F>0: %d' % (h, len(s), m['F'], m['sys'], m['center'], sum(r['F'] > 0 for r in s)))
q = json.load(open(O + 'twodof.json')); ok = [r for r in q if abs(r['norm']) < 0.02]; m = max(ok, key=lambda r: r['F']); print('two degrees of freedom: %d states, %d usable (norm within 2%%), largest F %+.3f +- %.3f; the others: %s' % (len(q), len(ok), m['F'], m['err'], [(round(r['F'], 2), round(r['err'], 2), round(r['norm'], 2)) for r in q if r not in ok]))
