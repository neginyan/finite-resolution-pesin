"""recompute main numbers of the searches (a few minutes) and compare them with the stored results in ../data"""
import json, os, subprocess, sys, tempfile, numpy as np
from wehrl import *
from search import SYS, centers
from leaf import curve, state
from sysopt import make
bad = 0; O = '../data/'


def check(name, new, old, tol):
    global bad; ok = abs(new - old) <= tol; bad += not ok; print('%-86s %+.6f  stored %+.6f  %s' % (name, new, old, 'ok' if ok else 'DIFFERENT'), flush=True)


# A: pre-squeezed states, both directions
for b in (2, -2):
    s = 3.0; X = 8 * s * np.exp(2) + 9; G = Grid(1.0, X, X); S = lambda r: (lambda q, p, B, dA: -xlnx(abs(B[:, 0]) ** 2).sum() * dA)(*G.amplitudes(G.fock(0, 0, 1, r), .45))
    check('A: gain / ln s, s = 3, b = %+d (0.95 is broken for b = +2)' % b, (S(s * np.exp(b)) - S(np.exp(b))) / np.log(s), (np.log(np.cosh(b + np.log(s))) - np.log(np.cosh(b))) / np.log(s), 1e-6)
# D: coherent states
for r in json.load(open(O + 'dcheck.json')):
    if r['sys'] in ('kick2 n=2', 'pend t=3') and r['hb'] > 5e-4:
        z = r['z']; sg = sqrt(r['hb'] / 2); th = np.linspace(0, 6.283, 400); G = Grid.for_cloud(r['hb'], SYS[r['sys']], np.r_[[z[0] + k * sg * np.cos(th) for k in (4, 9, 14)]].ravel(), np.r_[[z[1] + k * sg * np.sin(th) for k in (4, 9, 14)]].ravel()); P = Problem(G, SYS[r['sys']], G.coh(*z)).parts(np.ones((1, 1))); check('D: S_t - S_0 - ln cosh Lambda, %s, hbar %.0e' % (r['sys'], r['hb']), P['dS'] - np.log(np.cosh(r['L0'])), r['err'], 1e-5)
# C: the positive excess of order sigma^2 in a fixed system (F10)
R = json.load(open(O + 'scal_1.json')) + json.load(open(O + 'scal_2.json'))
for r in R:
    n = (len(r['w']) - 3) // 5
    if r['hb'] in (1e-2, 1e-3) and n in (2, 4):
        w = np.array(r['w']); sg = sqrt(r['hb'] / 2); sys_ = make(w[:5 * n]); c = curve(sys_, w[5 * n:5 * n + 2], .15 + abs(w[-1]), .5 * sg); s = np.linspace(-1, 1, len(c)); a = np.sqrt(np.maximum(np.cos(np.pi * s / 2), 0)) ** 3; G = Grid.for_cloud(r['hb'], sys_, c[:, 0], c[:, 1])
        check('C: F of family F10, %d kicks, hbar %.0e' % (n, r['hb']), Problem(G, sys_, state(G, c, a), step=.3).parts(np.ones((1, 1)))['F'], r['F'][1], 1e-6)
# C: the most dangerous example (optimization)
f = tempfile.mktemp(suffix='.json'); subprocess.run([sys.executable, 'dangeropt.py', f, 'scan'], env=dict(os.environ, SCAN_T='5,6,7,8', SCAN_HB='1e-2,0.0031622776601683794'), check=True, stdout=subprocess.DEVNULL)
D = json.load(open(O + 'dangerscan.json')) + [r for r in json.load(open(O + 'dangeropt.json')) if r['sys'] == 'pend']
for r in json.load(open(f)):
    o = [q for q in D if q['T'] == r['T'] and abs(np.log(q['hb'] / r['hb'])) < 1e-6][0]; check('C: pendulum, optimized, t = %g, hbar %.1e' % (r['T'], r['hb']), r['Fcheck'], o['Fcheck'], 3e-3)
# C: a part of the main search
f = tempfile.mktemp(suffix='.json'); subprocess.run([sys.executable, 'search.py', f, '1e-2', 'kick2 n=1', 'pend t=1'], check=True, stdout=subprocess.DEVNULL); A = json.load(open(f)); B = json.load(open(O + 's_1e-2.json'))
for n in ('kick2 n=1', 'pend t=1'):
    m = lambda R, k: max(r['F'] for r in R if r['sys'] == n and r['kind'] == k)
    for k, t in (('direct', 1e-6), ('random', 1e-6), ('optimized', 3e-3)): check('C: largest F of the search, %s, %s' % (n, k), m(A, k), m(B, k), t)
print('all agree' if not bad else '%d DIFFERENT' % bad); sys.exit(bool(bad))
