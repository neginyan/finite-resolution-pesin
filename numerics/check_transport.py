"""One point of Fig. 2 (t = 5, hbar = 1e-2): the state is optimized again, its Wigner function is carried by the classical flow alone and blurred; compared with figures/fig2_data.csv.  Needs libpush.so (run_all.sh builds it)."""
import csv, json, subprocess, sys, tempfile
f = tempfile.mktemp(suffix='.json'); subprocess.run([sys.executable, 'classical_transport.py', f, '5:0.01'], check=True); r = json.load(open(f))[0]
s = [x for x in csv.DictReader(open('../figures/fig2_data.csv')) if float(x['t']) == 5 and abs(float(x['hbar']) - .01) < 1e-9][0]; a, b = float(s['excess_quantum']), float(s['excess_classical_flow'])
ok = abs(r['quantum'] - a) < 2e-3 and abs(r['classical'][1] - b) < 2e-3; print('quantum %.4f (stored %.4f), classical flow %.4f (stored %.4f)  %s' % (r['quantum'], a, r['classical'][1], b, 'ok' if ok else 'FAILED')); sys.exit(not ok)
