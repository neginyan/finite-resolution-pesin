"""collect the points of figure 2: quantum excess from the scans of the optimized states, classical transport from classical_transport.py
usage (in this folder): python3 fig2_collect.py ../data/dangerscan.json ../data/dangersmall.json ../data/transport.json ../data/transport2.json > fig2_data.csv"""
import json,sys,math
q={}; k=lambda T,h:(float(T),round(math.log10(h),2))
for f in sys.argv[1:3]:
    for r in json.load(open(f)): q[k(r['T'],r['hb'])]=r['Fcheck']
c={}
for f in sys.argv[3:5]:
    for r in json.load(open(f)): c[k(r['T'],r['hb'])]=r['classical'][1]; q.setdefault(k(r['T'],r['hb']),r['quantum'])
print('t,hbar,sigma_exp_t,excess_quantum,excess_classical_flow')
for (T,l) in sorted(q):
    h=10**l
    if T>=5: print('%g,%.6g,%.4f,%.5f,%s'%(T,h,math.sqrt(h/2)*math.exp(T),q[T,l],'%.5f'%c[T,l] if (T,l) in c else ''))
