#!/bin/bash
# Everything from the beginning: about 3 hours for the searches and several hours for the data of the figures on two cores, up to 5 GB of memory.
# Overwrites data/ ; not needed for the checks in run_all.sh.  Python 3 with numpy, scipy, matplotlib; gcc with OpenMP.
set -e; unset PYTHONSAFEPATH; cd "$(dirname "$0")/numerics"; D=../data; S3=3.1622776601683794e-3; export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC push.c -o libpush.so -lm; gcc -O3 -march=native -fopenmp lyap.c -o lyap -lm
# Fig. 1
python3 fig1_data.py $D/f_K5_1e-2.json 5 1e-2 48 10; python3 fig1_data.py $D/f_K5_1e-3.json 5 1e-3 48 8; python3 fig1_data.py $D/f_K5_1e-4.json 5 1e-4 48 7 2
for h in 1e-2 1e-3 1e-4; do python3 fig1_data.py $D/f_K05_$h.json 0.5 $h 48 40; done
./lyap 5 300 20000 > ../figures/lyap_K5.txt; ./lyap 0.5 200 60000 > ../figures/lyap_K05.txt
# searches
python3 check_linear.py; python3 dcheck.py $D/dcheck.json; python3 more.py local
python3 search.py $D/s_1e-2.json 1e-2; python3 search.py $D/s_3e-3.json $S3; python3 search.py $D/s_1e-3.json 1e-3
python3 search.py $D/s_1e-4.json 1e-4 "kick0.5 n=3" "kick2 n=1" "kick2 n=2" "kick2 n=3" "kick5 n=1"; python3 search.py $D/s_1e-4b.json 1e-4 "pend t=1" "pend t=3" "shaken t=1" "shaken t=3"
python3 flagged.py $D/flagged.json; python3 leaf.py $D/leaf.json 1e-2 $S3 1e-3 1e-4
python3 leafopt.py $D/lo_1e-2.json 1e-2 1.5; python3 leafopt.py $D/lo_3e-3.json $S3 1.0
# the stored so_*.json (random search over systems, sysopt.py) are used here
python3 sysgrow.py $D/sg_1.json $D/so_1.json 1e-2 5; python3 scaling.py $D/scal_1.json $D/so_1.json; python3 scaling.py $D/scal_2.json $D/sg_1.json
python3 excess.py $S3 "kick5 n=3" max; python3 leafoptcheck.py "kick5 n=3" max 1.0 1e-2 $S3; python3 leafoptcheck.py "kick5 n=2" steep 1.5 1e-2 $S3
python3 leafoptcheck32.py "kick5 n=3" max 0.5 $S3 1e-3 0.00031622776601683794
python3 more.py long; python3 danger.py $D/danger.json; python3 more.py twodof; python3 roundtrip.py $D/roundtrip.json
# Fig. 2
python3 dangeropt.py $D/dangeropt.json; python3 dangeropt.py $D/dangerscan.json scan; python3 dangersmall.py $D/dangersmall.json
python3 classical_transport.py $D/transport.json 6:1e-2 7:1e-2 8:1e-2 6:$S3 7:$S3 6:1e-3 7:1e-3; python3 classical_transport.py $D/transport2.json 5:1e-2 5:$S3 5:1e-3 8:$S3 8:1e-3
python3 tables.py > $D/tables.txt
