#!/bin/bash
# ./run_all.sh            the figures from the stored data and the checks of the theorems (a few minutes)
# ./run_all.sh full       the same and the check of the stored searches
# Logs go to out/.  The exit status is non-zero if a check fails.
set -u
unset PYTHONSAFEPATH                    # the scripts import helper modules from their own folder
export PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$(dirname "$0")" || exit 1
mkdir -p out; status=0
gcc -O3 -march=native -ffast-math -fopenmp -shared -fPIC numerics/push.c -o numerics/libpush.so -lm || { echo "FAILED  gcc"; exit 1; }
run () { d=$1; s=$2; shift 2; t0=$SECONDS; ( cd "$d" && python3 "$s.py" "$@" ) > "out/$s.log" 2>&1; r=$?
  if [ $r -eq 0 ] && ! grep -q -e FAILED -e DIFFERENT "out/$s.log"; then echo "ok      $d/$s.py  ($((SECONDS-t0)) s)"; else echo "FAILED  $d/$s.py"; tail -5 "out/$s.log"; status=1; fi; }
run figures fig1
run figures fig2
run numerics check_gaussian
run numerics check_rotor
run numerics steps_rotor
run numerics steps_pendulum
run numerics check_transport
if [ "${1:-}" = full ]; then run numerics check_searches; fi
echo "overall status: $status"; exit $status
