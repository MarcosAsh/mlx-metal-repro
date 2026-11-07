#!/bin/zsh
# ab.sh ROUNDS: alternate ab.py under the stock and patched venvs, results in ab/
LOCK=~/dev/hunt-2026-10-21/tok/.lock
until mkdir $LOCK 2>/dev/null; do sleep 5; done
trap "rmdir $LOCK" EXIT
cd ~/dev/gemvt && mkdir -p ab
for r in $(seq 1 ${1:-4}); do
  for v in stock patched; do
    venv-$v/bin/python ab.py ab/${v}_$r.json || echo "$v round $r failed"
  done
done
venv-patched/bin/python compare.py ab > ab/compare.txt 2>&1
echo DONE >> ab/compare.txt
