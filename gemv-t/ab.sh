#!/bin/zsh
# ab.sh ROUNDS: alternate ab.py under the stock and patched venvs, results in ab/
LOCK=~/dev/hunt-2026-10-21/tok/.lock
until mkdir $LOCK 2>/dev/null; do sleep 5; done
trap "rmdir $LOCK" EXIT
cd ~/dev/gemvt && mkdir -p ab
for r in $(seq 1 ${1:-4}); do
  # Alternate which wheel goes first
  if (( r % 2 )); then order=(stock patched); else order=(patched stock); fi
  for v in $order; do
    ROUND=$r venv-$v/bin/python ab.py ab/${v}_$r.json || echo "$v round $r failed"
  done
done
venv-patched/bin/python compare.py ab > ab/compare.txt 2>&1
echo DONE >> ab/compare.txt
