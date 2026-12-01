#!/bin/bash
# Run the standalone BNNS repro over a grid of M and sizes, one process each.
clang -O1 -o bnns_bf16 bnns_bf16.c -framework Accelerate 2>&1 | grep -v warning
for dt in bf16 f16; do
  for ta in 0 1; do
    for kn in "8 8" "64 64" "256 256" "1000 513" "4096 128"; do
      set -- $kn
      bad=""
      for M in $(seq 1 64) 100 128 255 256; do
        ./bnns_bf16 $dt $ta $M $1 $2 >/dev/null 2>&1
        rc=$?
        [ $rc -ne 0 ] && bad="$bad $M:rc$rc"
      done
      echo "dtype=$dt transA=$ta K=$1 N=$2 failing M:${bad:- none}"
    done
  done
done
