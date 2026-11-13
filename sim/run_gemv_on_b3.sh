#!/bin/sh
# Run the GEMV check at the real array size, on b3.
#
# Why b3: S=128 needs >22 GB of RAM to verilate and the local box has ~30 GB
# total with essentially none free. b3 has 62 GB (59 available). This is the
# same constraint that put the original S=128 array check there.
#
# Usage:  sh sim/run_gemv_on_b3.sh [R...]     (default: R=1 2 4)
set -e

REMOTE=${REMOTE:-b3}
DEST=${DEST:-infchip}
SIDE=${ARRAY_S:-128}
KB=${K_BLOCK:-256}
NK=${N_KB:-10}
RS_LIST=${*:-"1 2 4"}

echo "[sync] rtl + gemv bench -> $REMOTE:~/$DEST"
tar -cf - rtl sim/tb_gemv.cpp sim/run_gemv_b3.py | \
    ssh "$REMOTE" "mkdir -p ~/$DEST && tar -C ~/$DEST -xf -"

echo
for R in $RS_LIST; do
    echo "=== S=$SIDE K_BLOCK=$KB N_KB=$NK R_SPLIT=$R ==="
    ssh "$REMOTE" "cd ~/$DEST && ARRAY_S=$SIDE K_BLOCK=$KB N_KB=$NK R_SPLIT=$R \
        python3 sim/run_gemv_b3.py" 2>&1 | \
        grep -E 'GEMV check|stream cycles|expected|k-blocked|reduced row|PASS|FAIL|verilate|MemoryError' || true
    echo
done
