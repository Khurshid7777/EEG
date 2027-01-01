#!/usr/bin/env bash
# The whole suite, one process per file, four at a time: bash scripts/run_tests.sh [processes]
# Every file runs; the output of a failed one is printed. "No tests collected" (5) is allowed: a file may be skipped as a whole.
set -u
cd "$(dirname "$0")/.."
export LOGS; LOGS="$(mktemp -d)"
export OMP_NUM_THREADS=1
one() { python -m pytest "$1" -q -rf > "$LOGS/$(basename "$1").log" 2>&1; local c=$?; [ $c -eq 0 ] || [ $c -eq 5 ] || echo "$1" >> "$LOGS/failed"; }
export -f one
n=$(ls tests/test_*.py | wc -l)
ls -S tests/test_*.py | xargs -P "${1:-4}" -I{} bash -c 'one "$1"' _ {}
done_=$(ls "$LOGS"/*.log | wc -l)
if [ "$done_" -ne "$n" ]; then echo "ran $done_ of $n files"; exit 1; fi
if [ -e "$LOGS/failed" ]; then while read -r f; do echo "=== $f"; tail -n 60 "$LOGS/$(basename "$f").log"; done < "$LOGS/failed"; echo "failed: $(wc -l < "$LOGS/failed") of $n files"; exit 1; fi
echo "passed: $n files"
