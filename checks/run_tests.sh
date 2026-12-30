#!/usr/bin/env bash
# Run the whole suite in independent parts, side by side, and print the totals. Serial: python -m pytest.
# Usage: checks/run_tests.sh   (PYTHON=... to choose the interpreter; default: the one on the path)
# GROMACS is used if `gmx` or `gmx_plumed` is on the path. Exit status: 1 if any part failed.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
PYTHON="${PYTHON:-python}"
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=2
unset PYTHONSAFEPATH
if [ "$(nproc)" -gt 4 ] && command -v taskset >/dev/null; then # leave two threads to whoever works here
    taskset -cp "0-$(($(nproc) - 3))" $$ >/dev/null
fi
if ! command -v gmx >/dev/null && gmx="$(command -v gmx_plumed)"; then
    mkdir "$work/bin" && ln -s "$gmx" "$work/bin/gmx"
    export PATH="$work/bin:$PATH" GMXLIB="${GMXLIB:-$(dirname "$(dirname "$(realpath "$gmx")")")/share/gromacs/top}"
fi

part() { # part NAME FILE [-k EXPRESSION]
    local name="$1" status
    shift
    "$PYTHON" -m pytest -rs -p no:cacheprovider --basetemp="$work/$name.tmp" "$@" >"$work/$name.txt" 2>&1
    status=$?
    rm -rf -- "$work/$name.tmp"
    [ "$status" = 5 ] && status=0 # nothing to run: a file whose needs are not installed
    echo "$status" >"$work/$name.status"
    echo "$name: $(tail -n 1 "$work/$name.txt")"
}

for file in tests/test_*.py; do
    name="$(basename "$file" .py)"
    case "$name" in # the slow files, in parts that together select every test once
        test_windowpack)
            part "${name}_1" "$file" -k "direct_indexing and False" &
            part "${name}_2" "$file" -k "direct_indexing and True" &
            part "${name}_3" "$file" -k "averages_and_offsets" &
            part "${name}_4" "$file" -k "not (direct_indexing or averages_and_offsets)" &
            ;;
        test_referees)
            part "${name}_1" "$file" -k "mujoco" &
            part "${name}_2" "$file" -k "not mujoco" &
            ;;
        *) part "$name" "$file" & ;;
    esac
done
wait
grep -hE "^(FAILED|ERROR|SKIPPED)" "$work"/*.txt
grep -hoE "[0-9]+ (passed|failed|skipped|errors?)\b" "$work"/*.txt |
    awk '{ total[$2] += $1 } END { for (k in total) printf "%s %s  ", total[k], k; print "" }'
! grep -qvx 0 "$work"/*.status
