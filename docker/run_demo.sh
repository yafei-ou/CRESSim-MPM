#!/bin/bash
# Default demo: Fig. 3 of the paper, then headless checks. Every criterion is printed
# with the limits that were fixed before the first run. The exit code only tells if the
# parts that worked in our replication still work; STRICT=1 asks for all criteria.
# MODE=fast skips the timing; REPEATS=n sets the number of timing runs (default 1).
set -u
OUT="${OUT_DIR:-$(mktemp -d)}"
mkdir -p "$OUT"
REPEATS="${REPEATS:-1}"
# Checks that did not meet our limits in the replication (see REPLICATION_LOG.md), and the
# thread on a layer of grid nodes, where rounding decides. They count only with STRICT=1.
OPEN='^(svd|resting_contact_PB|cutting_plane_(MLS|PB)|spine_and_edge_(MLS|PB)|thread_line_(MLS|PB))$'
nvidia-smi --query-gpu=name,temperature.gpu,utilization.gpu,memory.used --format=csv,noheader || exit 1
echo "[demo] load average: $(cut -d' ' -f1-3 /proc/loadavg); output in $OUT"

fig3=skipped
if [ "${MODE:-full}" != fast ]; then
    { fig3_bench_v1 v1.0.1 "$REPEATS"; fig3_bench current "$REPEATS"; } | grep '^FIG3' > "$OUT/fig3.csv"
    if python3 /opt/cressim/evaluate_fig3.py "$OUT/fig3.csv"; then fig3=PASS; else fig3=FAIL; fi
    nvidia-smi --query-gpu=temperature.gpu,utilization.gpu --format=csv,noheader
fi

run_checks() { # program name
    "$1" /opt/cressim/assets > "$OUT/$2_raw.log"
    grep -E '^(CHECK|INFO|SUMMARY)|\[ERROR\]' "$OUT/$2_raw.log" | tee "$OUT/$2.csv"
}
echo
echo "[demo] checks of this checkout:"
run_checks checks checks
echo
echo "[demo] the same checks with the patches of docker/patches (only for comparison):"
run_checks checks_fixed checks_fixed

# Working parts: group "paper" without the open checks, plus the cutting and thread
# checks away from the grid nodes. A missing summary line means that the program died.
bad=$(awk -F, -v open="$OPEN" '
    $1 == "CHECK" && $2 == "paper" && $4 != "PASS" && $3 !~ open { print $3 }
    $1 == "INFO" && $2 ~ /_off_grid$/ && $3 !~ /^PASS/ { print $2 }
    $1 == "SUMMARY" { done = 1 }
    END { if (!done) print "no_summary" }' "$OUT/checks.csv")
[ "$fig3" = FAIL ] && bad="$bad fig3"
failed=$(awk -F, '$1 == "CHECK" && $4 != "PASS" { print $3 }' "$OUT/checks.csv" | tr '\n' ' ')

echo
echo "[demo] Fig. 3: $fig3 (both versions)"
echo "[demo] this checkout: $(grep '^SUMMARY' "$OUT/checks.csv") | with the patches: $(grep '^SUMMARY' "$OUT/checks_fixed.csv")"
echo "[demo] criteria not met: ${failed:-none}"
if [ -z "$bad" ]; then echo "[demo] WORKING PARTS: PASS"; else echo "[demo] WORKING PARTS: FAIL ($(echo $bad))"; fi
[ -n "$bad" ] && exit 1
if [ "${STRICT:-0}" = 1 ] && [ -n "$failed" ]; then echo "[demo] STRICT: FAIL"; exit 1; fi
exit 0
