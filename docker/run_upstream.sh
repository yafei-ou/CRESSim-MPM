#!/bin/bash
# Run the authors' own tests and examples. The programs with a window run on a
# virtual display; after SECONDS_EACH a picture is taken and Escape closes them.
set -u
OUT="${OUT_DIR:-$(mktemp -d)}"
mkdir -p "$OUT"
cd /opt/cressim/assets || exit 1
bad=0
note() { # name exit-code log
    local errors
    errors=$(grep -c '\[ERROR\]' "$3")
    echo "[upstream] $1: exit $2, $errors logged errors"
    if [ "$2" -ne 0 ] || [ "$errors" -ne 0 ]; then bad=1; fi
}
for t in test_svd test_trimesh test_sdf_geometry test_thread test_multi_scene test_benchmark; do
    timeout 300 "$t" > "$OUT/$t.log" 2>&1
    note "$t" $? "$OUT/$t.log"
done
grep -B1 'Execution time' "$OUT/test_benchmark.log" | grep -oE 'Num particles: [0-9]+|: [0-9.]+ ms'

export DISPLAY=:7
Xvfb :7 -screen 0 800x600x24 +extension GLX > "$OUT/xvfb.log" 2>&1 &
xpid=$!
sleep 3
shot() { # name seconds command...
    local name=$1 secs=$2 pid
    shift 2
    timeout 120 "$@" > "$OUT/$name.log" 2>&1 &
    pid=$!
    sleep "$secs"
    import -window root "$OUT/$name.png"
    # held for a second: the viewer reads the key once per frame
    xdotool search --name Visualizer windowfocus
    xdotool keydown Escape sleep 1 keyup Escape
    wait $pid
    note "$name" $? "$OUT/$name.log"
}
S="${SECONDS_EACH:-8}"
shot example_cutting "$S" example_cutting
shot example_object_creation "$S" example_object_creation sphere.obj
shot example_c_api "$S" example_c_api
for t in test_c_api test_connected_line test_object_creation test_rigid_collision test_rigid_coupling; do
    shot "$t" "$S" "$t"
done
kill $xpid
wait $xpid
if [ $bad -eq 0 ]; then echo "[upstream] RESULT: PASS"; else echo "[upstream] RESULT: FAIL"; fi
exit $bad
