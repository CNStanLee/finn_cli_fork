#!/bin/bash
# run_u55c_guard.sh <pkg_dir>: same measurement as run_u55c_pwr.sh (same sampler cadence and phases), plus HBM temperature
# and a guard: FPGA >= TMAX (default 85 C) or no sample for 10 s -> stop the host program, load the null xclbin, exit 20.
set -u
PKG=$(readlink -f "$1"); shift; NAME=$(basename "$PKG"); HERE=$(dirname "$(readlink -f "$0")"); TMAX=${TMAX:-85}
OUT=$HERE/results; mkdir -p "$OUT"; TS=$(date -u +%Y%m%dT%H%M%SZ); B=$OUT/${NAME}_$TS; DEV=0000:01:00.1
source /opt/xilinx/xrt/setup.sh >/dev/null 2>&1
exec 9>/tmp/u55c.lock; flock -n 9 || { echo "U55C lock busy"; exit 9; }
STOP=$B.stop; TMPJ=$B.tmp.json; TRIP=$B.trip
sampler() {
  echo "t,power_w,fpga_c,intvcc_c,hbm_c" > "$B.csv"
  while [ ! -e "$STOP" ]; do
    t=$(date +%s.%N)
    if xbutil examine -d $DEV -r electrical thermal -f JSON -o "$TMPJ" --force >/dev/null 2>&1; then
      python3 -I -c "
import json,sys;d=json.load(open(sys.argv[1]))['devices'][0]
th={x['description']:x['temp_C'] for x in d['thermals'] if x.get('is_present')=='true'}
print('%s,%s,%s,%s,%s'%(sys.argv[2],d['electrical']['power_consumption_watts'],th.get('FPGA',''),th.get('Int Vcc',''),th.get('FPGA HBM','')))" "$TMPJ" "$t" >> "$B.csv"
    fi
    sleep 0.3
  done
}
H=$(grep -l '^dell_smm$' /sys/class/hwmon/hwmon*/name | head -1); H=${H%/name}
hostsampler() { echo "t,ambient_c,cpu_c,cpu_fan_rpm,mb_fan_rpm" > "$B.host.csv"; while [ ! -e "$STOP" ]; do
  echo "$(date +%s.%N),$(( $(cat $H/temp1_input)/1000 )),$(( $(cat $H/temp2_input)/1000 )),$(cat $H/fan1_input),$(cat $H/fan2_input)" >> "$B.host.csv"; sleep 5; done; }
sampler 9>&- & SP=$!
hostsampler 9>&- & HP=$!
sleep ${PAD:-10}
echo "PRE_LOAD,t=$(date +%s.%N)" > "$B.log"
(cd "$PKG" && exec ./run.sh "$@") >> "$B.log" 2>&1 & RP=$!
while kill -0 $RP 2>/dev/null; do
  L=$(tail -1 "$B.csv"); t=${L%%,*}; f=$(echo "$L" | cut -d, -f3); f=${f%.*}; why=""
  [[ $f =~ ^[0-9]+$ ]] && [ "$f" -ge "$TMAX" ] && why="FPGA $f C >= $TMAX C"
  [[ ${t%.*} =~ ^[0-9]+$ ]] && [ $(( $(date +%s) - ${t%.*} )) -gt 10 ] && why="no sensor sample for 10 s"
  if [ -n "$why" ]; then
    echo "GUARD: $why at $(date -u +%T); stopping the host program" | tee "$TRIP" >> "$B.log"
    kill -TERM $RP; for i in 1 2 3 4 5; do kill -0 $RP 2>/dev/null || break; sleep 1; done; kill -KILL $RP 2>/dev/null; break
  fi
  sleep 0.5
done
wait $RP; RC=$?
if [ -e "$TRIP" ]; then sleep 2; xbutil program -d $DEV -u "$HERE/r18_null/finn-accel.xclbin" >> "$B.log" 2>&1; echo "null xclbin load exit $?" >> "$B.log"; RC=20; fi
sleep ${PAD:-10}; touch "$STOP"; wait $SP $HP; rm -f "$STOP" "$TMPJ"
{ python3 -I "$HERE/summarize.py" "$B.log" "$B.csv" "$RC"
  python3 -I -c "
import sys;r=[l.split(',') for l in open(sys.argv[1]).read().split()[1:]]
print('HBM max %s C; FPGA at start %s C, at end %s C'%(max(int(x[4]) for x in r if x[4]),r[0][2],r[-1][2]))" "$B.csv"
  echo "temperatures by phase:"; python3 -I "$HERE/phase_temp.py" "$B.log" "$B.csv" "$B.host.csv"
  [ -e "$TRIP" ] && cat "$TRIP"; } > "$B.summary.txt"
cat "$B.summary.txt"; exit $RC
