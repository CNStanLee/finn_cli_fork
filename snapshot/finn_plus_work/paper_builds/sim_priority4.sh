#!/bin/bash
# 2026-12-17 18:30, sim_priority3.sh for r18-dense12; starts when the unit sim-priority has ended (that one ends with r18-hybrid12 and thaws what it froze).
# 2026-12-16 20:45, sim_priority.sh without acc-* (a frozen training would keep the GPU and its lock): whichever ResNet-18 build is in its node-connected simulation (hundreds of spinning threads that wait
# for each other every cycle) gets the cores alone: every other experiment service of mine is frozen until it is over (at most three
# hours) and then thawed. usage: systemd-run --user --unit=sim-priority --collect -q ./sim_priority.sh
while systemctl --user is-active -q sim-priority.service; do sleep 10; done
LEADERS="r18-dense12"; L=/mnt/data6/finn_plus_work/paper_builds/sim_priority.log; leader=""; since=0; frozen=""
others() { systemctl --user list-units --no-legend --plain --state=active "x2-*" "x9-*" "x12-*" "x13-*" "x14-*" "x16-*" "x6-r18*" "r18-*" "dse-*" "fx-*" | awk '{print $1}' | sed 's/\.service//'; }
thaw() { for u in $frozen; do systemctl --user thaw $u.service 2>> $L; done; echo "$(date "+%F %T") thawed: $frozen" >> $L; frozen=""; leader=""; }
trap '[ -n "$frozen" ] && thaw' EXIT; trap 'exit 0' TERM INT
echo "$(date "+%F %T") start" >> $L; done_for=""
while for l in $LEADERS; do systemctl --user is-active -q $l.service && break; done; do
  if [ -z "$leader" ]; then
    for l in $LEADERS; do
      t=$(systemctl --user show $l.service -p TasksCurrent --value 2>/dev/null); [[ $t =~ ^[0-9]+$ ]] || t=0
      [ "$t" -le 300 ] && [ "$done_for" = "$l" ] && done_for=""
      if [ "$t" -gt 300 ] && [ "$done_for" != "$l" ]; then
        leader=$l; since=$(date +%s); for u in $(others); do [ $u = $l ] || { systemctl --user freeze $u.service 2>> $L && frozen="$frozen $u"; }; done
        echo "$(date "+%F %T") $l has $t tasks, frozen:$frozen" >> $L; break
      fi
    done
  else
    t=$(systemctl --user show $leader.service -p TasksCurrent --value 2>/dev/null); [[ $t =~ ^[0-9]+$ ]] || t=0
    if [ "$t" -le 300 ]; then thaw; elif [ $(( $(date +%s) - since )) -gt 10800 ]; then done_for=$leader; thaw; fi
  fi
  sleep 10
done
