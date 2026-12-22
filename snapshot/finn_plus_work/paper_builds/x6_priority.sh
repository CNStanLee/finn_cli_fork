#!/bin/bash
# 2026-12-16: while the ResNet-18 build (x6-r18) runs its node-connected simulation (some 500 spinning threads that wait for
# each other every cycle), freeze the other experiment services listed here; thaw them as soon as it is over, after at most
# three hours, and when this script ends. Frozen jobs keep their state and simply go on.
# usage: systemd-run --user --unit=x6-priority --collect -q ./x6_priority.sh
OTHERS="x2-next x2-l0 x14-seeds x16-unsw"; L=/mnt/data6/finn_plus_work/paper_builds/x6_priority.log
state=thawed; since=0
thaw() { for u in $OTHERS; do systemctl --user is-active -q $u.service && systemctl --user thaw $u.service 2>> $L; done; state=thawed; echo "$(date "+%F %T") thawed" >> $L; }
trap thaw EXIT; trap 'exit 0' TERM INT
while systemctl --user is-active -q x6-r18.service; do
  t=$(systemctl --user show x6-r18.service -p TasksCurrent --value); now=$(date +%s)
  if [ $state = thawed ] && [ "$t" -gt 300 ] && [ $since = 0 ]; then
    for u in $OTHERS; do systemctl --user is-active -q $u.service && systemctl --user freeze $u.service 2>> $L; done
    state=frozen; since=$now; echo "$(date "+%F %T") frozen, $t tasks in x6-r18" >> $L
  elif [ $state = frozen ] && { [ "$t" -le 300 ] || [ $((now - since)) -gt 10800 ]; }; then thaw; fi
  [ "$t" -le 300 ] && since=0
  sleep 15
done
