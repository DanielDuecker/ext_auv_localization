#!/bin/bash
# Headless demo: roscore + upstream EKF node (src/ekf_node.py) + synthetic tank (docker/sim_tank.py).
# Extra args are passed to sim_tank as private params, e.g.  _duration:=60 _noise:=0.02
set -e
source /catkin_ws/devel/setup.bash
export PYTHONPATH=/catkin_ws/src/ext_auv_localization/docker/shim:$PYTHONPATH
LOG=/tmp/ekf_node.log
roscore > /tmp/roscore.log 2>&1 &
until rostopic list > /dev/null 2>&1; do sleep 0.5; done
echo "[demo] roscore up; starting upstream ekf_node.py (symbolic Jacobians for 6 cameras)..."
python -u /catkin_ws/src/ext_auv_localization/src/ekf_node.py > $LOG 2>&1 &
EKF=$!
for i in $(seq 1 600); do
  [ "$(grep -c '^Done!' $LOG)" -ge 6 ] && break
  kill -0 $EKF 2>/dev/null || { cat $LOG; echo "[demo] RESULT: FAIL (ekf_node died)"; exit 1; }
  sleep 0.5
done
echo "[demo] ekf_node ready ($(grep -c '^Done!' $LOG) cameras initialised)"
set +e
python -u /catkin_ws/src/ext_auv_localization/docker/sim_tank.py "$@"
RC=$?
echo "[demo] ekf_node log tail:"; tail -n 5 $LOG
kill $EKF 2>/dev/null; kill %1 2>/dev/null
exit $RC
