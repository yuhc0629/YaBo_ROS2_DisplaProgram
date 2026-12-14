#!/usr/bin/env bash
# ==============================================================================
# Clean Full Teardown for Plan A Workbench
# Stops ROS2 nodes gracefully first (motor/LiDAR/camera cleanup), closes kiosk UI,
# and releases any leftover hardware locks.
# ==============================================================================

ROS_LAUNCH_PID="${1:-}"
sleep 0.35

echo "[Plan A] Closing kiosk browser & stopping ROS2 nodes cleanly..."
pkill -TERM -f "[f]irefox.*127\.0\.0\.1:8088" 2>/dev/null || true
pkill -TERM -f "[f]irefox.*--kiosk" 2>/dev/null || true

if [ -n "$ROS_LAUNCH_PID" ] && kill -0 "$ROS_LAUNCH_PID" 2>/dev/null; then
  kill -INT "$ROS_LAUNCH_PID" 2>/dev/null || true
fi
pkill -INT -f "[r]os2 launch m1_web_workbench" 2>/dev/null || true

sleep 2.0

PATTERNS=(
  "[r]os2 launch m1_web_workbench"
  "[s]tart_web_exhibition.sh"
  "[c]artographer_node"
  "[c]artographer_occupancy_grid_node"
  "[m]1_workbench_bridge"
  "[h]p60c_vision_node"
  "[m]1_joy_teleop"
  "[m]1_voice_node"
  "[a]record.*plughw"
  "[a]play.*m1_voice_play"
  "[j]oy_node"
  "[s]llidar_node"
  "[y]dlidar_ros2_driver_node"
  "[a]scamera_node"
  "[M]cnamu_driver_M1"
  "[r]obot_state_publisher"
  "[j]oint_state_publisher"
  "[s]tatic_transform_publisher"
)

for pat in "${PATTERNS[@]}"; do
  pkill -TERM -f "$pat" 2>/dev/null || true
done

for _ in 1 2 3 4 5; do
  alive=0
  for pat in "[m]1_workbench_bridge" "[h]p60c_vision_node" "[m]1_joy_teleop" "[s]llidar_node" "[a]scamera_node" "[M]cnamu_driver_M1"; do
    if pgrep -f "$pat" >/dev/null 2>&1; then
      alive=1
      break
    fi
  done
  [ "$alive" -eq 0 ] && break
  sleep 0.5
done

for pat in "${PATTERNS[@]}"; do
  pkill -KILL -f "$pat" 2>/dev/null || true
done

echo "[Plan A] All processes stopped and hardware resources released."
