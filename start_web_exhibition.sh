#!/usr/bin/env bash
# ==============================================================================
# Plan A One-Click Exhibition Launcher (RDK X5 + Rosmaster M1 Web Workbench)
# Supports optional BOOT_DELAY_SEC (e.g. 10s for unattended booth boot).
# ==============================================================================
set -e

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8088}"
MJPEG_PORT="${MJPEG_PORT:-8089}"
DEADMAN="${REQUIRE_DEADMAN:-false}"
LIDAR="${LIDAR_TYPE:-c1}"
ENABLE_SLAM="${ENABLE_SLAM:-false}"
BOOT_DELAY="${BOOT_DELAY_SEC:-0}"

if [ "$BOOT_DELAY" -gt 0 ] 2>/dev/null; then
  echo "[Plan A] Boot delay ${BOOT_DELAY}s: waiting for USB sensors, network & desktop..."
  sleep "$BOOT_DELAY"
fi

echo "[Plan A] Stopping conflicting factory/previous processes (current session only)..."
pkill -TERM -f "[r]os2 launch m1_web_workbench" 2>/dev/null || true
pkill -TERM -f "[r]os2 launch m1_rviz_rgbd_slam" 2>/dev/null || true
for pat in "[M]cnamu_driver_M1" "[y]ahboom_joy_M1" "[y]ahboomcar_joy_launch.py" "[j]oy_node" "[s]llidar_node" "[y]dlidar_ros2_driver_node" "[a]scamera_node" "[m]1_workbench_bridge" "[h]p60c_vision_node" "[c]artographer_node" "[c]artographer_occupancy_grid_node" "[r]obot_state_publisher" "[j]oint_state_publisher" "[s]tatic_transform_publisher" "[m]1_joy_teleop" "[m]1_voice_node" "[a]record.*plughw" "[a]play.*m1_voice_play" "[r]viz2" "[f]irefox.*127\.0\.0\.1:8088" "[f]irefox.*--kiosk"; do
  pkill -TERM -f "$pat" 2>/dev/null || true
done
sleep 2
pkill -KILL -f "[M]cnamu_driver_M1" 2>/dev/null || true
pkill -KILL -f "[a]scamera_node" 2>/dev/null || true
sleep 1

# Source ROS2 + Factory Drivers + This Independent Workspace
source /opt/ros/humble/setup.bash
[ -f /opt/tros/humble/setup.bash ] && source /opt/tros/humble/setup.bash
source "$HOME/yahboomcar_ros2_ws/software/library_ws/install/setup.bash"
source "$HOME/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash"
source "$WS_DIR/install/setup.bash"

export ROS_DOMAIN_ID=61
export ROBOT_TYPE=M1
export RPLIDAR_TYPE="$LIDAR"
export CAMERA_TYPE=nuwa
export INIT_SERVO_S1=90
export INIT_SERVO_S2=30

echo "[Plan A] Launching Rosmaster M1 BPU+LiDAR+Gesture Workbench (LIDAR=$LIDAR, ENABLE_SLAM=$ENABLE_SLAM, ROS_DOMAIN_ID=$ROS_DOMAIN_ID)..."
ros2 launch m1_web_workbench m1_web_exhibition.launch.py   lidar_type:="$LIDAR" http_port:="$PORT" mjpeg_port:="$MJPEG_PORT" enable_slam:="$ENABLE_SLAM" require_deadman:="$DEADMAN" &
ROS_PID=$!
FIREFOX_PID=""

# Guard against late-booting factory handle_control.sh (t~19s) spawning a second Mcnamu_driver_M1
(
  for _ in $(seq 1 18); do
    pkill -TERM -f "[y]ahboomcar_joy_launch.py" 2>/dev/null || true
    pkill -TERM -f "[y]ahboom_joy_M1" 2>/dev/null || true
    for dp in $(pgrep -f "[M]cnamu_driver_M1" 2>/dev/null || true); do
      ppid=$(ps -o ppid= -p "$dp" 2>/dev/null | tr -d ' ')
      if [ -n "$ppid" ] && [ "$ppid" != "$ROS_PID" ]; then
        kill -TERM "$dp" 2>/dev/null || true
      fi
    done
    sleep 2
  done
) &
GUARD_PID=$!

cleanup() {
  echo "[Plan A] Shutting down workbench & freeing resources..."
  [ -n "$GUARD_PID" ] && kill "$GUARD_PID" 2>/dev/null || true
  [ -n "$FIREFOX_PID" ] && kill "$FIREFOX_PID" 2>/dev/null || true
  if [ -n "$ROS_PID" ] && kill -0 "$ROS_PID" 2>/dev/null; then
    kill -INT "$ROS_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6; do
      kill -0 "$ROS_PID" 2>/dev/null || break
      sleep 0.5
    done
    kill -TERM "$ROS_PID" 2>/dev/null || true
    wait "$ROS_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

# Keep 10-inch booth display awake and wait until HTTP server is ready
export DISPLAY="${DISPLAY:-:0}"
export XAUTHORITY="${XAUTHORITY:-$HOME/.Xauthority}"
xset s off -dpms 2>/dev/null || true

for _ in $(seq 1 30); do
  if ! kill -0 "$ROS_PID" 2>/dev/null; then
    break
  fi
  if curl -s -o /dev/null "http://127.0.0.1:${PORT}/" 2>/dev/null; then
    break
  fi
  sleep 1
done

if [ -z "$NO_BROWSER" ] && command -v firefox >/dev/null 2>&1; then
  rm -f "$HOME/.mozilla/firefox"/*/sessionstore-backups/recovery.* "$HOME/.mozilla/firefox"/*/.parentlock 2>/dev/null || true
  echo "[Plan A] Opening Firefox --kiosk http://127.0.0.1:${PORT} on DISPLAY=$DISPLAY"
  MOZ_CRASHREPORTER_DISABLE=1 firefox --kiosk "http://127.0.0.1:${PORT}" &
  FIREFOX_PID=$!
fi

echo "[Plan A] Running! Workbench URL: http://$(hostname -I | awk '{print $1}'):${PORT}"
wait $ROS_PID
