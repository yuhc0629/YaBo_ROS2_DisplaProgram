#!/usr/bin/env bash
# ==============================================================================
# Plan A One-Click Exhibition Launcher (RDK X5 + Rosmaster M1 Web Workbench)
# Does NOT modify factory ~/yahboomcar_ros2_ws or autostart files.
# ==============================================================================
set -e

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8088}"
DEADMAN="${REQUIRE_DEADMAN:-false}"

echo "[Plan A] Stopping conflicting factory handle_control processes (temporary, current session only)..."
pkill -f "Mcnamu_driver_M1" 2>/dev/null || true
pkill -f "yahboom_joy_M1" 2>/dev/null || true
pkill -f "yahboomcar_joy_launch.py" 2>/dev/null || true
pkill -f "joy_node" 2>/dev/null || true
sleep 1

# Source ROS2 + Factory Drivers + This Independent Workspace
source /opt/ros/humble/setup.bash
[ -f /opt/tros/humble/setup.bash ] && source /opt/tros/humble/setup.bash
source "$HOME/yahboomcar_ros2_ws/software/library_ws/install/setup.bash"
source "$HOME/yahboomcar_ros2_ws/yahboomcar_ws/install/setup.bash"
source "$WS_DIR/install/setup.bash"

export ROS_DOMAIN_ID=61
export ROBOT_TYPE=M1
export RPLIDAR_TYPE=tmini
export CAMERA_TYPE=nuwa
export INIT_SERVO_S1=90
export INIT_SERVO_S2=30

echo "[Plan A] Launching Rosmaster M1 Web SLAM & Telemetry Workbench (ROS_DOMAIN_ID=$ROS_DOMAIN_ID)..."
ros2 launch m1_web_workbench m1_web_exhibition.launch.py \
  http_port:="$PORT" require_deadman:="$DEADMAN" &
ROS_PID=$!

trap 'echo "[Plan A] Shutting down..."; kill $ROS_PID 2>/dev/null || true; wait $ROS_PID 2>/dev/null || true' EXIT INT TERM

sleep 4

# Open Fullscreen Kiosk on the 10-inch HDMI display
export DISPLAY="${DISPLAY:-:0}"
if [ -z "$NO_BROWSER" ] && command -v firefox >/dev/null 2>&1; then
  echo "[Plan A] Opening Firefox --kiosk http://127.0.0.1:${PORT} on DISPLAY=$DISPLAY"
  firefox --kiosk "http://127.0.0.1:${PORT}" &
fi

echo "[Plan A] Running! Workbench URL: http://$(hostname -I | awk '{print $1}'):${PORT}"
wait $ROS_PID
