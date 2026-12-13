#!/usr/bin/env bash
# ==============================================================================
# Plan A One-Click Exhibition Launcher (RDK X5 + Rosmaster M1 Web Workbench)
# Does NOT modify factory ~/yahboomcar_ros2_ws or autostart files.
# ==============================================================================
set -e

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PORT="${PORT:-8088}"
MJPEG_PORT="${MJPEG_PORT:-8089}"
DEADMAN="${REQUIRE_DEADMAN:-false}"
LIDAR="${LIDAR_TYPE:-c1}"
ENABLE_SLAM="${ENABLE_SLAM:-false}"

echo "[Plan A] Stopping conflicting factory/previous processes (current session only)..."
pkill -TERM -f "ros2 launch m1_web_workbench" 2>/dev/null || true
pkill -TERM -f "ros2 launch m1_rviz_rgbd_slam" 2>/dev/null || true
for pat in Mcnamu_driver_M1 yahboom_joy_M1 yahboomcar_joy_launch.py joy_node sllidar_node ydlidar_ros2_driver_node ascamera_node m1_workbench_bridge hp60c_vision_node cartographer_node cartographer_occupancy_grid_node robot_state_publisher joint_state_publisher static_transform_publisher m1_joy_teleop rviz2 firefox; do
  pkill -TERM -f "$pat" 2>/dev/null || true
done
sleep 2
pkill -KILL -f "Mcnamu_driver_M1" 2>/dev/null || true
pkill -KILL -f "ascamera_node" 2>/dev/null || true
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

echo "[Plan A] Launching Rosmaster M1 BPU+LiDAR Fusion Workbench (LIDAR=$LIDAR, ENABLE_SLAM=$ENABLE_SLAM, ROS_DOMAIN_ID=$ROS_DOMAIN_ID)..."
ros2 launch m1_web_workbench m1_web_exhibition.launch.py \
  lidar_type:="$LIDAR" http_port:="$PORT" mjpeg_port:="$MJPEG_PORT" enable_slam:="$ENABLE_SLAM" require_deadman:="$DEADMAN" &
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
