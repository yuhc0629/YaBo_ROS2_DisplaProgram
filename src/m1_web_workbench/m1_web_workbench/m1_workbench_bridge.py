#!/usr/bin/env python3
"""
Rosmaster M1 Real-Hardware Telemetry, Corridor LiDAR Analytics & BPU Fusion Bridge.

Performance & Runtime Mode Design:
  - Video streaming runs out-of-band on HTTP MJPEG (:8089/stream.mjpg) to avoid
    Base64 bloat, JSON serialization, and ROS2 DDS CompressedImage overhead.
  - Cartographer 2D SLAM is managed dynamically at runtime (`TOGGLE_SLAM` via
    gamepad SELECT / UI button): default OFF in tabletop turbo mode (frees ~190% CPU),
    instant ON whenever mobile mapping is desired!
"""

import json
import math
import os
import signal
import subprocess
import time
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.time import Time
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import Imu, LaserScan
from std_msgs.msg import Float32, String
from tf2_ros import Buffer, TransformListener
from yahboomcar_msgs.msg import ServoControl

from m1_web_workbench.ws_server import WorkbenchWebServer


def _quat_to_yaw(x, y, z, w):
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def _quat_to_rot_xy(qx, qy, qz, qw):
    r00 = 1.0 - 2.0 * (qy * qy + qz * qz)
    r01 = 2.0 * (qx * qy - qz * qw)
    r10 = 2.0 * (qx * qy + qz * qw)
    r11 = 1.0 - 2.0 * (qx * qx + qz * qz)
    return r00, r01, r10, r11


class RateCounter:
    def __init__(self, window=2.0):
        self.window = window
        self.stamps = deque()

    def tick(self):
        now = time.monotonic()
        self.stamps.append(now)
        self._prune(now)

    def _prune(self, now):
        cutoff = now - self.window
        while self.stamps and self.stamps[0] < cutoff:
            self.stamps.popleft()

    def hz(self):
        now = time.monotonic()
        self._prune(now)
        return round(len(self.stamps) / self.window, 1)


class M1WorkbenchBridgeNode(Node):
    def __init__(self):
        super().__init__('m1_workbench_bridge')

        self.declare_parameter('http_port', 8088)
        self.declare_parameter('mjpeg_port', 8089)
        self.declare_parameter('web_dir', '')
        self.declare_parameter('carto_cfg_dir', '')
        self.declare_parameter('slam_autostart', False)

        port = int(self.get_parameter('http_port').value)
        self.mjpeg_port = int(self.get_parameter('mjpeg_port').value)
        web_dir = str(self.get_parameter('web_dir').value)
        self.carto_cfg_dir = str(self.get_parameter('carto_cfg_dir').value)
        slam_autostart = bool(self.get_parameter('slam_autostart').value)

        if not web_dir:
            try:
                cand = Path(get_package_share_directory('m1_web_workbench')) / 'web'
                if cand.is_dir():
                    web_dir = str(cand)
            except Exception:
                pass
        if not web_dir:
            web_dir = str(Path(__file__).resolve().parent.parent / 'web')

        if not self.carto_cfg_dir:
            try:
                self.carto_cfg_dir = str(Path(get_package_share_directory('m1_web_workbench')) / 'config')
            except Exception:
                self.carto_cfg_dir = str(Path(__file__).resolve().parent.parent / 'config')

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self.laser_tf_cache = None

        self.rates = {k: RateCounter() for k in ('scan', 'vel', 'imu', 'map', 'cmd', 'vision')}
        self.pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'vx': 0.0, 'vy': 0.0, 'wz': 0.0}
        self.cmd = {'vx': 0.0, 'vy': 0.0, 'wz': 0.0}
        self.imu = {'wz': 0.0, 'az': 9.81}
        self.voltage = 0.0
        self.teleop = {
            'connected': False, 'deadman': False, 'gear': 1, 'v_max': 0.22,
            'gimbal_s1': 90, 'gimbal_s2': 30, 'patrol': False,
        }
        self.gimbal_s1 = 90
        self.gimbal_s2 = 30

        self.latest_scan = []
        self.lidar_summary = {
            'front': 9.9, 'left': 9.9, 'right': 9.9,
            'min_dist': 9.9, 'min_angle': 0.0,
            'dyn_rays': 0, 'dyn_nearest': None, 'clusters': [],
        }
        self.bg_bins = np.full(360, np.nan, dtype=np.float32)
        self.bg_frames = 0

        self.latest_vision_meta = {
            'mode': 'BPU_TURBO', 'bpu_ms': 0.0, 'fps': 0.0, 'nearest_m': None, 'targets': [],
        }
        self.cycle_status = {
            'state': 'READY', 'locked': False,
            'target_cm': 0.0, 'actual_cm': 0.0,
            'cmd_vx': 0.0, 'vel_vx': 0.0,
            'hold_rem_s': 0.0, 'fist_progress': 0.0,
            'gesture': 'NONE', 'handedness': 'NONE', 'is_right_fist': False, 'gest_conf': 0.0,
            'cycles': 0, 'peak_cm': 0.0, 'last_error_cm': 0.0, 'trigger_pulse': 0.0,
        }
        self.voice_status = {
            'serial_ok': False, 'asr_ok': False,
            'wakeup_active': False, 'speaking': False,
            'last_heard': '', 'last_spoken': '',
        }
        self._last_voice_logged = ('', '')
        self.scan_ver = 0
        self.sent_scan_ver = -1
        self.latest_map = None
        self.map_ver = 0
        self.sent_map_ver = -1

        self.slam_active = False
        self._carto_procs = []
        self._shutting_down = False

        self.ui_cmds = deque()
        self.logs = deque(maxlen=10)
        self._log('INFO', f'Workbench http://127.0.0.1:{port} | MJPEG :{self.mjpeg_port}/stream.mjpg')

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        self.create_subscription(LaserScan, '/scan', self.scan_cb, sensor_qos)
        self.create_subscription(OccupancyGrid, '/map', self.map_cb, 5)
        self.create_subscription(Twist, '/vel_raw', self.vel_cb, 20)
        self.create_subscription(Twist, '/cmd_vel', self.cmd_cb, 20)
        self.create_subscription(Imu, '/imu/data_raw', self.imu_cb, 20)
        self.create_subscription(Float32, '/voltage', self.voltage_cb, 5)
        self.create_subscription(ServoControl, '/Servo', self.servo_cb, 10)
        self.create_subscription(String, '/workbench/detections', self.det_cb, 5)
        self.create_subscription(String, '/workbench/teleop_status', self.teleop_cb, 10)
        self.create_subscription(String, '/workbench/cycle_status', self.cycle_cb, 20)
        self.create_subscription(String, '/workbench/voice_status', self.voice_cb, 10)
        self.create_subscription(String, '/workbench/command', self.wb_cmd_cb, 10)

        self.pub_wb_cmd = self.create_publisher(String, '/workbench/command', 10)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_alert = self.create_publisher(Float32, '/workbench/corridor_alert', 5)

        if slam_autostart:
            self._start_slam()
        else:
            self._log('MODE', 'Tabletop Turbo: Cartographer OFF (press SELECT or SLAM btn to enable)')

        self.ws = WorkbenchWebServer(web_dir=web_dir, port=port, on_message=self.on_ws_msg)
        self.ws.start()

        self.create_timer(1.0 / 20.0, self.broadcast)
        self.get_logger().info(f'M1 Workbench serving on http://0.0.0.0:{port} (slam_active={self.slam_active})')

    def _log(self, lvl, txt):
        self.logs.append(f'[{time.strftime("%H:%M:%S")}] [{lvl}] {txt}')

    def _start_slam(self):
        if self.slam_active:
            return
        try:
            prefix = Path(get_package_prefix('cartographer_ros')) / 'lib' / 'cartographer_ros'
            carto_bin = prefix / 'cartographer_node'
            occ_bin = prefix / 'cartographer_occupancy_grid_node'
            if not carto_bin.is_file() or not occ_bin.is_file():
                self._log('ERR', f'Cartographer binaries missing in {prefix}')
                return
            p1 = subprocess.Popen(
                [
                    str(carto_bin),
                    '-configuration_directory', self.carto_cfg_dir,
                    '-configuration_basename', 'm1_cartographer_2d.lua',
                    '--ros-args', '-r', '__node:=cartographer_node',
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            p2 = subprocess.Popen(
                [
                    str(occ_bin),
                    '--ros-args', '-p', 'resolution:=0.05', '-p', 'publish_period_sec:=0.5',
                    '-r', '__node:=cartographer_occupancy_grid_node',
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            self._carto_procs = [p1, p2]
            self.slam_active = True
            self._log('SLAM', 'Cartographer 2D SLAM STARTED (mapping active)')
            self.get_logger().info('Cartographer SLAM started on demand')
        except Exception as exc:
            self._log('ERR', f'SLAM start failed: {exc}')

    def _stop_slam(self):
        for p in self._carto_procs:
            if p.poll() is None:
                try:
                    os.killpg(p.pid, signal.SIGTERM)
                except Exception:
                    p.terminate()
        deadline = time.monotonic() + 1.5
        for p in self._carto_procs:
            rem = max(0.05, deadline - time.monotonic())
            try:
                p.wait(timeout=rem)
            except Exception:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except Exception:
                    p.kill()
        self._carto_procs = []
        was_active = self.slam_active
        self.slam_active = False
        self.latest_map = None
        self.pose['x'] = 0.0
        self.pose['y'] = 0.0
        self.pose['yaw'] = 0.0
        if was_active:
            self._log('SLAM', 'Cartographer STOPPED -> Tabletop Turbo mode (max BPU FPS)')
            self.get_logger().info('Cartographer SLAM stopped (Tabletop Turbo mode)')

    def _toggle_slam(self):
        if self.slam_active:
            self._stop_slam()
        else:
            self._start_slam()

    def destroy_node(self):
        self._stop_slam()
        try:
            self.ws.stop()
        except Exception:
            pass
        super().destroy_node()

    def on_ws_msg(self, msg: dict):
        t = msg.get('type')
        if t == 'cmd':
            name = str(msg.get('name', ''))
            if name:
                self.pub_wb_cmd.publish(String(data=name))
        elif t == 'teleop':
            tw = Twist()
            tw.linear.x = float(msg.get('vx', 0.0))
            tw.linear.y = float(msg.get('vy', 0.0))
            tw.angular.z = float(msg.get('wz', 0.0))
            self.pub_cmd.publish(tw)

    def _get_laser_tf(self, frame_id: str):
        if self.laser_tf_cache is not None and self.laser_tf_cache[0] == frame_id:
            return self.laser_tf_cache[1:]
        try:
            tf = self.tf_buffer.lookup_transform('base_link', frame_id, Time(), timeout=Duration(seconds=0.01))
            t = tf.transform.translation
            q = tf.transform.rotation
            r00, r01, r10, r11 = _quat_to_rot_xy(q.x, q.y, q.z, q.w)
            self.laser_tf_cache = (frame_id, float(t.x), float(t.y), r00, r01, r10, r11)
            return float(t.x), float(t.y), r00, r01, r10, r11
        except Exception:
            return 0.006, 0.0, -1.0, 0.0, 0.0, -1.0

    def scan_cb(self, msg: LaserScan):
        self.rates['scan'].tick()
        tx, ty, r00, r01, r10, r11 = self._get_laser_tf(msg.header.frame_id or 'laser')

        r_min = max(0.08, msg.range_min)
        r_max = min(12.0, msg.range_max if msg.range_max > 0.1 else 12.0)
        a0 = msg.angle_min
        inc = msg.angle_increment
        ranges = msg.ranges
        n = len(ranges)

        stationary = (
            abs(self.pose['vx']) < 0.03
            and abs(self.pose['vy']) < 0.03
            and abs(self.pose['wz']) < 0.05
        )
        if stationary:
            self.bg_frames += 1
        else:
            self.bg_bins.fill(np.nan)
            self.bg_frames = 0

        step = max(1, n // 240)
        pts_ui = []
        raw_base = []
        front_min = left_min = right_min = min_dist = 9.9
        min_ang = 0.0
        dyn_rays = 0
        dyn_nearest = None

        for i in range(0, n, step):
            r = ranges[i]
            if not (math.isfinite(r) and r_min <= r <= r_max):
                continue
            a = a0 + i * inc
            xl = r * math.cos(a)
            yl = r * math.sin(a)
            xb = tx + r00 * xl + r01 * yl
            yb = ty + r10 * xl + r11 * yl
            ang_deg = math.degrees(math.atan2(yb, xb))
            deg_bin = int(round(ang_deg)) % 360

            dyn = 0
            if stationary:
                bg = self.bg_bins[deg_bin]
                if math.isnan(bg):
                    self.bg_bins[deg_bin] = r
                else:
                    if self.bg_frames >= 12 and r < (bg - 0.18) and r < 6.5:
                        dyn = 1
                        dyn_rays += 1
                        if dyn_nearest is None or r < dyn_nearest:
                            dyn_nearest = r
                    if r > bg:
                        self.bg_bins[deg_bin] = 0.78 * bg + 0.22 * r
                    elif self.bg_frames < 12:
                        self.bg_bins[deg_bin] = 0.70 * bg + 0.30 * r
                    else:
                        self.bg_bins[deg_bin] = 0.995 * bg + 0.005 * r

            if r < min_dist:
                min_dist = r
                min_ang = ang_deg
            if abs(ang_deg) <= 35.0 and r < front_min:
                front_min = r
            elif 35.0 < ang_deg <= 120.0 and r < left_min:
                left_min = r
            elif -120.0 <= ang_deg < -35.0 and r < right_min:
                right_min = r

            pts_ui.append([round(xb, 3), round(yb, 3), round(r, 2), dyn])
            if r <= 6.5:
                raw_base.append((ang_deg, xb, yb, r, dyn))

        raw_base.sort(key=lambda item: item[0])
        clusters = []
        cur = []
        for item in raw_base:
            if not cur:
                cur.append(item)
            else:
                prev = cur[-1]
                if math.hypot(item[1] - prev[1], item[2] - prev[2]) < 0.25:
                    cur.append(item)
                else:
                    if len(cur) >= 3:
                        clusters.append(cur)
                    cur = [item]
        if len(cur) >= 3:
            clusters.append(cur)
        if len(clusters) >= 2:
            f0 = clusters[0][0]
            l0 = clusters[-1][-1]
            if math.hypot(f0[1] - l0[1], f0[2] - l0[2]) < 0.25:
                clusters[0] = clusters[-1] + clusters[0]
                clusters.pop()

        cluster_objs = []
        for grp in clusters:
            xs = [g[1] for g in grp]
            ys = [g[2] for g in grp]
            cx = sum(xs) / len(xs)
            cy = sum(ys) / len(ys)
            dist = math.hypot(cx, cy)
            ang = math.degrees(math.atan2(cy, cx))
            width = math.hypot(grp[-1][1] - grp[0][1], grp[-1][2] - grp[0][2])
            is_dyn = (sum(g[4] for g in grp) / len(grp)) >= 0.35
            if is_dyn or (dist <= 4.5 and abs(ang) <= 60.0):
                cluster_objs.append({
                    'x': round(cx, 3),
                    'y': round(cy, 3),
                    'dist': round(dist, 2),
                    'width': round(width, 2),
                    'angle': round(ang, 1),
                    'dynamic': is_dyn,
                    'n': len(grp),
                })

        cluster_objs.sort(key=lambda c: (0 if c['dynamic'] else 1, c['dist']))
        self.latest_scan = pts_ui
        self.scan_ver += 1
        self.lidar_summary = {
            'front': round(front_min, 2),
            'left': round(left_min, 2),
            'right': round(right_min, 2),
            'min_dist': round(min_dist, 2),
            'min_angle': round(min_ang, 1),
            'dyn_rays': dyn_rays,
            'dyn_nearest': round(dyn_nearest, 2) if dyn_nearest is not None else None,
            'clusters': cluster_objs[:12],
        }

        alert_val = dyn_nearest if dyn_nearest is not None else front_min
        self.pub_alert.publish(Float32(data=float(alert_val)))

    def map_cb(self, msg: OccupancyGrid):
        if not self.slam_active:
            return
        self.rates['map'].tick()
        w, h = msg.info.width, msg.info.height
        if w == 0 or h == 0:
            return
        stride = max(1, max(w, h) // 200)
        dw = (w + stride - 1) // stride
        dh = (h + stride - 1) // stride
        data = msg.data
        chars = []
        for gy in range(0, h, stride):
            row_off = gy * w
            for gx in range(0, w, stride):
                v = data[row_off + gx]
                chars.append('?' if v < 0 else ('#' if v >= 50 else '.'))
        self.latest_map = {
            'w': dw, 'h': dh,
            'res': round(msg.info.resolution * stride, 4),
            'ox': round(msg.info.origin.position.x, 3),
            'oy': round(msg.info.origin.position.y, 3),
            'cells': ''.join(chars),
        }
        self.map_ver += 1

    def vel_cb(self, msg: Twist):
        self.rates['vel'].tick()
        self.pose['vx'] = round(msg.linear.x, 3)
        self.pose['vy'] = round(msg.linear.y, 3)
        self.pose['wz'] = round(msg.angular.z, 3)

    def cmd_cb(self, msg: Twist):
        self.rates['cmd'].tick()
        self.cmd['vx'] = round(msg.linear.x, 3)
        self.cmd['vy'] = round(msg.linear.y, 3)
        self.cmd['wz'] = round(msg.angular.z, 3)

    def imu_cb(self, msg: Imu):
        self.rates['imu'].tick()
        self.imu['wz'] = round(msg.angular_velocity.z, 3)
        self.imu['az'] = round(msg.linear_acceleration.z, 3)

    def voltage_cb(self, msg: Float32):
        self.voltage = round(float(msg.data), 2)

    def servo_cb(self, msg: ServoControl):
        self.gimbal_s1 = int(msg.s1)
        self.gimbal_s2 = int(msg.s2)

    def det_cb(self, msg: String):
        self.rates['vision'].tick()
        try:
            self.latest_vision_meta = json.loads(msg.data)
        except Exception:
            pass

    def teleop_cb(self, msg: String):
        try:
            self.teleop = json.loads(msg.data)
            if 'gimbal_s1' in self.teleop:
                self.gimbal_s1 = int(self.teleop['gimbal_s1'])
            if 'gimbal_s2' in self.teleop:
                self.gimbal_s2 = int(self.teleop['gimbal_s2'])
        except Exception:
            pass

    def cycle_cb(self, msg: String):
        try:
            self.cycle_status = json.loads(msg.data)
        except Exception:
            pass

    def voice_cb(self, msg: String):
        try:
            v = json.loads(msg.data)
            self.voice_status = v
            pair = (str(v.get('last_heard', '')), str(v.get('last_spoken', '')))
            if pair != self._last_voice_logged and (pair[0] or pair[1]):
                self._last_voice_logged = pair
                if pair[0] and pair[1]:
                    self._log('VOICE', f'"{pair[0]}" -> {pair[1]}')
                elif pair[1]:
                    self._log('VOICE', pair[1])
                elif pair[0]:
                    self._log('VOICE', f'Heard: {pair[0]}')
        except Exception:
            pass

    def wb_cmd_cb(self, msg: String):
        cmd = msg.data.strip()
        self.ui_cmds.append(cmd)
        if cmd in ('CLEAR_TRAIL', 'RELEARN_BG'):
            self.bg_bins.fill(np.nan)
            self.bg_frames = 0
        elif cmd == 'TOGGLE_SLAM':
            self._toggle_slam()
        elif cmd == 'SLAM_ON':
            self._start_slam()
        elif cmd == 'SLAM_OFF':
            self._stop_slam()
        elif cmd == 'SHUTDOWN_ALL':
            self._shutdown_all()
            return
        self._log('CMD', f'Action -> {cmd}')

    def _shutdown_all(self):
        if self._shutting_down:
            return
        self._shutting_down = True
        self.get_logger().info('SHUTDOWN_ALL requested -> stopping motors, SLAM, sensors, and browser')
        try:
            self.pub_cmd.publish(Twist())
        except Exception:
            pass
        self._stop_slam()
        self._log('SYS', 'Shutdown requested -> freeing motors, LiDAR, camera, BPU & UI...')
        try:
            self.ws.broadcast({
                'exiting': True,
                'mode': 'EXITED',
                'logs': list(self.logs),
            })
        except Exception:
            pass

        ppid = os.getppid()
        candidates = [
            Path.home() / 'ws_exhibition_web' / 'stop_web_exhibition.sh',
            Path(__file__).resolve().parents[3] / 'stop_web_exhibition.sh',
        ]
        stop_script = next((p for p in candidates if p.is_file()), None)
        if stop_script is not None:
            subprocess.Popen(
                ['bash', str(stop_script), str(ppid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        else:
            fallback = (
                f'sleep 0.35; '
                f'pkill -TERM -f "[f]irefox.*127\\.0\\.0\\.1:8088" 2>/dev/null || true; '
                f'pkill -TERM -f "[f]irefox.*--kiosk" 2>/dev/null || true; '
                f'kill -INT {ppid} 2>/dev/null || true; '
                f'sleep 2.0; '
                f'for p in "[r]os2 launch m1_web_workbench" "[s]tart_web_exhibition" '
                f'"[s]llidar_node" "[y]dlidar_ros2_driver_node" "[a]scamera_node" '
                f'"[M]cnamu_driver_M1" "[h]p60c_vision_node" "[m]1_joy_teleop" "[m]1_voice_node" "[m]1_workbench_bridge"; do '
                f'pkill -TERM -f "$p" 2>/dev/null || true; done; sleep 2.0; '
                f'for p in "[s]llidar_node" "[a]scamera_node" "[M]cnamu_driver_M1" '
                f'"[h]p60c_vision_node" "[m]1_joy_teleop" "[m]1_voice_node" "[m]1_workbench_bridge"; do '
                f'pkill -KILL -f "$p" 2>/dev/null || true; done'
            )
            subprocess.Popen(
                ['bash', '-c', fallback],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )

    def _fuse_vision_with_lidar(self):
        gimbal_yaw = math.radians(self.gimbal_s1 - 90.0)
        cg, sg = math.cos(gimbal_yaw), math.sin(gimbal_yaw)
        clusters = self.lidar_summary.get('clusters', [])
        fused_targets = []

        for t in self.latest_vision_meta.get('targets', []):
            xf = t.get('x_fwd')
            yl = t.get('y_left')
            bx = by = None
            fused = False
            lidar_dist = None
            if xf is not None and yl is not None:
                bx = 0.086 + xf * cg - yl * sg
                by = xf * sg + yl * cg
                best_d = 0.55
                for cl in clusters:
                    d_err = math.hypot(cl['x'] - bx, cl['y'] - by)
                    if d_err < best_d:
                        best_d = d_err
                        fused = True
                        lidar_dist = cl['dist']
            fused_targets.append({
                'cls': t.get('cls'),
                'conf': t.get('conf'),
                'dist': t.get('dist'),
                'bx': round(bx, 3) if bx is not None else None,
                'by': round(by, 3) if by is not None else None,
                'fused': fused,
                'lidar_dist': lidar_dist,
            })

        return {
            'mode': self.latest_vision_meta.get('mode', 'BPU_TURBO'),
            'bpu_ms': self.latest_vision_meta.get('bpu_ms', 0.0),
            'fps': self.latest_vision_meta.get('fps', 0.0),
            'nearest_m': self.latest_vision_meta.get('nearest_m'),
            'gimbal_s1': self.gimbal_s1,
            'gimbal_s2': self.gimbal_s2,
            'targets': fused_targets,
        }

    def _update_tf_pose(self):
        if not self.slam_active:
            self.pose['x'] = 0.0
            self.pose['y'] = 0.0
            self.pose['yaw'] = 0.0
            return
        for target, source in (('map', 'base_footprint'), ('odom', 'base_footprint')):
            try:
                tf = self.tf_buffer.lookup_transform(target, source, Time(), timeout=Duration(seconds=0.02))
                self.pose['x'] = round(tf.transform.translation.x, 3)
                self.pose['y'] = round(tf.transform.translation.y, 3)
                q = tf.transform.rotation
                self.pose['yaw'] = round(_quat_to_yaw(q.x, q.y, q.z, q.w), 4)
                return
            except Exception:
                continue

    def broadcast(self):
        if self._shutting_down:
            return
        self._update_tf_pose()
        payload = {
            'mode': 'SLAM_LIVE' if self.slam_active else 'TURBO_FUSION',
            'slam_active': self.slam_active,
            'mjpeg_port': self.mjpeg_port,
            'pose': self.pose,
            'cmd': self.cmd,
            'imu': self.imu,
            'voltage': self.voltage,
            'teleop': self.teleop,
            'cycle': self.cycle_status,
            'voice': self.voice_status,
            'hz': {k: v.hz() for k, v in self.rates.items()},
            'lidar': self.lidar_summary,
            'vision': self._fuse_vision_with_lidar(),
            'logs': list(self.logs),
        }
        if self.scan_ver != self.sent_scan_ver:
            payload['scan'] = self.latest_scan
            self.sent_scan_ver = self.scan_ver
        if self.slam_active and self.latest_map is not None and self.map_ver != self.sent_map_ver:
            payload['map'] = self.latest_map
            self.sent_map_ver = self.map_ver
        elif not self.slam_active and self.sent_map_ver != -2:
            payload['clear_map'] = True
            self.sent_map_ver = -2
        if self.ui_cmds:
            payload['ui_cmds'] = list(self.ui_cmds)
            self.ui_cmds.clear()
        self.ws.broadcast(payload)


def main(args=None):
    rclpy.init(args=args)
    node = M1WorkbenchBridgeNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
