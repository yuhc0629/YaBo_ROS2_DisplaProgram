#!/usr/bin/env python3
"""
Rosmaster M1 Real-Hardware Telemetry -> WebSocket Bridge for 10-inch HDMI Workbench.

Subscribes directly to Rosmaster M1 + YDLIDAR + Cartographer + HP60C topics:
  /scan, /map, /vel_raw, /cmd_vel, /imu/data_raw, /voltage,
  /workbench/vision/compressed, /workbench/teleop_status, /workbench/command
Looks up live Cartographer SLAM pose via TF2 (map -> base_footprint).
"""

import base64
import json
import math
import time
from collections import deque
from pathlib import Path

import rclpy
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from rclpy.time import Time
from geometry_msgs.msg import Twist
from nav_msgs.msg import OccupancyGrid
from sensor_msgs.msg import CompressedImage, Imu, LaserScan
from std_msgs.msg import Float32, String
from tf2_ros import Buffer, TransformListener

from m1_web_workbench.ws_server import WorkbenchWebServer


def _quat_to_yaw(x, y, z, w):
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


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
        self.declare_parameter('web_dir', '')
        port = int(self.get_parameter('http_port').value)
        web_dir = str(self.get_parameter('web_dir').value)

        if not web_dir:
            try:
                from ament_index_python.packages import get_package_share_directory
                cand = Path(get_package_share_directory('m1_web_workbench')) / 'web'
                if cand.is_dir():
                    web_dir = str(cand)
            except Exception:
                pass
        if not web_dir:
            web_dir = str(Path(__file__).resolve().parent.parent / 'web')

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)

        self.rates = {k: RateCounter() for k in ('scan', 'vel', 'imu', 'map', 'cmd', 'vision')}
        self.pose = {'x': 0.0, 'y': 0.0, 'yaw': 0.0, 'vx': 0.0, 'vy': 0.0, 'wz': 0.0}
        self.cmd = {'vx': 0.0, 'vy': 0.0, 'wz': 0.0}
        self.imu = {'wz': 0.0, 'az': 9.81}
        self.voltage = 0.0
        self.teleop = {'connected': False, 'deadman': False, 'gear': 1, 'v_max': 0.22}
        self.latest_scan = []
        self.latest_map = None
        self.map_ver = 0
        self.sent_map_ver = -1
        self.latest_img_b64 = None
        self.img_dirty = False
        self.ui_cmds = deque()
        self.logs = deque(maxlen=8)
        self._log('INFO', f'Rosmaster M1 Web Workbench active at http://127.0.0.1:{port}')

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
        self.create_subscription(CompressedImage, '/workbench/vision/compressed', self.img_cb, 3)
        self.create_subscription(String, '/workbench/teleop_status', self.teleop_cb, 10)
        self.create_subscription(String, '/workbench/command', self.wb_cmd_cb, 10)

        self.pub_wb_cmd = self.create_publisher(String, '/workbench/command', 10)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)

        self.ws = WorkbenchWebServer(web_dir=web_dir, port=port, on_message=self.on_ws_msg)
        self.ws.start()

        self.create_timer(1.0 / 12.0, self.broadcast)
        self.get_logger().info(f'M1 Workbench serving on http://0.0.0.0:{port}')

    def _log(self, lvl, txt):
        self.logs.append(f'[{time.strftime("%H:%M:%S")}] [{lvl}] {txt}')

    def on_ws_msg(self, msg: dict):
        t = msg.get('type')
        if t == 'cmd':
            name = str(msg.get('name', ''))
            if name:
                self.pub_wb_cmd.publish(String(data=name))
                self._log('UI', f'Command -> {name}')
        elif t == 'teleop':
            tw = Twist()
            tw.linear.x = float(msg.get('vx', 0.0))
            tw.linear.y = float(msg.get('vy', 0.0))
            tw.angular.z = float(msg.get('wz', 0.0))
            self.pub_cmd.publish(tw)

    def scan_cb(self, msg: LaserScan):
        self.rates['scan'].tick()
        pts = []
        r_min = max(0.05, msg.range_min)
        r_max = min(14.0, msg.range_max if msg.range_max > 0.1 else 12.0)
        step = max(1, len(msg.ranges) // 360)
        a0 = msg.angle_min
        inc = msg.angle_increment
        for i in range(0, len(msg.ranges), step):
            r = msg.ranges[i]
            if math.isfinite(r) and r_min <= r <= r_max:
                a = a0 + i * inc
                pts.append([round(r * math.cos(a), 3), round(r * math.sin(a), 3), round(r, 2)])
        self.latest_scan = pts

    def map_cb(self, msg: OccupancyGrid):
        self.rates['map'].tick()
        w, h = msg.info.width, msg.info.height
        if w == 0 or h == 0:
            return
        stride = max(1, max(w, h) // 220)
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

    def img_cb(self, msg: CompressedImage):
        self.rates['vision'].tick()
        self.latest_img_b64 = base64.b64encode(bytes(msg.data)).decode('ascii')
        self.img_dirty = True

    def teleop_cb(self, msg: String):
        try:
            self.teleop = json.loads(msg.data)
        except Exception:
            pass

    def wb_cmd_cb(self, msg: String):
        self.ui_cmds.append(msg.data)
        self._log('JOY', f'Button action -> {msg.data}')

    def _update_tf_pose(self):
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
        self._update_tf_pose()
        payload = {
            'mode': 'M1_LIVE',
            'pose': self.pose,
            'cmd': self.cmd,
            'imu': self.imu,
            'voltage': self.voltage,
            'teleop': self.teleop,
            'hz': {k: v.hz() for k, v in self.rates.items()},
            'scan': self.latest_scan,
            'logs': list(self.logs),
        }
        if self.latest_map is not None and self.map_ver != self.sent_map_ver:
            payload['map'] = self.latest_map
            self.sent_map_ver = self.map_ver
        if self.img_dirty and self.latest_img_b64 is not None:
            payload['img'] = self.latest_img_b64
            self.img_dirty = False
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
        node.ws.stop()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
