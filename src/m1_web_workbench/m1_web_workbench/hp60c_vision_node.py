#!/usr/bin/env python3
"""
Angstrong HP60C RGB-D Vision & Depth Heatmap Pipeline Node for RDK X5.

Subscribes to the real HP60C camera topics:
  - /ascamera_hp60c/camera_publisher/rgb0/image
  - /ascamera_hp60c/camera_publisher/depth0/image_raw

Publishes JPEG frames to /workbench/vision/compressed with 3 switchable lab modes:
  1) DEPTH_HEATMAP   : Colorized metric 3D depth map + center crosshair distance (meters)
  2) ORB_FEATURES    : RGB stream overlaid with live ORB corner keypoints (VSLAM front-end)
  3) SPLIT_RGB_DEPTH : Side-by-side RGB + Depth Heatmap dual sensor monitor
"""

import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CompressedImage, Image
from std_msgs.msg import String


class HP60CVisionNode(Node):
    def __init__(self):
        super().__init__('hp60c_vision_node')

        self.declare_parameter('rgb_topic', '/ascamera_hp60c/camera_publisher/rgb0/image')
        self.declare_parameter('depth_topic', '/ascamera_hp60c/camera_publisher/depth0/image_raw')
        self.declare_parameter('jpeg_quality', 72)
        self.declare_parameter('publish_hz', 12.0)

        rgb_topic = str(self.get_parameter('rgb_topic').value)
        depth_topic = str(self.get_parameter('depth_topic').value)
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        pub_hz = float(self.get_parameter('publish_hz').value)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )

        self.sub_rgb = self.create_subscription(Image, rgb_topic, self.rgb_cb, qos)
        self.sub_depth = self.create_subscription(Image, depth_topic, self.depth_cb, qos)
        self.sub_cmd = self.create_subscription(String, '/workbench/command', self.cmd_cb, 10)
        self.pub_comp = self.create_publisher(CompressedImage, '/workbench/vision/compressed', 3)

        self.modes = ['DEPTH_HEATMAP', 'ORB_FEATURES', 'SPLIT_RGB_DEPTH']
        self.mode_idx = 0
        self.latest_rgb = None
        self.latest_depth = None
        self.orb = cv2.ORB_create(nfeatures=240)
        self.last_pub_ts = time.monotonic()
        self.fps = 0.0

        self.create_timer(1.0 / max(2.0, pub_hz), self.process_and_publish)
        self.get_logger().info(f'HP60CVisionNode listening on {rgb_topic} & {depth_topic}')

    def cmd_cb(self, msg: String):
        if msg.data == 'CYCLE_VISION':
            self.mode_idx = (self.mode_idx + 1) % len(self.modes)
            self.get_logger().info(f'HP60C vision mode -> {self.modes[self.mode_idx]}')

    def rgb_cb(self, msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        enc = msg.encoding.lower()
        try:
            if enc in ('bgr8', '8uc3'):
                self.latest_rgb = arr.reshape((msg.height, msg.width, 3))
            elif enc == 'rgb8':
                self.latest_rgb = cv2.cvtColor(arr.reshape((msg.height, msg.width, 3)), cv2.COLOR_RGB2BGR)
        except Exception:
            pass

    def depth_cb(self, msg: Image):
        enc = msg.encoding.lower()
        try:
            if enc in ('16uc1', 'mono16'):
                self.latest_depth = np.frombuffer(msg.data, dtype=np.uint16).reshape((msg.height, msg.width))
            elif enc == '32fc1':
                arr_m = np.frombuffer(msg.data, dtype=np.float32).reshape((msg.height, msg.width))
                self.latest_depth = np.clip(arr_m * 1000.0, 0, 65535).astype(np.uint16)
        except Exception:
            pass

    def _render_depth(self, depth_mm):
        # Range 0.20m ~ 4.00m mapped onto TURBO colormap
        valid = (depth_mm > 150) & (depth_mm < 4500)
        clipped = np.clip(depth_mm, 200, 4000).astype(np.float32)
        norm = ((1.0 - (clipped - 200.0) / 3800.0) * 255.0).astype(np.uint8)
        color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        color[~valid] = (12, 16, 22)

        h, w = depth_mm.shape
        cy, cx = h // 2, w // 2
        roi = depth_mm[cy - 8:cy + 8, cx - 8:cx + 8]
        roi_valid = roi[(roi > 150) & (roi < 4500)]
        dist_m = float(np.median(roi_valid)) / 1000.0 if roi_valid.size > 0 else 0.0

        # Crosshair & metric distance readout
        cv2.drawMarker(color, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 18, 1)
        cv2.circle(color, (cx, cy), 14, (0, 229, 255), 1)
        txt = f'{dist_m:.2f} m' if dist_m > 0.0 else 'OUT OF RANGE'
        cv2.putText(color, txt, (cx + 18, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(color, txt, (cx + 18, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 229, 255), 1, cv2.LINE_AA)
        return color, dist_m

    def _render_orb(self, rgb):
        vis = rgb.copy()
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        kps = self.orb.detect(gray, None)
        for kp in kps:
            x, y = int(kp.pt[0]), int(kp.pt[1])
            cv2.circle(vis, (x, y), max(2, int(kp.size * 0.12)), (0, 255, 160), 1)
            cv2.drawMarker(vis, (x, y), (0, 210, 255), cv2.MARKER_CROSS, 6, 1)
        return vis, len(kps)

    def process_and_publish(self):
        if self.latest_rgb is None and self.latest_depth is None:
            return

        now = time.monotonic()
        dt = max(1e-3, now - self.last_pub_ts)
        self.fps = 0.8 * self.fps + 0.2 * (1.0 / dt)
        self.last_pub_ts = now

        mode = self.modes[self.mode_idx]
        vis = None
        extra = ''

        if mode == 'DEPTH_HEATMAP' and self.latest_depth is not None:
            vis, dist_m = self._render_depth(self.latest_depth)
            extra = f'CENTER:{dist_m:.2f}m'
        elif mode == 'SPLIT_RGB_DEPTH' and self.latest_rgb is not None and self.latest_depth is not None:
            left = cv2.resize(self.latest_rgb, (320, 240))
            d_img, dist_m = self._render_depth(self.latest_depth)
            right = cv2.resize(d_img, (320, 240))
            vis = np.hstack([left, right])
            extra = f'RGB+DEPTH | C:{dist_m:.2f}m'
        elif self.latest_rgb is not None:
            vis, nkp = self._render_orb(self.latest_rgb)
            extra = f'ORB_KPS:{nkp}'
        elif self.latest_depth is not None:
            vis, dist_m = self._render_depth(self.latest_depth)
            extra = f'CENTER:{dist_m:.2f}m'

        if vis is None:
            return

        h, w = vis.shape[:2]
        if w > 640:
            vis = cv2.resize(vis, (640, int(h * 640 / w)))
            h, w = vis.shape[:2]

        cv2.rectangle(vis, (0, 0), (w, 24), (12, 16, 22), -1)
        hud = f'HP60C:{mode} | {w}x{h} | {self.fps:.1f}FPS | {extra}'
        cv2.putText(vis, hud, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 235, 195), 1, cv2.LINE_AA)

        ok, enc = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            out = CompressedImage()
            out.header.stamp = self.get_clock().now().to_msg()
            out.header.frame_id = 'ascamera_hp60c_camera_link_0'
            out.format = 'jpeg'
            out.data = enc.tobytes()
            self.pub_comp.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = HP60CVisionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
