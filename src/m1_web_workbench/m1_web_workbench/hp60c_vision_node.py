#!/usr/bin/env python3
"""
RDK X5 BPU YOLOv8-Seg + Angstrong HP60C 3D Depth Fusion Vision Node.

Subscribes to the real HP60C aligned RGB-D topics:
  - /ascamera_hp60c/camera_publisher/rgb0/image
  - /ascamera_hp60c/camera_publisher/depth0/image_raw
  - /ascamera_hp60c/camera_publisher/rgb0/camera_info

Runs RDK X5 hardware BPU inference (/opt/hobot/model/x5/basic/yolov8_seg_640x640_nv12.bin),
fuses instance segmentation masks with metric depth to compute 3D (X_fwd, Y_left, Z_up)
coordinates, and publishes:
  - /workbench/vision/compressed (JPEG stream with 4 switchable modes)
  - /workbench/detections        (JSON 3D targets + BPU timing for LiDAR fusion)
"""

import json
import math
import time
import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String

try:
    from hobot_dnn import pyeasy_dnn as _hobot_dnn
except Exception:
    _hobot_dnn = None


COCO_NAMES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
    'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
    'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
    'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
    'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
    'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
    'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
    'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
    'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator',
    'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush',
)

PALETTE_BGR = (
    (255, 229, 0),    # person -> electric cyan
    (118, 230, 0),    # green
    (40, 179, 255),   # amber
    (255, 136, 179),  # purple
    (87, 61, 255),    # coral red
    (220, 255, 64),   # mint
)

DEFAULT_MODEL = '/opt/hobot/model/x5/basic/yolov8_seg_640x640_nv12.bin'


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


def _bgr_to_nv12(bgr: np.ndarray) -> np.ndarray:
    h, w = bgr.shape[:2]
    area = h * w
    yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape((area * 3 // 2,))
    nv12 = np.empty_like(yuv)
    nv12[:area] = yuv[:area]
    nv12[area:] = yuv[area:].reshape((2, area // 4)).transpose((1, 0)).reshape((area // 2,))
    return nv12


class HP60CVisionNode(Node):
    def __init__(self):
        super().__init__('hp60c_vision_node')

        self.declare_parameter('rgb_topic', '/ascamera_hp60c/camera_publisher/rgb0/image')
        self.declare_parameter('depth_topic', '/ascamera_hp60c/camera_publisher/depth0/image_raw')
        self.declare_parameter('info_topic', '/ascamera_hp60c/camera_publisher/rgb0/camera_info')
        self.declare_parameter('bpu_model_path', DEFAULT_MODEL)
        self.declare_parameter('conf_threshold', 0.38)
        self.declare_parameter('jpeg_quality', 74)
        self.declare_parameter('publish_hz', 12.0)

        rgb_topic = str(self.get_parameter('rgb_topic').value)
        depth_topic = str(self.get_parameter('depth_topic').value)
        info_topic = str(self.get_parameter('info_topic').value)
        model_path = str(self.get_parameter('bpu_model_path').value)
        self.conf_thresh = float(self.get_parameter('conf_threshold').value)
        self.logit_thresh = math.log(self.conf_thresh / max(1e-4, 1.0 - self.conf_thresh))
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        pub_hz = float(self.get_parameter('publish_hz').value)

        # Intrinsics (updated dynamically from CameraInfo when available)
        self.fx = 587.521
        self.fy = 587.645
        self.cx = 334.862
        self.cy = 236.574

        # BPU model setup
        self.bpu_model = None
        self.bpu_scales = []
        self.proto_scale = 1.0
        self.dfl_bins = np.arange(16, dtype=np.float32)
        self.letterbox_buf = np.full((640, 640, 3), 114, dtype=np.uint8)
        if _hobot_dnn is not None:
            try:
                loaded = _hobot_dnn.load(model_path)
                self.bpu_model = loaded[0]
                for idx in range(len(self.bpu_model.outputs)):
                    sc = getattr(self.bpu_model.outputs[idx].properties, 'scale_data', None)
                    self.bpu_scales.append(np.asarray(sc, dtype=np.float32) if sc is not None and len(sc) else None)
                if len(self.bpu_scales) > 9 and self.bpu_scales[9] is not None:
                    self.proto_scale = float(self.bpu_scales[9][0])
                self.get_logger().info(f'Loaded RDK X5 BPU model: {model_path}')
            except Exception as exc:
                self.get_logger().warn(f'BPU model load failed ({exc}); running depth/ORB modes only')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )

        self.sub_rgb = self.create_subscription(Image, rgb_topic, self.rgb_cb, qos)
        self.sub_depth = self.create_subscription(Image, depth_topic, self.depth_cb, qos)
        self.sub_info = self.create_subscription(CameraInfo, info_topic, self.info_cb, qos)
        self.sub_cmd = self.create_subscription(String, '/workbench/command', self.cmd_cb, 10)
        self.pub_comp = self.create_publisher(CompressedImage, '/workbench/vision/compressed', 3)
        self.pub_det = self.create_publisher(String, '/workbench/detections', 5)

        self.modes = ['BPU_RGBD_3D', 'SPLIT_FUSION', 'DEPTH_HEATMAP', 'ORB_FEATURES']
        self.mode_idx = 0 if self.bpu_model is not None else 2
        self.latest_rgb = None
        self.latest_depth = None
        self.rgb_seq = 0
        self.last_infer_seq = -1
        self.cached_dets = []
        self.cached_bpu_ms = 0.0
        self.orb = cv2.ORB_create(nfeatures=240)
        self.last_pub_ts = time.monotonic()
        self.fps = 0.0

        self.create_timer(1.0 / max(2.0, pub_hz), self.process_and_publish)
        self.get_logger().info(
            f'HP60CVisionNode ready | mode={self.modes[self.mode_idx]} | rgb={rgb_topic}'
        )

    def info_cb(self, msg: CameraInfo):
        if len(msg.k) >= 9 and msg.k[0] > 10.0 and msg.k[4] > 10.0:
            self.fx = float(msg.k[0])
            self.cx = float(msg.k[2])
            self.fy = float(msg.k[4])
            self.cy = float(msg.k[5])

    def cmd_cb(self, msg: String):
        data = msg.data.strip()
        if data == 'CYCLE_VISION':
            self.mode_idx = (self.mode_idx + 1) % len(self.modes)
            self.get_logger().info(f'HP60C vision mode -> {self.modes[self.mode_idx]}')
        elif data.startswith('SET_VISION:'):
            target = data.split(':', 1)[1].strip()
            if target in self.modes:
                self.mode_idx = self.modes.index(target)
                self.get_logger().info(f'HP60C vision mode -> {target}')

    def rgb_cb(self, msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        enc = msg.encoding.lower()
        try:
            if enc in ('bgr8', '8uc3'):
                self.latest_rgb = arr.reshape((msg.height, msg.width, 3))
            elif enc == 'rgb8':
                self.latest_rgb = cv2.cvtColor(arr.reshape((msg.height, msg.width, 3)), cv2.COLOR_RGB2BGR)
            self.rgb_seq += 1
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

    def _run_bpu_yolov8_seg(self, bgr: np.ndarray, depth_mm: np.ndarray | None):
        if self.bpu_model is None:
            return [], 0.0

        h, w = bgr.shape[:2]
        if w == 640 and h == 480:
            scale, dx, dy = 1.0, 0, 80
            self.letterbox_buf.fill(114)
            self.letterbox_buf[80:560, :640] = bgr
        else:
            scale = min(640.0 / w, 640.0 / h)
            nw, nh = int(round(w * scale)), int(round(h * scale))
            dx, dy = (640 - nw) // 2, (640 - nh) // 2
            self.letterbox_buf.fill(114)
            self.letterbox_buf[dy:dy + nh, dx:dx + nw] = cv2.resize(bgr, (nw, nh))

        t0 = time.monotonic()
        outs = self.bpu_model.forward(_bgr_to_nv12(self.letterbox_buf))
        bpu_ms = (time.monotonic() - t0) * 1000.0

        has_seg = len(outs) >= 10
        step_heads = 3 if has_seg else 2

        all_boxes, all_scores, all_cids, all_mcoef = [], [], [], []
        for idx_head, stride in enumerate((8, 16, 32)):
            base = idx_head * step_heads
            cls_logits = outs[base].buffer[0]
            box_raw = outs[base + 1].buffer[0]
            b_scale = self.bpu_scales[base + 1]

            max_logits = cls_logits.max(axis=-1)
            ys, xs = np.where(max_logits >= self.logit_thresh)
            if len(ys) == 0:
                continue

            cids = cls_logits[ys, xs].argmax(axis=-1)
            scores = 1.0 / (1.0 + np.exp(-max_logits[ys, xs]))

            b_vals = box_raw[ys, xs].astype(np.float32)
            if b_scale is not None:
                b_vals = b_vals * b_scale
            b_dist = _softmax(b_vals.reshape((-1, 4, 16)), axis=-1)
            ltrb = (b_dist * self.dfl_bins).sum(axis=-1) * stride

            cx = (xs.astype(np.float32) + 0.5) * stride
            cy = (ys.astype(np.float32) + 0.5) * stride
            x1 = cx - ltrb[:, 0]
            y1 = cy - ltrb[:, 1]
            x2 = cx + ltrb[:, 2]
            y2 = cy + ltrb[:, 3]
            all_boxes.append(np.stack([x1, y1, x2 - x1, y2 - y1], axis=-1))
            all_scores.append(scores)
            all_cids.append(cids)

            if has_seg:
                mcf = outs[base + 2].buffer[0][ys, xs].astype(np.float32)
                m_scale = self.bpu_scales[base + 2]
                if m_scale is not None:
                    mcf = mcf * m_scale
                all_mcoef.append(mcf)

        if not all_boxes:
            return [], bpu_ms

        boxes = np.concatenate(all_boxes)
        scores = np.concatenate(all_scores)
        cids = np.concatenate(all_cids)
        mcoef = np.concatenate(all_mcoef) if all_mcoef else None

        keep = cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), self.conf_thresh, 0.45)
        keep_idx = np.asarray(keep, dtype=int).ravel()[:10] if len(keep) else np.empty(0, dtype=int)
        if keep_idx.size == 0:
            return [], bpu_ms

        proto = outs[9].buffer[0] if has_seg else None
        dh, dw = depth_mm.shape[:2] if depth_mm is not None else (0, 0)

        dets = []
        for idx in keep_idx:
            bx, by, bw, bh = boxes[idx]
            ix1 = max(0, min(w - 1, int(round((bx - dx) / scale))))
            iy1 = max(0, min(h - 1, int(round((by - dy) / scale))))
            ix2 = max(ix1 + 1, min(w, int(round((bx + bw - dx) / scale))))
            iy2 = max(iy1 + 1, min(h, int(round((by + bh - dy) / scale))))
            cid = int(cids[idx])
            cls_name = COCO_NAMES[cid] if cid < len(COCO_NAMES) else f'cls_{cid}'

            # Slice segmentation mask only within bbox in 160x160 prototype space
            mask_roi = None
            if proto is not None and mcoef is not None:
                px1 = max(0, min(159, int(bx * 0.25)))
                py1 = max(0, min(159, int(by * 0.25)))
                px2 = max(px1 + 1, min(160, int(math.ceil((bx + bw) * 0.25))))
                py2 = max(py1 + 1, min(160, int(math.ceil((by + bh) * 0.25))))
                sub_p = proto[py1:py2, px1:px2, :].astype(np.float32) * self.proto_scale
                logits_m = np.tensordot(sub_p, mcoef[idx], axes=([2], [0]))
                prob_m = 1.0 / (1.0 + np.exp(-np.clip(logits_m, -15.0, 15.0)))
                resized_m = cv2.resize(prob_m, (ix2 - ix1, iy2 - iy1), interpolation=cv2.INTER_LINEAR)
                mask_roi = resized_m > 0.48

            # Fuse with aligned metric depth inside mask (or center box crop fallback)
            x_fwd = y_left = z_up = dist_m = angle_deg = None
            if depth_mm is not None and dw == w and dh == h:
                d_roi = depth_mm[iy1:iy2, ix1:ix2]
                valid = (d_roi >= 180) & (d_roi <= 6500)
                if mask_roi is not None:
                    masked_vals = d_roi[mask_roi & valid]
                else:
                    masked_vals = np.empty(0, dtype=np.uint16)

                if masked_vals.size < 12:
                    mh, mw = d_roi.shape
                    cy0, cy1 = mh // 4, max(mh // 4 + 1, (3 * mh) // 4)
                    cx0, cx1 = mw // 4, max(mw // 4 + 1, (3 * mw) // 4)
                    c_roi = d_roi[cy0:cy1, cx0:cx1]
                    masked_vals = c_roi[(c_roi >= 180) & (c_roi <= 6500)]

                if masked_vals.size >= 5:
                    z_cam = float(np.percentile(masked_vals, 35)) / 1000.0
                    uc = 0.5 * (ix1 + ix2)
                    vc = 0.5 * (iy1 + iy2)
                    x_cam = (uc - self.cx) * z_cam / self.fx
                    y_cam = (vc - self.cy) * z_cam / self.fy
                    x_fwd = round(z_cam, 3)
                    y_left = round(-x_cam, 3)
                    z_up = round(-y_cam, 3)
                    dist_m = round(math.hypot(x_fwd, y_left), 2)
                    angle_deg = round(math.degrees(math.atan2(y_left, x_fwd)), 1)

            dets.append({
                'cls': cls_name,
                'cid': cid,
                'conf': round(float(scores[idx]), 2),
                'bbox': [ix1, iy1, ix2, iy2],
                'mask': mask_roi,
                'x_fwd': x_fwd,
                'y_left': y_left,
                'z_up': z_up,
                'dist': dist_m,
                'angle_deg': angle_deg,
            })

        dets.sort(key=lambda d: (d['dist'] if d['dist'] is not None else 99.0))
        return dets, bpu_ms

    @staticmethod
    def _draw_corner_box(img: np.ndarray, x1: int, y1: int, x2: int, y2: int, color, thick: int = 2):
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
        cl = max(8, min(22, (x2 - x1) // 4, (y2 - y1) // 4))
        for (px, py), (sx, sy) in (
            ((x1, y1), (1, 1)), ((x2, y1), (-1, 1)),
            ((x1, y2), (1, -1)), ((x2, y2), (-1, -1)),
        ):
            cv2.line(img, (px, py), (px + sx * cl, py), color, thick, cv2.LINE_AA)
            cv2.line(img, (px, py), (px, py + sy * cl), color, thick, cv2.LINE_AA)

    def _overlay_detections(self, canvas: np.ndarray, dets: list, draw_masks: bool = True):
        for d in dets:
            x1, y1, x2, y2 = d['bbox']
            col = PALETTE_BGR[0] if d['cls'] == 'person' else PALETTE_BGR[1 + (d['cid'] % (len(PALETTE_BGR) - 1))]
            if draw_masks and d['mask'] is not None:
                roi = canvas[y1:y2, x1:x2]
                m = d['mask']
                if m.shape == roi.shape[:2] and np.any(m):
                    tint = np.empty_like(roi)
                    tint[:] = col
                    blended = cv2.addWeighted(roi, 0.58, tint, 0.42, 0.0)
                    roi[m] = blended[m]

            self._draw_corner_box(canvas, x1, y1, x2, y2, col, 2)
            if d['dist'] is not None:
                tag = f"{d['cls']} {d['dist']:.2f}m | X:{d['y_left']:+.2f}m"
            else:
                tag = f"{d['cls']} {int(d['conf'] * 100)}%"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
            ty1 = max(26, y1 - th - 6)
            cv2.rectangle(canvas, (x1, ty1), (min(canvas.shape[1] - 1, x1 + tw + 8), ty1 + th + 6), (10, 14, 20), -1)
            cv2.rectangle(canvas, (x1, ty1), (min(canvas.shape[1] - 1, x1 + tw + 8), ty1 + th + 6), col, 1)
            cv2.putText(canvas, tag, (x1 + 4, ty1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.44, col, 1, cv2.LINE_AA)

    def _render_depth(self, depth_mm: np.ndarray):
        valid = (depth_mm > 150) & (depth_mm < 5500)
        clipped = np.clip(depth_mm, 200, 4800).astype(np.float32)
        norm = ((1.0 - (clipped - 200.0) / 4600.0) * 255.0).astype(np.uint8)
        color = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)
        color[~valid] = (12, 16, 22)

        h, w = depth_mm.shape
        cy, cx = h // 2, w // 2
        roi = depth_mm[cy - 8:cy + 8, cx - 8:cx + 8]
        roi_valid = roi[(roi > 150) & (roi < 5500)]
        dist_m = float(np.median(roi_valid)) / 1000.0 if roi_valid.size > 0 else 0.0

        cv2.drawMarker(color, (cx, cy), (255, 255, 255), cv2.MARKER_CROSS, 18, 1)
        cv2.circle(color, (cx, cy), 14, (0, 229, 255), 1)
        txt = f'{dist_m:.2f} m' if dist_m > 0.0 else 'OUT OF RANGE'
        cv2.putText(color, txt, (cx + 18, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(color, txt, (cx + 18, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 229, 255), 1, cv2.LINE_AA)
        return color, dist_m

    def _render_orb(self, rgb: np.ndarray):
        vis = rgb.copy()
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        kps = self.orb.detect(gray, None)
        for kp in kps:
            x, y = int(kp.pt[0]), int(kp.pt[1])
            cv2.circle(vis, (x, y), max(2, int(kp.size * 0.12)), (0, 255, 160), 1)
            cv2.drawMarker(vis, (x, y), (0, 210, 255), cv2.MARKER_CROSS, 6, 1)
        return vis, len(kps)

    def _publish_detections_json(self, mode: str, dets: list, bpu_ms: float):
        nearest = None
        clean_targets = []
        for d in dets:
            if d['dist'] is not None and (nearest is None or d['dist'] < nearest):
                nearest = d['dist']
            clean_targets.append({
                'cls': d['cls'],
                'conf': d['conf'],
                'x_fwd': d['x_fwd'],
                'y_left': d['y_left'],
                'z_up': d['z_up'],
                'dist': d['dist'],
                'angle_deg': d['angle_deg'],
                'bbox': d['bbox'],
            })
        payload = {
            'mode': mode,
            'bpu_ms': round(bpu_ms, 1),
            'fps': round(self.fps, 1),
            'nearest_m': nearest,
            'targets': clean_targets,
        }
        self.pub_det.publish(String(data=json.dumps(payload)))

    def process_and_publish(self):
        if self.latest_rgb is None and self.latest_depth is None:
            return

        now = time.monotonic()
        dt = max(1e-3, now - self.last_pub_ts)
        self.fps = 0.8 * self.fps + 0.2 * (1.0 / dt)
        self.last_pub_ts = now

        mode = self.modes[self.mode_idx]
        if self.latest_rgb is not None and self.rgb_seq != self.last_infer_seq:
            self.last_infer_seq = self.rgb_seq
            if mode in ('BPU_RGBD_3D', 'SPLIT_FUSION', 'DEPTH_HEATMAP') and self.bpu_model is not None:
                self.cached_dets, self.cached_bpu_ms = self._run_bpu_yolov8_seg(
                    self.latest_rgb, self.latest_depth
                )
            else:
                self.cached_dets = []
                self.cached_bpu_ms = 0.0

        dets = self.cached_dets
        bpu_ms = self.cached_bpu_ms
        self._publish_detections_json(mode, dets, bpu_ms)

        vis = None
        extra = ''
        dists = [d['dist'] for d in dets if d['dist'] is not None]
        nearest_str = f'{min(dists):.2f}m' if dists else '--'

        if mode == 'BPU_RGBD_3D' and self.latest_rgb is not None:
            vis = self.latest_rgb.copy()
            self._overlay_detections(vis, dets, draw_masks=True)
            extra = f'BPU:{bpu_ms:.1f}ms | OBJ:{len(dets)} | NEAR:{nearest_str}'
        elif mode == 'SPLIT_FUSION' and self.latest_rgb is not None and self.latest_depth is not None:
            left = self.latest_rgb.copy()
            self._overlay_detections(left, dets, draw_masks=True)
            right, dist_c = self._render_depth(self.latest_depth)
            self._overlay_detections(right, dets, draw_masks=False)
            vis = np.hstack([cv2.resize(left, (320, 240)), cv2.resize(right, (320, 240))])
            extra = f'BPU:{bpu_ms:.1f}ms | OBJ:{len(dets)} | C:{dist_c:.2f}m'
        elif mode == 'DEPTH_HEATMAP' and self.latest_depth is not None:
            vis, dist_c = self._render_depth(self.latest_depth)
            self._overlay_detections(vis, dets, draw_masks=False)
            extra = f'CENTER:{dist_c:.2f}m | OBJ:{len(dets)}'
        elif mode == 'ORB_FEATURES' and self.latest_rgb is not None:
            vis, nkp = self._render_orb(self.latest_rgb)
            extra = f'ORB_KPS:{nkp} (VSLAM FRONT-END)'
        elif self.latest_depth is not None:
            vis, dist_c = self._render_depth(self.latest_depth)
            extra = f'CENTER:{dist_c:.2f}m'

        if vis is None:
            return

        h, w = vis.shape[:2]
        if w > 640:
            vis = cv2.resize(vis, (640, int(h * 640 / w)))
            h, w = vis.shape[:2]

        cv2.rectangle(vis, (0, 0), (w, 24), (10, 14, 20), -1)
        hud = f'HP60C:{mode} | {self.fps:.1f}FPS | {extra}'
        cv2.putText(vis, hud, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 235, 195), 1, cv2.LINE_AA)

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
