#!/usr/bin/env python3
"""
High-FPS RDK X5 BPU YOLOv8/Seg + HP60C Depth Fusion + Native MJPEG Streamer.

Key performance optimizations for RDK X5 (4x Cortex-A55 + 5 TOPS BPU):
  1. Direct HTTP MJPEG streaming on port 8089 (/stream.mjpg) - skips ROS2 DDS
     CompressedImage serialization, Base64 inflation, and JSON packing.
  2. Event-driven background inference worker thread with latest-frame drop queue.
  3. Zero-copy letterboxed NV12 buffer (converts only the 640x480 live slice).
  4. Fast contour-based segmentation overlay (avoids full-frame cv2.addWeighted).
  5. cv2.setNumThreads(1) to prevent OpenMP thread contention across ROS2 nodes.
"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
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

try:
    import mediapipe as _mp
except Exception:
    _mp = None

cv2.setNumThreads(1)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)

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

DET_MODEL_PATH = '/opt/hobot/model/x5/basic/yolov8_640x640_nv12.bin'
SEG_MODEL_PATH = '/opt/hobot/model/x5/basic/yolov8_seg_640x640_nv12.bin'


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    e = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


class MjpegStreamState:
    def __init__(self):
        self.cond = threading.Condition()
        self.latest_jpeg = None
        self.seq = 0

    def push(self, jpeg_bytes: bytes):
        with self.cond:
            self.latest_jpeg = jpeg_bytes
            self.seq += 1
            self.cond.notify_all()


class _MjpegHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def _make_mjpeg_handler(state: MjpegStreamState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def log_message(self, format, *args):
            return

        def do_GET(self):
            path = self.path.split('?', 1)[0]
            if path == '/snapshot.jpg':
                with state.cond:
                    data = state.latest_jpeg
                if not data:
                    self.send_response(503)
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header('Content-Type', 'image/jpeg')
                self.send_header('Access-Control-Allow-Origin', '*')
                self.send_header('Cache-Control', 'no-store')
                self.send_header('Content-Length', str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return

            if path not in ('/stream.mjpg', '/'):
                self.send_response(404)
                self.send_header('Content-Length', '0')
                self.end_headers()
                return

            boundary = b'mjpegframe'
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=mjpegframe')
            self.send_header('Cache-Control', 'no-store, no-cache, must-revalidate')
            self.send_header('Pragma', 'no-cache')
            self.send_header('Access-Control-Allow-Origin', '*')
            self.send_header('Connection', 'close')
            self.end_headers()

            last_seq = -1
            try:
                while True:
                    with state.cond:
                        if state.seq == last_seq:
                            state.cond.wait(timeout=1.5)
                        if state.seq == last_seq or state.latest_jpeg is None:
                            continue
                        frame = state.latest_jpeg
                        last_seq = state.seq
                    header = (
                        b'--' + boundary + b'\r\n'
                        b'Content-Type: image/jpeg\r\n'
                        + f'Content-Length: {len(frame)}\r\n\r\n'.encode('ascii')
                    )
                    self.wfile.write(header)
                    self.wfile.write(frame)
                    self.wfile.write(b'\r\n')
                    self.wfile.flush()
            except Exception:
                return

    return Handler


class _BpuDetector:
    def __init__(self, model_path: str):
        self.model = _hobot_dnn.load(model_path)[0]
        self.scales = []
        for idx in range(len(self.model.outputs)):
            sc = getattr(self.model.outputs[idx].properties, 'scale_data', None)
            self.scales.append(np.asarray(sc, dtype=np.float32) if sc is not None and len(sc) else None)
        self.has_seg = len(self.model.outputs) >= 10
        self.proto_scale = float(self.scales[9][0]) if (self.has_seg and self.scales[9] is not None) else 1.0


class HP60CVisionNode(Node):
    def __init__(self):
        super().__init__('hp60c_vision_node')

        self.declare_parameter('rgb_topic', '/ascamera_hp60c/camera_publisher/rgb0/image')
        self.declare_parameter('depth_topic', '/ascamera_hp60c/camera_publisher/depth0/image_raw')
        self.declare_parameter('info_topic', '/ascamera_hp60c/camera_publisher/rgb0/camera_info')
        self.declare_parameter('det_model_path', DET_MODEL_PATH)
        self.declare_parameter('seg_model_path', SEG_MODEL_PATH)
        self.declare_parameter('mjpeg_port', 8089)
        self.declare_parameter('conf_threshold', 0.36)
        self.declare_parameter('jpeg_quality', 68)
        self.declare_parameter('enable_gesture', True)
        self.declare_parameter('gesture_interval_sec', 0.04)

        rgb_topic = str(self.get_parameter('rgb_topic').value)
        depth_topic = str(self.get_parameter('depth_topic').value)
        info_topic = str(self.get_parameter('info_topic').value)
        det_path = str(self.get_parameter('det_model_path').value)
        seg_path = str(self.get_parameter('seg_model_path').value)
        mjpeg_port = int(self.get_parameter('mjpeg_port').value)
        self.conf_thresh = float(self.get_parameter('conf_threshold').value)
        self.logit_thresh = math.log(self.conf_thresh / max(1e-4, 1.0 - self.conf_thresh))
        self.jpeg_quality = int(self.get_parameter('jpeg_quality').value)
        self.enable_gesture = bool(self.get_parameter('enable_gesture').value)
        self.gesture_interval_sec = float(self.get_parameter('gesture_interval_sec').value)

        self.fx = 587.521
        self.fy = 587.645
        self.cx = 334.862
        self.cy = 236.574

        # Pre-filled 640x640 NV12 buffer: Y=114, UV=128 in letterbox borders (top/bottom 80px)
        self.nv12_buf = np.empty(640 * 640 * 3 // 2, dtype=np.uint8)
        self.nv12_buf[:640 * 640].fill(114)
        self.nv12_buf[640 * 640:].fill(128)
        self.dfl_bins = np.arange(16, dtype=np.float32)

        self.det_bpu = None
        self.seg_bpu = None
        if _hobot_dnn is not None:
            for attr, path, label in (
                ('det_bpu', det_path, 'YOLOv8-Det'),
                ('seg_bpu', seg_path, 'YOLOv8-Seg'),
            ):
                try:
                    setattr(self, attr, _BpuDetector(path))
                    self.get_logger().info(f'Loaded BPU {label}: {path}')
                except Exception as exc:
                    self.get_logger().warn(f'Failed to load {label} ({exc})')

        self.mjpeg_state = MjpegStreamState()
        self.mjpeg_srv = _MjpegHTTPServer(('0.0.0.0', mjpeg_port), _make_mjpeg_handler(self.mjpeg_state))
        threading.Thread(target=self.mjpeg_srv.serve_forever, daemon=True).start()
        self.get_logger().info(f'MJPEG stream server listening on http://0.0.0.0:{mjpeg_port}/stream.mjpg')

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )

        self.sub_rgb = self.create_subscription(Image, rgb_topic, self.rgb_cb, qos)
        self.sub_depth = self.create_subscription(Image, depth_topic, self.depth_cb, qos)
        self.sub_info = self.create_subscription(CameraInfo, info_topic, self.info_cb, qos)
        self.sub_cmd = self.create_subscription(String, '/workbench/command', self.cmd_cb, 10)
        self.sub_cycle = self.create_subscription(String, '/workbench/cycle_status', self.cycle_cb, 10)
        self.pub_comp = self.create_publisher(CompressedImage, '/workbench/vision/compressed', 2)
        self.pub_det = self.create_publisher(String, '/workbench/detections', 5)
        self.pub_gesture = self.create_publisher(String, '/workbench/gesture', 10)

        self.modes = ['BPU_TURBO', 'BPU_SEG_3D', 'SPLIT_FUSION', 'DEPTH_HEATMAP', 'ORB_FEATURES']
        if self.det_bpu is None and self.seg_bpu is None:
            self.mode_idx = 3
        elif self.det_bpu is not None:
            self.mode_idx = 0
        else:
            self.mode_idx = 1

        self.frame_lock = threading.Lock()
        self.frame_cond = threading.Condition(self.frame_lock)
        self.latest_rgb = None
        self.latest_depth = None
        self.rgb_seq = 0
        self.depth_seq = 0

        self.hand_lock = threading.Lock()
        self.latest_hand = {
            'ts': 0.0,
            'hands': [],
            'is_right_fist': False,
            'handedness': 'NONE',
            'gesture': 'NONE',
            'conf': 0.0,
        }
        self.cycle_state = {
            'state': 'READY',
            'locked': False,
            'pos_cm': 0.0,
            'target_cm': 0.0,
            'hold_rem_s': 0.0,
            'fist_progress': 0.0,
        }

        self.orb = cv2.ORB_create(nfeatures=200)
        self.fps = 0.0
        self.last_pub_ts = time.monotonic()
        self.running = True

        self.worker_thread = threading.Thread(target=self._vision_worker, daemon=True)
        self.worker_thread.start()
        if self.enable_gesture and _mp is not None:
            self.hand_thread = threading.Thread(target=self._hand_worker, daemon=True)
            self.hand_thread.start()
            self.get_logger().info('Async MediaPipe Right-Fist worker enabled (CPU decoupled)')
        else:
            self.hand_thread = None
            self.get_logger().warn('Right-Fist gesture worker disabled or mediapipe unavailable')
        self.get_logger().info(f'HP60CVisionNode ready | mode={self.modes[self.mode_idx]}')

    def destroy_node(self):
        self.running = False
        with self.frame_cond:
            self.frame_cond.notify_all()
        try:
            self.mjpeg_srv.shutdown()
            self.mjpeg_srv.server_close()
        except Exception:
            pass
        super().destroy_node()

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

    def cycle_cb(self, msg: String):
        try:
            st = json.loads(msg.data)
            with self.hand_lock:
                self.cycle_state = {
                    'state': str(st.get('state', 'READY')),
                    'locked': bool(st.get('locked', False)),
                    'pos_cm': float(st.get('actual_cm', 0.0)),
                    'target_cm': float(st.get('target_cm', 0.0)),
                    'hold_rem_s': float(st.get('hold_rem_s', 0.0)),
                    'fist_progress': float(st.get('fist_progress', 0.0)),
                }
        except Exception:
            pass

    def rgb_cb(self, msg: Image):
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        enc = msg.encoding.lower()
        try:
            if enc in ('bgr8', '8uc3'):
                bgr = arr.reshape((msg.height, msg.width, 3)).copy()
            elif enc == 'rgb8':
                bgr = cv2.cvtColor(arr.reshape((msg.height, msg.width, 3)), cv2.COLOR_RGB2BGR)
            else:
                return
            with self.frame_cond:
                self.latest_rgb = bgr
                self.rgb_seq += 1
                self.frame_cond.notify()
        except Exception:
            pass

    def depth_cb(self, msg: Image):
        enc = msg.encoding.lower()
        try:
            if enc in ('16uc1', 'mono16'):
                d = np.frombuffer(msg.data, dtype=np.uint16).reshape((msg.height, msg.width)).copy()
            elif enc == '32fc1':
                arr_m = np.frombuffer(msg.data, dtype=np.float32).reshape((msg.height, msg.width))
                d = np.clip(arr_m * 1000.0, 0, 65535).astype(np.uint16)
            else:
                return
            with self.frame_cond:
                self.latest_depth = d
                self.depth_seq += 1
                if self.latest_rgb is None:
                    self.frame_cond.notify()
        except Exception:
            pass

    def _encode_nv12_fast(self, bgr: np.ndarray):
        h, w = bgr.shape[:2]
        if w == 640 and h == 480:
            scale, dx, dy = 1.0, 0, 80
            yuv = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420).reshape((-1,))
            y_sz = 640 * 480
            uv_sz = y_sz // 4
            # Write directly into the middle [80:560] slice of pre-padded 640x640 NV12
            self.nv12_buf[80 * 640:560 * 640] = yuv[:y_sz]
            uv = yuv[y_sz:].reshape((2, uv_sz)).transpose((1, 0)).reshape((-1,))
            uv_base = 640 * 640
            self.nv12_buf[uv_base + 40 * 640:uv_base + 280 * 640] = uv
            return self.nv12_buf, scale, dx, dy

        scale = min(640.0 / w, 640.0 / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        dx, dy = (640 - nw) // 2, (640 - nh) // 2
        canvas = np.full((640, 640, 3), 114, dtype=np.uint8)
        canvas[dy:dy + nh, dx:dx + nw] = cv2.resize(bgr, (nw, nh))
        yuv = cv2.cvtColor(canvas, cv2.COLOR_BGR2YUV_I420).reshape((-1,))
        area = 640 * 640
        nv12 = np.empty_like(yuv)
        nv12[:area] = yuv[:area]
        nv12[area:] = yuv[area:].reshape((2, area // 4)).transpose((1, 0)).reshape((-1,))
        return nv12, scale, dx, dy

    def _run_bpu(self, det_obj: _BpuDetector, bgr: np.ndarray, depth_mm: np.ndarray | None):
        if det_obj is None:
            return [], 0.0

        h, w = bgr.shape[:2]
        nv12, scale, dx, dy = self._encode_nv12_fast(bgr)

        t0 = time.monotonic()
        outs = det_obj.model.forward(nv12)
        bpu_ms = (time.monotonic() - t0) * 1000.0

        has_seg = det_obj.has_seg
        step_heads = 3 if has_seg else 2

        all_boxes, all_scores, all_cids, all_mcoef = [], [], [], []
        for idx_head, stride in enumerate((8, 16, 32)):
            base = idx_head * step_heads
            cls_logits = outs[base].buffer[0]
            box_raw = outs[base + 1].buffer[0]
            b_scale = det_obj.scales[base + 1]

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
                m_scale = det_obj.scales[base + 2]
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

            # Extract low-res 160x160 contours inside bbox (zero heavy full-res blend!)
            contours_img = None
            mask_low = None
            px1 = py1 = px2 = py2 = 0
            if proto is not None and mcoef is not None:
                px1 = max(0, min(159, int(bx * 0.25)))
                py1 = max(0, min(159, int(by * 0.25)))
                px2 = max(px1 + 1, min(160, int(math.ceil((bx + bw) * 0.25))))
                py2 = max(py1 + 1, min(160, int(math.ceil((by + bh) * 0.25))))
                sub_p = proto[py1:py2, px1:px2, :].astype(np.float32)
                scaled_coef = mcoef[idx] * det_obj.proto_scale
                logits_m = np.tensordot(sub_p, scaled_coef, axes=([2], [0]))
                mask_low = (logits_m > 0.0).astype(np.uint8)
                cnts, _ = cv2.findContours(mask_low, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if cnts:
                    contours_img = []
                    for c in cnts:
                        if cv2.contourArea(c) < 6:
                            continue
                        # Map prototype (px, py) -> input (x4) -> original image
                        c_f = c.astype(np.float32)
                        c_f[:, 0, 0] = (c_f[:, 0, 0] + px1) * 4.0
                        c_f[:, 0, 1] = (c_f[:, 0, 1] + py1) * 4.0
                        c_f[:, 0, 0] = (c_f[:, 0, 0] - dx) / scale
                        c_f[:, 0, 1] = (c_f[:, 0, 1] - dy) / scale
                        contours_img.append(c_f.astype(np.int32))

            # Aligned depth measurement: fast low-res nearest sample inside mask or center box ROI
            x_fwd = y_left = z_up = dist_m = angle_deg = None
            if depth_mm is not None and dw == w and dh == h:
                masked_vals = np.empty(0, dtype=np.uint16)
                if mask_low is not None and np.any(mask_low):
                    # Sample depth at 1/4 stride aligning with 160x160 mask without allocating full-res mask
                    d_sub = depth_mm[iy1:iy2:4, ix1:ix2:4]
                    mh, mw = d_sub.shape
                    if mh > 0 and mw > 0:
                        m_fit = cv2.resize(mask_low, (mw, mh), interpolation=cv2.INTER_NEAREST) > 0
                        masked_vals = d_sub[m_fit & (d_sub >= 180) & (d_sub <= 6500)]

                if masked_vals.size < 6:
                    d_roi = depth_mm[iy1:iy2, ix1:ix2]
                    rh, rw = d_roi.shape
                    cy0, cy1 = rh // 4, max(rh // 4 + 1, (3 * rh) // 4)
                    cx0, cx1 = rw // 4, max(rw // 4 + 1, (3 * rw) // 4)
                    c_roi = d_roi[cy0:cy1:2, cx0:cx1:2]
                    masked_vals = c_roi[(c_roi >= 180) & (c_roi <= 6500)]

                if masked_vals.size >= 4:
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
                'contours': contours_img,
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

    def _overlay_detections(self, canvas: np.ndarray, dets: list, draw_contours: bool = True):
        for d in dets:
            x1, y1, x2, y2 = d['bbox']
            col = PALETTE_BGR[0] if d['cls'] == 'person' else PALETTE_BGR[1 + (d['cid'] % (len(PALETTE_BGR) - 1))]
            if draw_contours and d.get('contours'):
                cv2.drawContours(canvas, d['contours'], -1, col, 2, cv2.LINE_AA)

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

    @staticmethod
    def _dist(a, b) -> float:
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @classmethod
    def _classify_hand(cls, pts: list):
        wrist = pts[0]
        palm_ref = cls._dist(pts[9], wrist)
        if palm_ref < 14.0:
            return 'TOO_FAR', False, 0

        curled_cnt = 0
        ext_cnt = 0
        for mcp, pip, tip in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20)):
            d_tip_w = cls._dist(pts[tip], wrist)
            d_pip_w = cls._dist(pts[pip], wrist)
            d_tip_m = cls._dist(pts[tip], pts[mcp])
            if d_tip_w < d_pip_w * 1.12 or d_tip_m < palm_ref * 0.78:
                curled_cnt += 1
            elif d_tip_w > d_pip_w * 1.22 and d_tip_m > palm_ref * 0.88:
                ext_cnt += 1

        d_t_mid = cls._dist(pts[4], pts[9])
        thumb_near = min(
            d_t_mid,
            cls._dist(pts[4], pts[6]),
            cls._dist(pts[4], pts[5]),
            cls._dist(pts[4], pts[13]),
        )
        thumb_tucked = (thumb_near < palm_ref * 0.90) and (d_t_mid < palm_ref * 1.12)

        if curled_cnt == 4 and thumb_tucked:
            return 'FIST', True, curled_cnt
        if curled_cnt == 4 and not thumb_tucked:
            return 'THUMB', False, curled_cnt
        if ext_cnt >= 4:
            return 'OPEN', False, curled_cnt
        return f'CURL:{curled_cnt}/4', False, curled_cnt

    def _hand_worker(self):
        hands = _mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            model_complexity=0,
            min_detection_confidence=0.52,
            min_tracking_confidence=0.52,
        )
        last_rgb_seq = -1
        try:
            while self.running and rclpy.ok():
                with self.hand_lock:
                    locked = bool(self.cycle_state.get('locked', False))
                if locked:
                    payload = {
                        'ts': round(time.monotonic(), 3),
                        'locked': True,
                        'hands_count': 0,
                        'is_right_fist': False,
                        'handedness': 'LOCKED',
                        'gesture': 'LOCKED',
                        'conf': 0.0,
                    }
                    self.pub_gesture.publish(String(data=json.dumps(payload)))
                    time.sleep(0.10)
                    continue

                rgb_copy = None
                with self.frame_lock:
                    if self.latest_rgb is not None and self.rgb_seq != last_rgb_seq:
                        last_rgb_seq = self.rgb_seq
                        rgb_copy = self.latest_rgb.copy()

                if rgb_copy is None:
                    time.sleep(0.05)
                    continue

                h, w = rgb_copy.shape[:2]
                if w == 640 and h == 480:
                    rgb_small = rgb_copy[::2, ::2, ::-1]
                else:
                    rgb_small = cv2.resize(rgb_copy[:, :, ::-1], (320, 240))
                flipped = cv2.flip(rgb_small, 1)
                res = hands.process(flipped)

                detected = []
                any_right_fist = False
                best_handed = 'NONE'
                best_gest = 'NONE'
                best_conf = 0.0

                if res.multi_hand_landmarks and res.multi_handedness:
                    for h_lms, h_cls in zip(res.multi_hand_landmarks, res.multi_handedness):
                        cls0 = h_cls.classification[0]
                        handed = str(cls0.label)
                        score = float(cls0.score)
                        pts = [
                            (int(round((1.0 - lm.x) * w)), int(round(lm.y * h)))
                            for lm in h_lms.landmark
                        ]
                        gest, is_fist, curled_cnt = self._classify_hand(pts)
                        is_right_fist = (handed == 'Right' and score >= 0.52 and is_fist)
                        if is_right_fist:
                            any_right_fist = True
                        xs = [p[0] for p in pts]
                        ys = [p[1] for p in pts]
                        bbox = [max(0, min(xs) - 8), max(0, min(ys) - 8), min(w - 1, max(xs) + 8), min(h - 1, max(ys) + 8)]
                        detected.append({
                            'handed': handed,
                            'score': round(score, 2),
                            'gesture': gest,
                            'is_fist': is_fist,
                            'is_right_fist': is_right_fist,
                            'curled': curled_cnt,
                            'pts': pts,
                            'bbox': bbox,
                        })
                        if is_right_fist or best_handed == 'NONE' or (handed == 'Right' and best_handed != 'Right'):
                            best_handed = handed
                            best_gest = gest
                            best_conf = round(score, 2)

                now = time.monotonic()
                with self.hand_lock:
                    self.latest_hand = {
                        'ts': now,
                        'hands': detected,
                        'is_right_fist': any_right_fist,
                        'handedness': best_handed,
                        'gesture': best_gest,
                        'conf': best_conf,
                    }

                payload = {
                    'ts': round(now, 3),
                    'locked': False,
                    'hands_count': len(detected),
                    'is_right_fist': any_right_fist,
                    'handedness': best_handed,
                    'gesture': best_gest,
                    'conf': best_conf,
                }
                self.pub_gesture.publish(String(data=json.dumps(payload)))
                if self.gesture_interval_sec > 0.0:
                    time.sleep(self.gesture_interval_sec)
        finally:
            try:
                hands.close()
            except Exception:
                pass

    def _overlay_hand_hud(self, canvas: np.ndarray):
        ch, cw = canvas.shape[:2]
        with self.hand_lock:
            cyc = dict(self.cycle_state)
            hand = dict(self.latest_hand)

        state = cyc.get('state', 'READY')
        locked = bool(cyc.get('locked', False))
        pos_cm = float(cyc.get('pos_cm', 0.0))
        hold_rem = float(cyc.get('hold_rem_s', 0.0))
        prog = float(cyc.get('fist_progress', 0.0))

        # Draw 21 hand landmarks when fresh and unlocked
        if (not locked) and (time.monotonic() - hand.get('ts', 0.0)) < 0.85:
            for hd in hand.get('hands', []):
                pts = hd['pts']
                if hd['is_right_fist']:
                    col = (118, 230, 0)     # bright green
                    lbl = f"RIGHT FIST {int(hd['score'] * 100)}%"
                elif hd['handed'] == 'Right':
                    col = (255, 229, 0)     # electric cyan
                    lbl = f"RIGHT: {hd['gesture']}"
                else:
                    col = (40, 179, 255)    # amber warning
                    lbl = f"LEFT ({hd['gesture']}) -> USE RIGHT"

                for a, b in HAND_CONNECTIONS:
                    cv2.line(canvas, pts[a], pts[b], col, 2, cv2.LINE_AA)
                for px, py in pts:
                    cv2.circle(canvas, (px, py), 3, (255, 255, 255), -1, cv2.LINE_AA)
                    cv2.circle(canvas, (px, py), 2, col, -1, cv2.LINE_AA)

                x1, y1, x2, y2 = hd['bbox']
                self._draw_corner_box(canvas, x1, y1, x2, y2, col, 2)
                (tw, th), _ = cv2.getTextSize(lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
                ly1 = max(26, y1 - th - 8)
                cv2.rectangle(canvas, (x1, ly1), (min(cw - 2, x1 + tw + 10), ly1 + th + 6), (10, 14, 20), -1)
                cv2.rectangle(canvas, (x1, ly1), (min(cw - 2, x1 + tw + 10), ly1 + th + 6), col, 1)
                cv2.putText(canvas, lbl, (x1 + 5, ly1 + th + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)

        # Cycle / Trigger status pill in bottom-left of video
        if locked:
            if state == 'HOLD_3S':
                badge = f"HOLD +5.0cm | {hold_rem:.1f}s | GESTURE LOCKED"
                bcol = (40, 179, 255)
            elif state == 'FWD_5CM':
                badge = f"FWD -> +5.0cm ({pos_cm:+.1f}cm) | GESTURE LOCKED"
                bcol = (255, 229, 0)
            elif state in ('RETURN_0', 'SETTLING'):
                badge = f"RETURN -> 0.0cm ({pos_cm:+.1f}cm) | LOCKED"
                bcol = (87, 61, 255)
            else:
                badge = f"{state} ({pos_cm:+.1f}cm) | LOCKED"
                bcol = (40, 179, 255)
        elif state == 'COOLDOWN':
            badge = f"AT ORIGIN {pos_cm:+.1f}cm | RELEASE HAND TO RE-ARM"
            bcol = (40, 179, 255)
        elif prog > 0.02:
            badge = f"RIGHT FIST HOLD {int(prog * 100)}% -> ARMING 5cm..."
            bcol = (118, 230, 0)
        else:
            badge = "ORIGIN 0.0cm READY | SHOW RIGHT FIST (+5cm / 3s / RET)"
            bcol = (118, 230, 0)

        (tw, th), _ = cv2.getTextSize(badge, cv2.FONT_HERSHEY_SIMPLEX, 0.43, 1)
        by1 = ch - th - 14
        cv2.rectangle(canvas, (6, by1), (min(cw - 6, 16 + tw), ch - 4), (10, 14, 20), -1)
        cv2.rectangle(canvas, (6, by1), (min(cw - 6, 16 + tw), ch - 4), bcol, 1)
        cv2.putText(canvas, badge, (11, ch - 9), cv2.FONT_HERSHEY_SIMPLEX, 0.43, bcol, 1, cv2.LINE_AA)

        if (not locked) and prog > 0.02:
            bw = int((min(cw - 14, 16 + tw) - 8) * max(0.0, min(1.0, prog)))
            cv2.rectangle(canvas, (8, ch - 6), (8 + bw, ch - 4), (118, 230, 0), -1)

    def _vision_worker(self):
        last_rgb_seq = -1
        last_depth_seq = -1
        while self.running and rclpy.ok():
            with self.frame_cond:
                while self.running and self.rgb_seq == last_rgb_seq and self.depth_seq == last_depth_seq:
                    self.frame_cond.wait(timeout=0.2)
                if not self.running:
                    break
                rgb = self.latest_rgb
                depth = self.latest_depth
                cur_r = self.rgb_seq
                cur_d = self.depth_seq
                if rgb is None and depth is None:
                    continue
                # Prefer triggering on new RGB; if no RGB yet, allow depth fallback
                if rgb is not None and cur_r == last_rgb_seq:
                    continue
                last_rgb_seq = cur_r
                last_depth_seq = cur_d

            now = time.monotonic()
            dt = max(1e-3, now - self.last_pub_ts)
            self.fps = 0.75 * self.fps + 0.25 * (1.0 / dt)
            self.last_pub_ts = now

            mode = self.modes[self.mode_idx]
            dets, bpu_ms = [], 0.0
            if rgb is not None:
                if mode == 'BPU_TURBO' and (self.det_bpu or self.seg_bpu):
                    dets, bpu_ms = self._run_bpu(self.det_bpu or self.seg_bpu, rgb, depth)
                elif mode in ('BPU_SEG_3D', 'SPLIT_FUSION', 'DEPTH_HEATMAP') and (self.seg_bpu or self.det_bpu):
                    dets, bpu_ms = self._run_bpu(self.seg_bpu or self.det_bpu, rgb, depth)

            self._publish_detections_json(mode, dets, bpu_ms)

            vis = None
            extra = ''
            dists = [d['dist'] for d in dets if d['dist'] is not None]
            nearest_str = f'{min(dists):.2f}m' if dists else '--'

            if mode in ('BPU_TURBO', 'BPU_SEG_3D') and rgb is not None:
                vis = rgb.copy()
                self._overlay_detections(vis, dets, draw_contours=(mode == 'BPU_SEG_3D'))
                self._overlay_hand_hud(vis)
                extra = f'BPU:{bpu_ms:.1f}ms | OBJ:{len(dets)} | NEAR:{nearest_str}'
            elif mode == 'SPLIT_FUSION' and rgb is not None and depth is not None:
                left = rgb.copy()
                self._overlay_detections(left, dets, draw_contours=True)
                self._overlay_hand_hud(left)
                right, dist_c = self._render_depth(depth)
                self._overlay_detections(right, dets, draw_contours=False)
                vis = np.hstack([cv2.resize(left, (320, 240)), cv2.resize(right, (320, 240))])
                extra = f'BPU:{bpu_ms:.1f}ms | OBJ:{len(dets)} | C:{dist_c:.2f}m'
            elif mode == 'DEPTH_HEATMAP' and depth is not None:
                vis, dist_c = self._render_depth(depth)
                self._overlay_detections(vis, dets, draw_contours=False)
                self._overlay_hand_hud(vis)
                extra = f'CENTER:{dist_c:.2f}m | OBJ:{len(dets)}'
            elif mode == 'ORB_FEATURES' and rgb is not None:
                vis, nkp = self._render_orb(rgb)
                self._overlay_hand_hud(vis)
                extra = f'ORB_KPS:{nkp} (VSLAM FRONT-END)'
            elif depth is not None:
                vis, dist_c = self._render_depth(depth)
                extra = f'CENTER:{dist_c:.2f}m'

            if vis is None:
                continue

            h, w = vis.shape[:2]
            cv2.rectangle(vis, (0, 0), (w, 24), (10, 14, 20), -1)
            hud = f'{mode} | {self.fps:.1f}FPS | {extra}'
            cv2.putText(vis, hud, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 235, 195), 1, cv2.LINE_AA)

            ok, enc = cv2.imencode('.jpg', vis, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
            if not ok:
                continue
            jpg_bytes = enc.tobytes()
            self.mjpeg_state.push(jpg_bytes)

            if self.pub_comp.get_subscription_count() > 0:
                out = CompressedImage()
                out.header.stamp = self.get_clock().now().to_msg()
                out.header.frame_id = 'ascamera_hp60c_camera_link_0'
                out.format = 'jpeg'
                out.data = jpg_bytes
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
