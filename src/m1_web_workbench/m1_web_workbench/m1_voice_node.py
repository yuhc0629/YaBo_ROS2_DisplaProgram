#!/usr/bin/env python3
"""
Offline Chinese Voice Wakeup, ASR & Announcement Node for Rosmaster M1 + RDK X5.

Features:
  1. 100% Offline Chinese Speech Playback via pre-synthesized 16kHz WAV clips + aplay:
     - Live motion announcements for the Right-Fist 5cm round-trip FSM
     - Dynamic front-object reporting (COCO 80 Chinese classes + exact meter distance)
  2. Dual Wakeup Path (Offline):
     - Hardware serial wakeup from Yahboom /dev/myspeech (AA 55 01..06 00 FB @ 115200)
     - Direct continuous offline Vosk Chinese ASR matching ("小车小车前方有什么东西呀", etc.)
  3. Acoustic Echo Guard: mutes mic ASR during speaker output + tail guard so the
     robot never self-triggers on its own voice.
"""

import json
import os
import queue
import serial
import struct
import subprocess
import threading
import time
import wave
from pathlib import Path

import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from std_msgs.msg import Float32, String

try:
    import vosk
    vosk.SetLogLevel(-1)
except Exception:
    vosk = None

try:
    import webrtcvad as _webrtcvad
except Exception:
    _webrtcvad = None


COCO_CN = (
    ('person', '人'), ('bicycle', '自行车'), ('car', '汽车'), ('motorcycle', '摩托车'),
    ('airplane', '飞机'), ('bus', '公交车'), ('train', '火车'), ('truck', '卡车'),
    ('boat', '船'), ('traffic light', '红绿灯'), ('fire hydrant', '消防栓'), ('stop sign', '停止标志'),
    ('parking meter', '停车计时器'), ('bench', '长椅'), ('bird', '小鸟'), ('cat', '小猫'),
    ('dog', '小狗'), ('horse', '马'), ('sheep', '羊'), ('cow', '牛'),
    ('elephant', '大象'), ('bear', '熊'), ('zebra', '斑马'), ('giraffe', '长颈鹿'),
    ('backpack', '双肩包'), ('umbrella', '雨伞'), ('handbag', '手提包'), ('tie', '领带'),
    ('suitcase', '行李箱'), ('frisbee', '飞盘'), ('skis', '滑雪板'), ('snowboard', '单板滑雪'),
    ('sports ball', '运动球'), ('kite', '风筝'), ('baseball bat', '棒球棒'), ('baseball glove', '棒球手套'),
    ('skateboard', '滑板'), ('surfboard', '冲浪板'), ('tennis racket', '网球拍'), ('bottle', '水瓶'),
    ('wine glass', '红酒杯'), ('cup', '水杯'), ('fork', '叉子'), ('knife', '餐刀'),
    ('spoon', '勺子'), ('bowl', '碗'), ('banana', '香蕉'), ('apple', '苹果'),
    ('sandwich', '三明治'), ('orange', '橙子'), ('broccoli', '西兰花'), ('carrot', '胡萝卜'),
    ('hot dog', '热狗'), ('pizza', '披萨'), ('donut', '甜甜圈'), ('cake', '蛋糕'),
    ('chair', '椅子'), ('couch', '沙发'), ('potted plant', '盆栽植物'), ('bed', '床'),
    ('dining table', '餐桌'), ('toilet', '马桶'), ('tv', '显示器'), ('laptop', '笔记本电脑'),
    ('mouse', '鼠标'), ('remote', '遥控器'), ('keyboard', '键盘'), ('cell phone', '手机'),
    ('microwave', '微波炉'), ('oven', '烤箱'), ('toaster', '烤面包机'), ('sink', '水槽'),
    ('refrigerator', '冰箱'), ('book', '书本'), ('clock', '时钟'), ('vase', '花瓶'),
    ('scissors', '剪刀'), ('teddy bear', '泰迪熊'), ('hair drier', '吹风机'), ('toothbrush', '牙刷'),
)
CLS_TO_WAV = {en: f'coco_{idx}' for idx, (en, _cn) in enumerate(COCO_CN)}
CLS_TO_CN = {en: cn for en, cn in COCO_CN}

WAKE_WORDS = ('小车', '晓车', '小扯', '小茶', '小雅', '小亚', '你好小')
FRONT_KEYS = ('前方', '钱方', '千方', '前面', '面前', '眼前', '有什么', '什么东西', '什么物体', '啥东西', '东西', '物体', '是什么', '最近', '置信')

ASR_GRAMMAR = [
    '小车', '小', '车', '你好', '前方', '前面', '面前', '眼前',
    '有', '什么', '东西', '物体', '是', '最近', '最高', '最', '高', '置信', '度',
    '开启', '打开', '关闭', '建', '图', '地图', '切换', '视觉', '画面', '介绍', '自己',
    '呀', '啊', '的', '了', '[unk]',
]


class M1VoiceNode(Node):
    def __init__(self):
        super().__init__('m1_voice_node')

        self.declare_parameter('speech_port', '/dev/myspeech')
        self.declare_parameter('speech_baud', 115200)
        self.declare_parameter('audio_dev', 'plughw:0,0')
        self.declare_parameter('vosk_model_dir', str(Path.home() / 'ws_exhibition_web' / 'models' / 'vosk-model-small-cn-0.22'))
        self.declare_parameter('audio_dir', '')

        self.speech_port = str(self.get_parameter('speech_port').value)
        self.speech_baud = int(self.get_parameter('speech_baud').value)
        self.audio_dev = str(self.get_parameter('audio_dev').value)
        self.vosk_model_dir = str(self.get_parameter('vosk_model_dir').value)

        audio_dir = str(self.get_parameter('audio_dir').value)
        if not audio_dir:
            try:
                cand = Path(get_package_share_directory('m1_web_workbench')) / 'audio'
                if cand.is_dir():
                    audio_dir = str(cand)
            except Exception:
                pass
        if not audio_dir:
            audio_dir = str(Path(__file__).resolve().parent.parent / 'audio')
        self.audio_dir = Path(audio_dir)

        self.wav_cache = {}
        self._preload_wavs()

        self.state_lock = threading.Lock()
        self.latest_dets = {'ts': 0.0, 'targets': []}
        self.lidar_front = 9.9
        self.prev_cyc_state = 'READY'
        self.cycle_announced = False

        self.wakeup_until = 0.0
        self.mute_mic_until = 0.0
        self.last_cmd_ts = 0.0
        self.last_cmd_tag = ''
        self.last_heard = ''
        self.last_spoken = ''
        self.serial_ok = False
        self.asr_ok = False
        self.running = True

        self.speak_q = queue.Queue(maxsize=4)

        self.sub_cycle = self.create_subscription(String, '/workbench/cycle_status', self.cycle_cb, 10)
        self.sub_det = self.create_subscription(String, '/workbench/detections', self.det_cb, 5)
        self.sub_alert = self.create_subscription(Float32, '/workbench/corridor_alert', self.alert_cb, 5)
        self.sub_cmd = self.create_subscription(String, '/workbench/command', self.wb_cmd_cb, 10)

        self.pub_wb_cmd = self.create_publisher(String, '/workbench/command', 10)
        self.pub_voice_status = self.create_publisher(String, '/workbench/voice_status', 10)

        self.create_timer(0.4, self._publish_status)

        threading.Thread(target=self._speaker_worker, daemon=True).start()
        threading.Thread(target=self._serial_wakeup_worker, daemon=True).start()
        threading.Thread(target=self._asr_mic_worker, daemon=True).start()

        self.get_logger().info(
            f'M1VoiceNode ready | wavs={len(self.wav_cache)} | dev={self.audio_dev} | serial={self.speech_port}'
        )

    def _preload_wavs(self):
        if not self.audio_dir.is_dir():
            self.get_logger().warn(f'Audio directory missing: {self.audio_dir}')
            return
        for p in self.audio_dir.glob('*.wav'):
            try:
                with wave.open(str(p), 'rb') as w:
                    if w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2:
                        self.wav_cache[p.stem] = w.readframes(w.getnframes())
            except Exception:
                pass

    def _enqueue_speech(self, keys: list, caption: str, flush: bool = False):
        if flush:
            while not self.speak_q.empty():
                try:
                    self.speak_q.get_nowait()
                except queue.Empty:
                    break
        if self.speak_q.full():
            try:
                self.speak_q.get_nowait()
            except queue.Empty:
                pass
        self.speak_q.put((keys, caption))

    def _speaker_worker(self):
        gap = b'\x00' * (16000 * 2 * 35 // 1000)  # 35ms natural spacing
        tmp_wav = '/tmp/m1_voice_play.wav'
        while self.running and rclpy.ok():
            try:
                keys, caption = self.speak_q.get(timeout=0.3)
            except queue.Empty:
                continue

            chunks = []
            for k in keys:
                pcm = self.wav_cache.get(k)
                if pcm:
                    chunks.append(pcm)
            if not chunks:
                continue

            pcm_all = gap.join(chunks)
            dur = len(pcm_all) / 32000.0
            try:
                with wave.open(tmp_wav, 'wb') as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(16000)
                    w.writeframes(pcm_all)
            except Exception as exc:
                self.get_logger().warn(f'Failed to write WAV: {exc}')
                continue

            with self.state_lock:
                self.last_spoken = caption
                self.mute_mic_until = max(self.mute_mic_until, time.monotonic() + dur + 0.40)

            try:
                res = subprocess.run(
                    ['aplay', '-D', self.audio_dev, '-q', tmp_wav],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=max(4.0, dur + 3.0),
                )
                if res.returncode != 0:
                    subprocess.run(
                        ['aplay', '-q', tmp_wav],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        timeout=max(4.0, dur + 3.0),
                    )
            except Exception as exc:
                self.get_logger().warn(f'aplay failed: {exc}')

            with self.state_lock:
                self.mute_mic_until = max(self.mute_mic_until, time.monotonic() + 0.25)

    def _dist_to_keys(self, dist_m: float):
        s = f'{max(0.0, min(9.99, float(dist_m))):.2f}'
        keys = []
        for ch in s:
            if ch == '.':
                keys.append('point')
            elif '0' <= ch <= '9':
                keys.append(f'd{ch}')
        keys.append('meter')
        return keys, s

    def _announce_front_object(self, prefer_conf: bool = False):
        now = time.monotonic()
        with self.state_lock:
            dets = dict(self.latest_dets)
            lidar_f = float(self.lidar_front)

        fresh = (now - dets.get('ts', 0.0)) <= 1.6
        targets = dets.get('targets', []) if fresh else []

        if not targets:
            if lidar_f < 4.5:
                d_keys, d_str = self._dist_to_keys(lidar_f)
                self._enqueue_speech(
                    ['no_object', 'obs_only'] + d_keys,
                    f'未见明显物体，雷达前方障碍物约 {d_str}m',
                    flush=True,
                )
            else:
                self._enqueue_speech(['no_object'], '正前方暂未检测到明确物体', flush=True)
            return

        with_dist = [t for t in targets if t.get('dist') is not None]
        nearest = min(with_dist, key=lambda t: float(t['dist'])) if with_dist else None
        best_conf = max(targets, key=lambda t: float(t.get('conf') or 0.0))

        def _cls_wav(t):
            return CLS_TO_WAV.get(str(t.get('cls', '')), '')

        def _cls_cn(t):
            en = str(t.get('cls', '物体'))
            return CLS_TO_CN.get(en, en)

        if prefer_conf or nearest is None:
            chosen = best_conf
            w_cls = _cls_wav(chosen)
            cn = _cls_cn(chosen)
            keys = ['prefix_conf'] + ([w_cls] if w_cls else [])
            cap = f'置信度最高: {cn} ({int((chosen.get("conf") or 0)*100)}%)'
            if chosen.get('dist') is not None:
                d_keys, d_str = self._dist_to_keys(chosen['dist'])
                keys += ['dist_is'] + d_keys
                cap += f' · {d_str}m'
            self._enqueue_speech(keys, cap, flush=True)
            return

        # Default: nearest object in front (+ also mention highest confidence if different class)
        w_near = _cls_wav(nearest)
        cn_near = _cls_cn(nearest)
        d_keys, d_str = self._dist_to_keys(nearest['dist'])
        keys = ['prefix_near'] + ([w_near] if w_near else []) + ['dist_is'] + d_keys
        cap = f'最近: {cn_near} ({d_str}m)'
        if best_conf.get('cls') != nearest.get('cls') and _cls_wav(best_conf):
            cn_conf = _cls_cn(best_conf)
            keys += ['also_conf', _cls_wav(best_conf)]
            cap += f' | 置信最高: {cn_conf}'
        self._enqueue_speech(keys, cap, flush=True)

    def cycle_cb(self, msg: String):
        try:
            st = json.loads(msg.data)
        except Exception:
            return
        cur = str(st.get('state', 'READY'))
        prev = self.prev_cyc_state
        if cur == prev:
            return
        self.prev_cyc_state = cur

        if cur == 'FWD_5CM':
            self.cycle_announced = True
            self._enqueue_speech(['fwd_5cm'], '收到右手握拳，前进 5cm', flush=True)
        elif cur == 'HOLD_3S':
            self._enqueue_speech(['hold_3s'], '已到位 +5cm，保持 3 秒', flush=False)
        elif cur == 'RETURN_0':
            self._enqueue_speech(['return_origin'], '延时结束，自动回归原点', flush=False)
        elif cur == 'READY' and prev in ('COOLDOWN', 'SETTLING') and self.cycle_announced:
            self.cycle_announced = False
            self._enqueue_speech(['rearmed'], '已回原点，等待下一次右手握拳', flush=False)

    def det_cb(self, msg: String):
        try:
            d = json.loads(msg.data)
            with self.state_lock:
                self.latest_dets = {
                    'ts': time.monotonic(),
                    'targets': d.get('targets', []),
                }
        except Exception:
            pass

    def alert_cb(self, msg: Float32):
        with self.state_lock:
            self.lidar_front = float(msg.data)

    def wb_cmd_cb(self, msg: String):
        cmd = msg.data.strip()
        if cmd == 'VOICE_QUERY_FRONT':
            self._announce_front_object(prefer_conf=False)
        elif cmd == 'VOICE_QUERY_CONF':
            self._announce_front_object(prefer_conf=True)

    def _serial_wakeup_worker(self):
        while self.running and rclpy.ok():
            ser = None
            try:
                ser = serial.Serial(port=self.speech_port, baudrate=self.speech_baud, timeout=0.3)
                self.serial_ok = True
                self.get_logger().info(f'Serial wakeup board opened: {self.speech_port}')
                step = 1
                cmd_id = 0
                last_wake_ts = 0.0
                while self.running and rclpy.ok() and ser.is_open:
                    b = ser.read(1)
                    if not b:
                        continue
                    v = b[0]
                    if step == 1 and v == 0xAA:
                        step = 2
                    elif step == 2 and v == 0x55:
                        step = 3
                    elif step == 3 and 1 <= v <= 6:
                        cmd_id = v
                        step = 4
                    elif step == 4 and v == 0x00:
                        step = 5
                    elif step == 5 and v == 0xFB:
                        step = 1
                        now = time.monotonic()
                        if (now - last_wake_ts) >= 1.5:
                            last_wake_ts = now
                            with self.state_lock:
                                self.wakeup_until = now + 5.5
                                self.last_heard = f'串口唤醒 (#{cmd_id})'
                            self.get_logger().info(f'/dev/myspeech wakeup frame cmd_id={cmd_id}')
                            self._enqueue_speech(['wakeup'], '我在，请讲', flush=True)
                    else:
                        step = 2 if v == 0xAA else 1
            except Exception:
                self.serial_ok = False
                time.sleep(2.5)
            finally:
                try:
                    if ser and ser.is_open:
                        ser.close()
                except Exception:
                    pass

    def _process_asr_text(self, text: str, is_final: bool) -> bool:
        clean = text.replace(' ', '').strip()
        if not clean:
            return False
        now = time.monotonic()
        with self.state_lock:
            woken_serial = now < self.wakeup_until

        has_wake_word = any(w in clean for w in WAKE_WORDS)
        woken = woken_serial or has_wake_word
        if not woken:
            return False

        intent = None
        if any(k in clean for k in FRONT_KEYS):
            intent = 'QUERY_CONF' if ('置信' in clean or '确定' in clean) else 'QUERY_FRONT'
        elif '开' in clean and '建图' in clean:
            intent = 'SLAM_ON'
        elif ('关' in clean or '停' in clean) and '建图' in clean:
            intent = 'SLAM_OFF'
        elif ('切' in clean or '换' in clean) and ('视觉' in clean or '画面' in clean or '热力' in clean or '分割' in clean):
            intent = 'CYCLE_VISION'
        elif '介绍' in clean or '你是谁' in clean:
            intent = 'INTRO'

        if intent is None:
            if is_final and has_wake_word and len(clean) <= 8:
                if (now - self.last_cmd_ts) >= 2.2:
                    self.last_cmd_ts = now
                    with self.state_lock:
                        self.wakeup_until = now + 5.0
                        self.last_heard = clean
                    self._enqueue_speech(['wakeup'], '我在，请讲', flush=True)
                    return True
            return False

        if (now - self.last_cmd_ts) < 2.2 and self.last_cmd_tag == intent:
            return True

        self.last_cmd_ts = now
        self.last_cmd_tag = intent
        with self.state_lock:
            self.wakeup_until = 0.0
            self.last_heard = clean

        self.get_logger().info(f'Offline ASR matched [{intent}] from "{clean}" (final={is_final})')
        if intent == 'QUERY_FRONT':
            self._announce_front_object(prefer_conf=False)
        elif intent == 'QUERY_CONF':
            self._announce_front_object(prefer_conf=True)
        elif intent == 'SLAM_ON':
            self.pub_wb_cmd.publish(String(data='SLAM_ON'))
            self._enqueue_speech(['slam_on'], '语音开启建图', flush=True)
        elif intent == 'SLAM_OFF':
            self.pub_wb_cmd.publish(String(data='SLAM_OFF'))
            self._enqueue_speech(['slam_off'], '语音关闭建图', flush=True)
        elif intent == 'CYCLE_VISION':
            self.pub_wb_cmd.publish(String(data='CYCLE_VISION'))
            self._enqueue_speech(['vision_next'], '语音切换视觉模式', flush=True)
        elif intent == 'INTRO':
            self._enqueue_speech(['intro'], '系统语音自我介绍中', flush=True)
        return True

    def _asr_mic_worker(self):
        if vosk is None:
            self.get_logger().warn('vosk not installed; mic ASR disabled')
            return
        if not Path(self.vosk_model_dir).is_dir():
            self.get_logger().warn(f'Vosk model directory missing: {self.vosk_model_dir}')
            return

        try:
            model = vosk.Model(self.vosk_model_dir)
            rec = vosk.KaldiRecognizer(model, 16000, json.dumps(ASR_GRAMMAR, ensure_ascii=False))
            self.asr_ok = True
            self.get_logger().info(f'Loaded offline Vosk CN grammar ASR: {self.vosk_model_dir}')
        except Exception as exc:
            self.get_logger().error(f'Failed to load Vosk model: {exc}')
            return

        vad = _webrtcvad.Vad(1) if _webrtcvad is not None else None
        # 30ms @ 16kHz 16-bit mono = 960 bytes
        frame_bytes = 960
        chunk_cnt = 0

        while self.running and rclpy.ok():
            proc = None
            try:
                proc = subprocess.Popen(
                    ['arecord', '-D', self.audio_dev, '-q', '-t', 'raw', '-f', 'S16_LE', '-r', '16000', '-c', '1'],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                )
                ring = []
                speech_hist = []
                active = False
                silence_frames = 0
                while self.running and rclpy.ok():
                    data = proc.stdout.read(frame_bytes)
                    if not data or len(data) < frame_bytes:
                        break
                    if time.monotonic() < self.mute_mic_until:
                        ring.clear()
                        speech_hist.clear()
                        if active:
                            rec.Reset()
                            active = False
                        continue

                    if vad is None:
                        if rec.AcceptWaveform(data):
                            res = json.loads(rec.Result())
                            self._process_asr_text(res.get('text', ''), is_final=True)
                        else:
                            part = json.loads(rec.PartialResult())
                            if self._process_asr_text(part.get('partial', ''), is_final=False):
                                rec.Reset()
                        continue

                    is_sp = False
                    try:
                        is_sp = vad.is_speech(data, 16000)
                    except Exception:
                        is_sp = True

                    if not active:
                        ring.append(data)
                        if len(ring) > 10:
                            ring.pop(0)
                        speech_hist.append(1 if is_sp else 0)
                        if len(speech_hist) > 6:
                            speech_hist.pop(0)
                        if sum(speech_hist) >= 3:
                            active = True
                            silence_frames = 0
                            for pre in ring:
                                rec.AcceptWaveform(pre)
                            ring.clear()
                            speech_hist.clear()
                    else:
                        if is_sp:
                            silence_frames = 0
                        else:
                            silence_frames += 1

                        if rec.AcceptWaveform(data):
                            res = json.loads(rec.Result())
                            if self._process_asr_text(res.get('text', ''), is_final=True):
                                active = False
                                rec.Reset()
                                continue
                        else:
                            chunk_cnt += 1
                            if (chunk_cnt % 6) == 0:
                                part = json.loads(rec.PartialResult())
                                if self._process_asr_text(part.get('partial', ''), is_final=False):
                                    active = False
                                    rec.Reset()
                                    continue

                        # End of utterance (~840ms silence)
                        if silence_frames >= 28:
                            res = json.loads(rec.FinalResult())
                            self._process_asr_text(res.get('text', ''), is_final=True)
                            active = False
                            rec.Reset()
            except Exception as exc:
                self.get_logger().warn(f'Mic ASR loop retrying: {exc}')
                time.sleep(2.0)
            finally:
                if proc is not None:
                    try:
                        proc.terminate()
                        proc.wait(timeout=1.0)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass

    def _publish_status(self):
        now = time.monotonic()
        with self.state_lock:
            payload = {
                'serial_ok': self.serial_ok,
                'asr_ok': self.asr_ok,
                'wakeup_active': now < self.wakeup_until,
                'speaking': now < self.mute_mic_until,
                'last_heard': self.last_heard,
                'last_spoken': self.last_spoken,
            }
        self.pub_voice_status.publish(String(data=json.dumps(payload)))

    def destroy_node(self):
        self.running = False
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = M1VoiceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
