#!/usr/bin/env python3
"""
Upgraded Mecanum Wired Gamepad Teleop Node for Rosmaster M1 + DragonRise Controller.

Directly compatible with Mcnamu_driver_M1 topics:
  /cmd_vel (Twist, omni-directional vx/vy/wz)
  /Buzzer  (std_msgs/Bool)
  /RGBLight (std_msgs/Int32)
  /Servo   (yahboomcar_msgs/ServoControl)
  /JoyState (std_msgs/Bool)

Improvements over factory yahboom_joy_M1.py:
  - Smooth acceleration/deceleration ramping (prevents mecanum wheel skid during SLAM)
  - 3 SLAM-safe speed gears (0.22 / 0.38 / 0.58 m/s) with RGBLight LED feedback
  - Optional deadman hold mode or toggle lock + disconnect watchdog auto-stop
  - Gamepad A/B/X/Y directly switch the 10-inch HDMI Workbench views
"""

import json
import math
import time
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from sensor_msgs.msg import Joy
from std_msgs.msg import Bool, Float32, Int32, String
from yahboomcar_msgs.msg import ServoControl


class M1JoyTeleopNode(Node):
    def __init__(self):
        super().__init__('m1_joy_teleop')

        self.declare_parameter('require_deadman', False)
        self.declare_parameter('watchdog_timeout', 0.45)

        self.declare_parameter('axis_vx', 1)
        self.declare_parameter('axis_vy', 0)
        self.declare_parameter('axis_wz', 2)
        self.declare_parameter('axis_gimbal_s1', 6)
        self.declare_parameter('axis_gimbal_s2', 7)
        self.declare_parameter('deadzone', 0.14)

        self.declare_parameter('btn_toggle_lock', 9)
        self.declare_parameter('btn_deadman', 7)
        self.declare_parameter('btn_gear_cycle', 6)
        self.declare_parameter('btn_gear_alt', 13)
        self.declare_parameter('btn_beep', 11)
        self.declare_parameter('btn_view_2d', 0)
        self.declare_parameter('btn_view_3d', 1)
        self.declare_parameter('btn_clear_trail', 3)
        self.declare_parameter('btn_cycle_vision', 4)
        self.declare_parameter('btn_toggle_slam', 10)
        self.declare_parameter('btn_toggle_patrol', 14)

        self.declare_parameter('linear_gears', [0.22, 0.38, 0.58])
        self.declare_parameter('angular_gears', [0.85, 1.40, 2.20])
        self.declare_parameter('max_linear_accel', 0.85)
        self.declare_parameter('max_angular_accel', 2.60)
        self.declare_parameter('control_rate_hz', 30.0)

        self.declare_parameter('init_servo_s1', 90)
        self.declare_parameter('init_servo_s2', 30)

        # Single-cycle Right-Fist 5cm round-trip parameters
        self.declare_parameter('cycle_target_m', 0.05)
        self.declare_parameter('cycle_hold_sec', 3.0)
        self.declare_parameter('cycle_v_cruise', 0.13)
        self.declare_parameter('cycle_v_min', 0.09)
        self.declare_parameter('cycle_lead_m', 0.005)
        self.declare_parameter('cycle_confirm_sec', 0.32)
        self.declare_parameter('cycle_max_leg_sec', 1.8)

        self.require_deadman = bool(self.get_parameter('require_deadman').value)
        self.watchdog_timeout = float(self.get_parameter('watchdog_timeout').value)
        self.deadzone = float(self.get_parameter('deadzone').value)

        self.ax_vx = int(self.get_parameter('axis_vx').value)
        self.ax_vy = int(self.get_parameter('axis_vy').value)
        self.ax_wz = int(self.get_parameter('axis_wz').value)
        self.ax_s1 = int(self.get_parameter('axis_gimbal_s1').value)
        self.ax_s2 = int(self.get_parameter('axis_gimbal_s2').value)

        self.btn_toggle_lock = int(self.get_parameter('btn_toggle_lock').value)
        self.btn_deadman = int(self.get_parameter('btn_deadman').value)
        self.btn_gear_cycle = int(self.get_parameter('btn_gear_cycle').value)
        self.btn_gear_alt = int(self.get_parameter('btn_gear_alt').value)
        self.btn_beep = int(self.get_parameter('btn_beep').value)
        self.btn_view_2d = int(self.get_parameter('btn_view_2d').value)
        self.btn_view_3d = int(self.get_parameter('btn_view_3d').value)
        self.btn_clear_trail = int(self.get_parameter('btn_clear_trail').value)
        self.btn_cycle_vision = int(self.get_parameter('btn_cycle_vision').value)
        self.btn_toggle_slam = int(self.get_parameter('btn_toggle_slam').value)
        self.btn_toggle_patrol = int(self.get_parameter('btn_toggle_patrol').value)

        self.linear_gears = [float(v) for v in self.get_parameter('linear_gears').value]
        self.angular_gears = [float(v) for v in self.get_parameter('angular_gears').value]
        self.max_lin_acc = float(self.get_parameter('max_linear_accel').value)
        self.max_ang_acc = float(self.get_parameter('max_angular_accel').value)

        self.init_s1 = int(self.get_parameter('init_servo_s1').value)
        self.init_s2 = int(self.get_parameter('init_servo_s2').value)
        self.s1 = self.init_s1
        self.s2 = self.init_s2

        self.cycle_target_m = float(self.get_parameter('cycle_target_m').value)
        self.cycle_hold_sec = float(self.get_parameter('cycle_hold_sec').value)
        self.cycle_v_cruise = float(self.get_parameter('cycle_v_cruise').value)
        self.cycle_v_min = float(self.get_parameter('cycle_v_min').value)
        self.cycle_lead_m = float(self.get_parameter('cycle_lead_m').value)
        self.cycle_confirm_sec = float(self.get_parameter('cycle_confirm_sec').value)
        self.cycle_max_leg_sec = float(self.get_parameter('cycle_max_leg_sec').value)

        # Single-cycle Right-Fist closed-loop FSM state
        self.cyc_state = 'READY'  # READY -> FWD_5CM -> HOLD_3S -> RETURN_0 -> SETTLING -> COOLDOWN -> READY
        self.cyc_state_ts = time.monotonic()
        self.cyc_count = 0
        self.odom_x_m = 0.0
        self.peak_cm = 0.0
        self.last_error_cm = 0.0
        self.last_vel_vx = 0.0
        self.last_vel_ts = 0.0
        self.trim_used = False
        self.trigger_pulse = 0.0

        self.gest_last_ts = 0.0
        self.gest_is_right_fist = False
        self.gest_handedness = 'NONE'
        self.gest_label = 'NONE'
        self.gest_conf = 0.0
        self.fist_hold_sec = 0.0
        self.last_fist_seen_ts = 0.0
        self.release_hold_sec = 0.0
        self.last_release_tick_ts = time.monotonic()

        # Runtime state
        self.gear_idx = 0
        self.toggle_armed = False
        self.armed = False
        self.patrol = False
        self.patrol_phase = 0.0
        self.near_zone = False
        self.last_rgb_ts = 0.0
        self.target_vx = 0.0
        self.target_vy = 0.0
        self.target_wz = 0.0
        self.cur_vx = 0.0
        self.cur_vy = 0.0
        self.cur_wz = 0.0
        self.prev_buttons = []
        self.last_joy_ts = 0.0
        self.last_step_ts = time.monotonic()

        # Publishers (exact Rosmaster M1 topic names & types)
        self.pub_cmd = self.create_publisher(Twist, '/cmd_vel', 10)
        self.pub_buzzer = self.create_publisher(Bool, '/Buzzer', 5)
        self.pub_rgb = self.create_publisher(Int32, '/RGBLight', 5)
        self.pub_servo = self.create_publisher(ServoControl, '/Servo', 10)
        self.pub_joy_state = self.create_publisher(Bool, '/JoyState', 10)
        self.pub_wb_cmd = self.create_publisher(String, '/workbench/command', 10)
        self.pub_status = self.create_publisher(String, '/workbench/teleop_status', 10)
        self.pub_cycle = self.create_publisher(String, '/workbench/cycle_status', 10)

        self.sub_joy = self.create_subscription(Joy, '/joy', self.joy_cb, 10)
        self.sub_cmd = self.create_subscription(String, '/workbench/command', self.wb_cmd_cb, 10)
        self.sub_alert = self.create_subscription(Float32, '/workbench/corridor_alert', self.alert_cb, 5)
        self.sub_vel = self.create_subscription(Twist, '/vel_raw', self.vel_cb, 20)
        self.sub_gesture = self.create_subscription(String, '/workbench/gesture', self.gesture_cb, 10)

        # Center gimbal & set initial RGB effect
        self._publish_servo()
        rate = max(10.0, float(self.get_parameter('control_rate_hz').value))
        self.timer = self.create_timer(1.0 / rate, self.control_loop)

        self.get_logger().info(
            f'M1JoyTeleopNode ready | require_deadman={self.require_deadman} | '
            f'Gear 1={self.linear_gears[0]:.2f} m/s'
        )

    @staticmethod
    def _ax(axes, idx):
        return float(axes[idx]) if 0 <= idx < len(axes) else 0.0

    @staticmethod
    def _btn(buttons, idx):
        return int(buttons[idx]) if 0 <= idx < len(buttons) else 0

    def _rising(self, buttons, idx):
        return self._btn(buttons, idx) == 1 and self._btn(self.prev_buttons, idx) == 0

    def _curve(self, val):
        if abs(val) < self.deadzone:
            return 0.0
        n = (abs(val) - self.deadzone) / max(1e-3, 1.0 - self.deadzone)
        c = 0.45 * n + 0.55 * (n * n)
        return c if val > 0.0 else -c

    def _beep_pulse(self, dur=0.07):
        self.pub_buzzer.publish(Bool(data=True))
        def _off():
            self.pub_buzzer.publish(Bool(data=False))
            t.cancel()
        t = self.create_timer(dur, _off)

    def _publish_servo(self):
        msg = ServoControl()
        msg.s1 = int(self.s1)
        msg.s2 = int(self.s2)
        if not 30 <= msg.s1 <= 150:
            msg.s2 = max(10, msg.s2)
        self.pub_servo.publish(msg)

    def wb_cmd_cb(self, msg: String):
        c = msg.data.strip()
        if c == 'TOGGLE_PATROL':
            self.patrol = not self.patrol
            self.get_logger().info(f'Corridor gimbal patrol -> {self.patrol}')
        elif c == 'CENTER_GIMBAL':
            self.patrol = False
            self.s1 = self.init_s1
            self.s2 = self.init_s2
            self._publish_servo()
        elif c in ('ABORT_CYCLE', 'STOP_CYCLE'):
            self._abort_cycle('MANUAL ABORT')

    def alert_cb(self, msg: Float32):
        if self.armed or self.cyc_state not in ('READY', 'COOLDOWN'):
            return
        d = float(msg.data)
        now = time.monotonic()
        if (now - self.last_rgb_ts) < 2.0:
            return
        if not self.near_zone and d < 1.45:
            self.near_zone = True
            self.last_rgb_ts = now
            self.pub_rgb.publish(Int32(data=3))
        elif self.near_zone and d > 1.75:
            self.near_zone = False
            self.last_rgb_ts = now
            self.pub_rgb.publish(Int32(data=1))

    def vel_cb(self, msg: Twist):
        now = time.monotonic()
        vx = float(msg.linear.x)
        if self.last_vel_ts > 0.0:
            dt = now - self.last_vel_ts
            if 0.0 < dt < 0.35:
                if self.cyc_state == 'READY' and abs(vx) < 0.005:
                    self.odom_x_m = 0.0
                else:
                    self.odom_x_m += 0.5 * (self.last_vel_vx + vx) * dt
        self.last_vel_vx = vx
        self.last_vel_ts = now

    def _estimated_x_m(self, now: float) -> float:
        if self.cyc_state == 'READY':
            return 0.0
        if self.last_vel_ts <= 0.0:
            return self.odom_x_m
        age = max(0.0, min(0.11, now - self.last_vel_ts))
        return self.odom_x_m + self.last_vel_vx * age

    def _cycle_locked(self) -> bool:
        return self.cyc_state in ('FWD_5CM', 'HOLD_3S', 'RETURN_0', 'SETTLING', 'RETURN_TRIM')

    def _abort_cycle(self, reason: str):
        if self.cyc_state != 'READY':
            self.get_logger().warn(f'Gesture cycle reset -> READY ({reason})')
        self.cyc_state = 'READY'
        self.cyc_state_ts = time.monotonic()
        self.fist_hold_sec = 0.0
        self.release_hold_sec = 0.0
        self.trim_used = False
        self.odom_x_m = 0.0
        self.cur_vx = 0.0
        self.pub_cmd.publish(Twist())
        self.pub_rgb.publish(Int32(data=1))

    def _start_cycle(self, now: float):
        self.cyc_state = 'FWD_5CM'
        self.cyc_state_ts = now
        self.cyc_count += 1
        self.odom_x_m = 0.0
        self.peak_cm = 0.0
        self.fist_hold_sec = 0.0
        self.release_hold_sec = 0.0
        self.trim_used = False
        self.trigger_pulse = 1.0
        self._beep_pulse(0.07)
        self.pub_rgb.publish(Int32(data=2))
        self.pub_wb_cmd.publish(String(data=f'CYCLE_TRIGGERED:#{self.cyc_count}'))
        self.get_logger().info(f'RIGHT_FIST confirmed! Cycle #{self.cyc_count} -> FWD +{self.cycle_target_m*100:.1f}cm')

    def gesture_cb(self, msg: String):
        now = time.monotonic()
        try:
            g = json.loads(msg.data)
        except Exception:
            return

        if g.get('locked'):
            self.gest_handedness = 'LOCKED'
            self.gest_label = 'LOCKED'
            self.gest_is_right_fist = False
            return

        self.gest_last_ts = now
        self.gest_is_right_fist = bool(g.get('is_right_fist', False))
        self.gest_handedness = str(g.get('handedness', 'NONE'))
        self.gest_label = str(g.get('gesture', 'NONE'))
        self.gest_conf = float(g.get('conf', 0.0))

        # Strictly ignore gesture triggers while cycle is in progress or chassis armed
        if self.armed or self._cycle_locked():
            self.fist_hold_sec = 0.0
            return

        if self.cyc_state == 'COOLDOWN':
            dt_rel = max(0.0, min(0.5, now - self.last_release_tick_ts))
            self.last_release_tick_ts = now
            if not self.gest_is_right_fist:
                self.release_hold_sec += dt_rel
            else:
                self.release_hold_sec = 0.0
            return

        # READY state at origin: accumulate hold while right fist stays present
        if self.cyc_state == 'READY':
            if self.gest_is_right_fist:
                dt_f = max(0.05, min(0.35, now - self.last_fist_seen_ts)) if self.last_fist_seen_ts > 0.0 else 0.16
                self.last_fist_seen_ts = now
                self.fist_hold_sec += dt_f
                if self.fist_hold_sec >= self.cycle_confirm_sec:
                    self._start_cycle(now)
            else:
                self.last_fist_seen_ts = 0.0
                self.fist_hold_sec = max(0.0, self.fist_hold_sec - 0.18)

    def joy_cb(self, msg: Joy):
        self.last_joy_ts = time.monotonic()
        axes = list(msg.axes)
        btns = list(msg.buttons)

        # Toggle unlock (btn 9)
        if self._rising(btns, self.btn_toggle_lock):
            self.toggle_armed = not self.toggle_armed
            self._beep_pulse(0.06)
            self.pub_rgb.publish(Int32(data=2 if self.toggle_armed else 1))
            self.get_logger().info(f'Drive armed -> {self.toggle_armed}')

        # Cycle 3 speed gears (L1 or L3)
        if self._rising(btns, self.btn_gear_cycle) or self._rising(btns, self.btn_gear_alt):
            self.gear_idx = (self.gear_idx + 1) % len(self.linear_gears)
            self._beep_pulse(0.05)
            self.pub_rgb.publish(Int32(data=(self.gear_idx + 1)))
            self.get_logger().info(
                f'Speed Gear -> G{self.gear_idx + 1} ({self.linear_gears[self.gear_idx]:.2f} m/s)'
            )

        # Workbench view / action shortcuts
        if self._rising(btns, self.btn_view_2d):
            self.pub_wb_cmd.publish(String(data='VIEW_2D'))
        if self._rising(btns, self.btn_view_3d):
            self.pub_wb_cmd.publish(String(data='VIEW_3D'))
        if self._rising(btns, self.btn_clear_trail):
            self.pub_wb_cmd.publish(String(data='CLEAR_TRAIL'))
            self._beep_pulse(0.05)
        if self._rising(btns, self.btn_cycle_vision):
            self.pub_wb_cmd.publish(String(data='CYCLE_VISION'))
        if self._rising(btns, self.btn_toggle_slam):
            self.pub_wb_cmd.publish(String(data='TOGGLE_SLAM'))
            self._beep_pulse(0.05)
        if self._rising(btns, self.btn_toggle_patrol):
            self.pub_wb_cmd.publish(String(data='TOGGLE_PATROL'))
            self._beep_pulse(0.04)
        if self._rising(btns, self.btn_beep):
            self._beep_pulse(0.10)

        # Gimbal reset on btn_deadman tap (works even when chassis is locked for tabletop demos)
        if (not self.require_deadman) and self._rising(btns, self.btn_deadman):
            self.patrol = False
            self.s1 = self.init_s1
            self.s2 = self.init_s2
            self._publish_servo()

        # D-Pad gimbal control always available so tabletop chassis stays safely locked
        dp_s1 = self._ax(axes, self.ax_s1)
        dp_s2 = self._ax(axes, self.ax_s2)
        if abs(dp_s1) > 0.5 or abs(dp_s2) > 0.5:
            self.patrol = False
            self.s1 = int(max(0, min(180, self.s1 + dp_s1 * 3)))
            self.s2 = int(max(0, min(100, self.s2 + dp_s2 * 3)))
            self._publish_servo()

        # Armed logic (wheels only!)
        if self.require_deadman:
            self.armed = (self._btn(btns, self.btn_deadman) == 1)
        else:
            self.armed = self.toggle_armed

        if self.armed:
            vmax = self.linear_gears[self.gear_idx]
            wmax = self.angular_gears[min(self.gear_idx, len(self.angular_gears) - 1)]
            self.target_vx = self._curve(self._ax(axes, self.ax_vx)) * vmax
            self.target_vy = self._curve(self._ax(axes, self.ax_vy)) * vmax
            self.target_wz = self._curve(self._ax(axes, self.ax_wz)) * wmax
        else:
            self.target_vx = 0.0
            self.target_vy = 0.0
            self.target_wz = 0.0

        self.prev_buttons = btns

    @staticmethod
    def _ramp(cur, tgt, step):
        diff = tgt - cur
        if abs(diff) <= step:
            return tgt
        return cur + (step if diff > 0.0 else -step)

    def _step_cycle_fsm(self, now: float, dt: float) -> float | None:
        if self.armed:
            if self.cyc_state != 'READY':
                self._abort_cycle('GAMEPAD ARMED OVERRIDE')
            return None

        # Decay stale gesture hold confirmation if camera lost hand
        if self.cyc_state == 'READY':
            if self.last_fist_seen_ts > 0.0 and (now - self.last_fist_seen_ts) > 0.55:
                self.fist_hold_sec = 0.0
                self.last_fist_seen_ts = 0.0
            self.odom_x_m = 0.0
            return None

        pos_m = self._estimated_x_m(now)
        pos_cm = pos_m * 100.0
        elapsed = now - self.cyc_state_ts

        if self.cyc_state == 'FWD_5CM':
            if pos_cm > self.peak_cm:
                self.peak_cm = pos_cm
            err = self.cycle_target_m - pos_m
            if pos_m >= (self.cycle_target_m - self.cycle_lead_m) or elapsed >= self.cycle_max_leg_sec:
                self.cyc_state = 'HOLD_3S'
                self.cyc_state_ts = now
                self.cur_vx = 0.0
                self.pub_rgb.publish(Int32(data=3))
                self.get_logger().info(f'FWD stop at {pos_cm:+.2f}cm (elapsed={elapsed:.2f}s) -> HOLD {self.cycle_hold_sec:.1f}s')
                return 0.0
            v_des = min(self.cycle_v_cruise, max(self.cycle_v_min, 2.6 * err))
            return self._ramp(self.cur_vx, v_des, 2.2 * dt)

        if self.cyc_state == 'HOLD_3S':
            if pos_cm > self.peak_cm:
                self.peak_cm = pos_cm
            if elapsed >= self.cycle_hold_sec:
                self.cyc_state = 'RETURN_0'
                self.cyc_state_ts = now
                self.pub_rgb.publish(Int32(data=4))
                self.get_logger().info(f'HOLD done (peak={self.peak_cm:+.2f}cm, pos={pos_cm:+.2f}cm) -> RETURN 0.0cm')
            return 0.0

        if self.cyc_state == 'RETURN_0':
            if pos_m <= self.cycle_lead_m or elapsed >= self.cycle_max_leg_sec:
                self.cyc_state = 'SETTLING'
                self.cyc_state_ts = now
                self.cur_vx = 0.0
                self.pub_rgb.publish(Int32(data=1))
                return 0.0
            v_des = -min(self.cycle_v_cruise, max(self.cycle_v_min, 2.6 * abs(pos_m)))
            return self._ramp(self.cur_vx, v_des, 2.2 * dt)

        if self.cyc_state == 'SETTLING':
            if elapsed < 0.35:
                return 0.0
            # Optional single micro-trim if residual error exceeds 1.0 cm
            if (not self.trim_used) and abs(pos_m) > 0.010 and elapsed < 0.90:
                self.trim_used = True
                self.cyc_state = 'RETURN_TRIM'
                self.cyc_state_ts = now
                return 0.0
            self.last_error_cm = round(pos_cm, 2)
            self.cyc_state = 'COOLDOWN'
            self.cyc_state_ts = now
            self.release_hold_sec = 0.0
            self.last_release_tick_ts = now
            self._beep_pulse(0.05)
            self.pub_wb_cmd.publish(String(data=f'CYCLE_DONE:PEAK={self.peak_cm:+.1f}cm,ERR={self.last_error_cm:+.1f}cm'))
            self.get_logger().info(f'Cycle #{self.cyc_count} returned | peak={self.peak_cm:+.2f}cm | err={self.last_error_cm:+.2f}cm')
            return 0.0

        if self.cyc_state == 'RETURN_TRIM':
            if abs(pos_m) <= 0.004 or elapsed >= 0.45:
                self.cyc_state = 'SETTLING'
                self.cyc_state_ts = now
                self.cur_vx = 0.0
                return 0.0
            return -self.cycle_v_min if pos_m > 0.0 else self.cycle_v_min

        if self.cyc_state == 'COOLDOWN':
            # Re-arm ONLY after settled at origin >= 1.0s AND hand relaxed/lowered (or no fist)
            if (elapsed >= 1.0 and self.release_hold_sec >= 0.35) or elapsed >= 4.0:
                self.cyc_state = 'READY'
                self.cyc_state_ts = now
                self.odom_x_m = 0.0
                self.fist_hold_sec = 0.0
                self.pub_rgb.publish(Int32(data=1))
                self.get_logger().info('Cycle re-armed at origin -> READY for next RIGHT FIST')
            return 0.0

        return 0.0

    def control_loop(self):
        now = time.monotonic()
        dt = max(0.005, min(0.2, now - self.last_step_ts))
        self.last_step_ts = now

        connected = (self.last_joy_ts > 0.0) and ((now - self.last_joy_ts) <= self.watchdog_timeout)
        if not connected:
            self.armed = False
            self.target_vx = self.target_vy = self.target_wz = 0.0

        auto_vx = self._step_cycle_fsm(now, dt)
        if auto_vx is not None:
            self.cur_vx = auto_vx
            self.cur_vy = 0.0
            self.cur_wz = 0.0
        else:
            mult = 1.0 if self.armed else 3.0
            self.cur_vx = self._ramp(self.cur_vx, self.target_vx, self.max_lin_acc * mult * dt)
            self.cur_vy = self._ramp(self.cur_vy, self.target_vy, self.max_lin_acc * mult * dt)
            self.cur_wz = self._ramp(self.cur_wz, self.target_wz, self.max_ang_acc * mult * dt)

        if self.patrol and (not self.armed) and (not self._cycle_locked()):
            self.patrol_phase += dt * 0.55
            target_s1 = int(round(self.init_s1 + 26.0 * math.sin(self.patrol_phase)))
            if target_s1 != self.s1:
                self.s1 = target_s1
                self.s2 = self.init_s2
                self._publish_servo()

        twist = Twist()
        twist.linear.x = float(self.cur_vx)
        twist.linear.y = float(self.cur_vy)
        twist.angular.z = float(self.cur_wz)
        self.pub_cmd.publish(twist)
        self.pub_joy_state.publish(Bool(data=bool(self.armed)))

        # Publish single-cycle closed-loop status for vision lockout & workbench charts
        est_cm = round(self._estimated_x_m(now) * 100.0, 2)
        target_cm = round(self.cycle_target_m * 100.0, 2) if self.cyc_state in ('FWD_5CM', 'HOLD_3S') else 0.0
        hold_rem = max(0.0, self.cycle_hold_sec - (now - self.cyc_state_ts)) if self.cyc_state == 'HOLD_3S' else 0.0
        fist_prog = min(1.0, self.fist_hold_sec / max(0.05, self.cycle_confirm_sec)) if self.cyc_state == 'READY' else 0.0
        pulse_out = self.trigger_pulse
        self.trigger_pulse = max(0.0, self.trigger_pulse - dt * 3.2)

        cyc_payload = {
            'state': self.cyc_state,
            'locked': self._cycle_locked() or self.cyc_state == 'RETURN_TRIM',
            'target_cm': target_cm,
            'actual_cm': est_cm,
            'cmd_vx': round(self.cur_vx, 3),
            'vel_vx': round(self.last_vel_vx, 3),
            'hold_rem_s': round(hold_rem, 2),
            'fist_progress': round(fist_prog, 2),
            'gesture': self.gest_label,
            'handedness': self.gest_handedness,
            'is_right_fist': self.gest_is_right_fist,
            'gest_conf': round(self.gest_conf, 2),
            'cycles': self.cyc_count,
            'peak_cm': round(self.peak_cm, 2),
            'last_error_cm': self.last_error_cm,
            'trigger_pulse': round(pulse_out, 2),
        }
        self.pub_cycle.publish(String(data=json.dumps(cyc_payload)))

        status = {
            'connected': connected,
            'deadman': self.armed,
            'gear': self.gear_idx + 1,
            'v_max': self.linear_gears[self.gear_idx],
            'cmd_vx': round(self.cur_vx, 3),
            'cmd_vy': round(self.cur_vy, 3),
            'cmd_wz': round(self.cur_wz, 3),
            'gimbal_s1': self.s1,
            'gimbal_s2': self.s2,
            'patrol': self.patrol,
        }
        self.pub_status.publish(String(data=json.dumps(status)))


def main(args=None):
    rclpy.init(args=args)
    node = M1JoyTeleopNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.pub_cmd.publish(Twist())
        node.pub_buzzer.publish(Bool(data=False))
        node.pub_rgb.publish(Int32(data=0))
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
