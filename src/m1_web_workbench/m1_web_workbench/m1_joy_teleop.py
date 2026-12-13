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

        self.sub_joy = self.create_subscription(Joy, '/joy', self.joy_cb, 10)
        self.sub_cmd = self.create_subscription(String, '/workbench/command', self.wb_cmd_cb, 10)
        self.sub_alert = self.create_subscription(Float32, '/workbench/corridor_alert', self.alert_cb, 5)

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

    def alert_cb(self, msg: Float32):
        if self.armed:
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

    def control_loop(self):
        now = time.monotonic()
        dt = max(0.005, min(0.2, now - self.last_step_ts))
        self.last_step_ts = now

        connected = (self.last_joy_ts > 0.0) and ((now - self.last_joy_ts) <= self.watchdog_timeout)
        if not connected:
            self.armed = False
            self.target_vx = self.target_vy = self.target_wz = 0.0

        mult = 1.0 if self.armed else 3.0
        self.cur_vx = self._ramp(self.cur_vx, self.target_vx, self.max_lin_acc * mult * dt)
        self.cur_vy = self._ramp(self.cur_vy, self.target_vy, self.max_lin_acc * mult * dt)
        self.cur_wz = self._ramp(self.cur_wz, self.target_wz, self.max_ang_acc * mult * dt)

        if self.patrol and (not self.armed):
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
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
