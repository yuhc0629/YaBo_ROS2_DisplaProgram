#!/usr/bin/env python3
"""
Plan A Unified Launch for Rosmaster M1 + RDK X5 Web Telemetry & SLAM Workbench.

Brings up the complete real-hardware stack without modifying factory packages:
  - Mcnamu_driver_M1 + M1 URDF (with HP60C depth camera mount)
  - YDLIDAR T-mini Pro (/scan) + calibrated static TF (base_link -> laser)
  - Cartographer 2D SLAM (/map + map -> odom -> base_footprint TF)
  - Angstrong HP60C Depth Camera (ascamera) + HP60C Depth Heatmap/ORB Vision Node
  - Upgraded M1 Mecanum Wired Gamepad Teleop (DragonRise Controller)
  - 10-inch HDMI WebSocket/HTTP Engineering Workbench Bridge (port 8088)
"""

import os
from ament_index_python.packages import get_package_share_directory, get_package_share_path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import Command, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    pkg_share = get_package_share_directory('m1_web_workbench')
    gamepad_cfg = os.path.join(pkg_share, 'config', 'm1_dragonrise_gamepad.yaml')
    carto_cfg_dir = os.path.join(pkg_share, 'config')
    web_dir = os.path.join(pkg_share, 'web')

    urdf_path = get_package_share_path('yahboomcar_description') / 'urdf/yahboomcar_M1.urdf.xacro'
    sllidar_c1_launch = os.path.join(
        get_package_share_directory('sllidar_ros2'), 'launch', 'sllidar_c1_launch.py'
    )
    ydlidar_launch = os.path.join(
        get_package_share_directory('ydlidar_ros2_driver'), 'launch', 'ydlidar_launch.py'
    )
    hp60c_launch = os.path.join(
        get_package_share_directory('ascamera'), 'launch', 'hp60c.launch.py'
    )

    enable_camera = LaunchConfiguration('enable_camera')
    enable_slam = LaunchConfiguration('enable_slam')
    enable_voice = LaunchConfiguration('enable_voice')
    require_deadman = LaunchConfiguration('require_deadman')
    http_port = LaunchConfiguration('http_port')
    mjpeg_port = LaunchConfiguration('mjpeg_port')

    robot_description = ParameterValue(Command(['xacro ', str(urdf_path)]), value_type=str)

    return LaunchDescription([
        DeclareLaunchArgument('lidar_type', default_value='c1',
                              choices=['c1', 'tmini'],
                              description='LiDAR driver: c1 (Slamtec RPLIDAR C1) or tmini (YDLIDAR)'),
        DeclareLaunchArgument('enable_camera', default_value='true',
                              description='Launch Angstrong HP60C depth camera + vision node'),
        DeclareLaunchArgument('enable_slam', default_value='false',
                              description='Auto-start Cartographer 2D SLAM (toggleable anytime at runtime)'),
        DeclareLaunchArgument('enable_voice', default_value='true',
                              description='Launch offline Chinese voice wakeup, ASR, and TTS announcer'),
        DeclareLaunchArgument('require_deadman', default_value='false',
                              description='True = hold R1 to drive; False = press Btn9 to toggle unlock'),
        DeclareLaunchArgument('http_port', default_value='8088',
                              description='Workbench HTTP/WebSocket port'),
        DeclareLaunchArgument('mjpeg_port', default_value='8089',
                              description='Direct MJPEG video stream port'),

        # 1. Rosmaster M1 URDF & Robot State Publisher
        Node(
            package='robot_state_publisher',
            executable='robot_state_publisher',
            parameters=[{'robot_description': robot_description}],
        ),
        Node(
            package='joint_state_publisher',
            executable='joint_state_publisher',
        ),

        # 2. Rosmaster M1 Chassis Serial Driver (/dev/myserial)
        Node(
            package='yahboomcar_bringup',
            executable='Mcnamu_driver_M1',
            name='driver_node',
            output='screen',
        ),

        # 3. Calibrated Static TFs (verified from factory laser_bringup_no_odom_launch.py)
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='tf_base_link_to_laser',
            arguments=['0.0060585', '0', '0.14912', '0', '3.1415', '3.1415', 'base_link', 'laser'],
        ),
        Node(
            package='tf2_ros',
            executable='static_transform_publisher',
            name='tf_camera_to_hp60c',
            arguments=['0', '0', '0', '1.570796', '3.141592', '1.570796', 'camera_Link', 'ascamera_hp60c_camera_link_0'],
        ),

        # 4. LiDAR Driver (defaults to verified Slamtec RPLIDAR C1 @ 460800)
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(sllidar_c1_launch),
            condition=LaunchConfigurationEquals('lidar_type', 'c1'),
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(ydlidar_launch),
            condition=LaunchConfigurationEquals('lidar_type', 'tmini'),
        ),

        # 5. Angstrong HP60C 3D Depth Camera + High-FPS BPU + MJPEG Stream Node
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(hp60c_launch),
            condition=IfCondition(enable_camera),
        ),
        Node(
            package='m1_web_workbench',
            executable='hp60c_vision_node',
            name='hp60c_vision_node',
            output='screen',
            parameters=[{'mjpeg_port': mjpeg_port}],
            condition=IfCondition(enable_camera),
        ),

        # 6. DragonRise Gamepad Driver + Upgraded Safe Mecanum Teleop
        Node(
            package='joy',
            executable='joy_node',
            name='joy_node',
            parameters=[{'deadzone': 0.05, 'autorepeat_rate': 20.0}],
        ),
        Node(
            package='m1_web_workbench',
            executable='m1_joy_teleop',
            name='m1_joy_teleop',
            output='screen',
            parameters=[gamepad_cfg, {'require_deadman': require_deadman}],
        ),

        # 7. 10-inch HDMI WebSocket/HTTP Bridge + On-Demand Runtime Cartographer Supervisor
        Node(
            package='m1_web_workbench',
            executable='m1_workbench_bridge',
            name='m1_workbench_bridge',
            output='screen',
            parameters=[{
                'http_port': http_port,
                'mjpeg_port': mjpeg_port,
                'web_dir': web_dir,
                'carto_cfg_dir': carto_cfg_dir,
                'slam_autostart': enable_slam,
            }],
        ),

        # 8. Offline Chinese Voice Wakeup (/dev/myspeech), Vosk ASR, and Exhibition TTS Announcer
        Node(
            package='m1_web_workbench',
            executable='m1_voice_node',
            name='m1_voice_node',
            output='screen',
            condition=IfCondition(enable_voice),
        ),
    ])
