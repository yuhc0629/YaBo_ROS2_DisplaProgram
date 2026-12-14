import os
from glob import glob
from setuptools import find_packages, setup

package_name = 'm1_web_workbench'

setup(
    name=package_name,
    version='1.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*')),
        (os.path.join('share', package_name, 'web'), glob('web/*')),
        (os.path.join('share', package_name, 'audio'), glob('audio/*.wav')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='hc yu',
    maintainer_email='152367794+yuhc0629@users.noreply.github.com',
    description='Plan A: Rosmaster M1 + RDK X5 Web SLAM & Telemetry Workbench',
    license='MIT',
    entry_points={
        'console_scripts': [
            'm1_joy_teleop = m1_web_workbench.m1_joy_teleop:main',
            'hp60c_vision_node = m1_web_workbench.hp60c_vision_node:main',
            'm1_workbench_bridge = m1_web_workbench.m1_workbench_bridge:main',
            'm1_voice_node = m1_web_workbench.m1_voice_node:main',
        ],
    },
)
