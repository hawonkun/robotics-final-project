from glob import glob

from setuptools import setup

package_name = 'so101_control'
setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team',
    maintainer_email='team@example.com',
    description='SO-101 kinematics, waypoint pick-and-place, command mux, leader teleop',
    license='MIT',
    entry_points={'console_scripts': [
        'waypoint_player = so101_control.waypoint_player:main',
        'command_mux = so101_control.command_mux:main',
        'leader_teleop = so101_control.leader_teleop:main',
        'design_waypoints = so101_control.design_waypoints:main',
    ]},
)
