from glob import glob

from setuptools import setup

package_name = 'logistics_mission'
setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team',
    maintainer_email='team@example.com',
    description='Mission manager state machine, evaluator, launch files',
    license='MIT',
    entry_points={'console_scripts': [
        'mission_manager = logistics_mission.mission_manager:main',
        'evaluator = logistics_mission.evaluator:main',
    ]},
)
