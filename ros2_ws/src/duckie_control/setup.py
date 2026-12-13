from glob import glob

from setuptools import setup

package_name = 'duckie_control'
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
    description='Duckiebot LED service, differential drive, vision line follower',
    license='MIT',
    entry_points={'console_scripts': [
        'led_service = duckie_control.led_service:main',
        'diff_drive = duckie_control.diff_drive:main',
        'line_follower = duckie_control.line_follower:main',
    ]},
)
