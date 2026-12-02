# Copyright 2026 Manuel Beschi
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'yolo_rgbd_detector'


def tree(src, dst):
    """data_files entries for every file under src (test samples)."""
    entries = []
    for root, _, files in os.walk(src):
        if files:
            entries.append((os.path.join(dst, os.path.relpath(root, src)),
                            [os.path.join(root, f) for f in sorted(files)]))
    return entries


setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml', 'README.md', 'LICENSE', 'CHANGELOG.rst']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
        (os.path.join('share', package_name, 'config'), glob('config/*.yaml')),
        (os.path.join('share', package_name, 'docs'), glob('docs/*.md')),
    ] + tree('test/data', os.path.join('share', package_name, 'test', 'data')),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='Manuel Beschi',
    maintainer_email='manuel.beschi@unibs.it',
    description='YOLO object detection on RGB-D images with 3D centroids.',
    license='Apache-2.0',
    extras_require={'test': ['pytest']},
    entry_points={
        'console_scripts': [
            'detector_node = yolo_rgbd_detector.detector_node:main',
            'detect_once = yolo_rgbd_detector.detect_once:main',
            'save_rgbd = yolo_rgbd_detector.save_rgbd:main',
            'detect_folder = yolo_rgbd_detector.detect_folder:main',
        ],
    },
)
