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

"""
Run the detector on the recorded samples of test/data.

Skipped when Ultralytics is not installed or test/data has no samples.
Results in ~/.ros/yolo_rgbd_detection_test/ (or $YOLO_RGBD_TEST_OUTPUT).
Model: config/params.yaml, or $YOLO_RGBD_TEST_MODEL.
"""

import os

import pytest

from yolo_rgbd_detector.rgbd_sample import find_samples

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, 'data')
PARAMS = os.path.join(HERE, '..', 'config', 'params.yaml')


@pytest.mark.skipif(not find_samples(DATA), reason='no samples in test/data')
def test_detect_folder():
    pytest.importorskip('ultralytics')
    pytest.importorskip('object_detection_msgs')
    from yolo_rgbd_detector.detect_folder import DEFAULT_OUTPUT, run

    argv = ['detect_folder', '--data', DATA, '--params-file', PARAMS,
            '--output', os.environ.get('YOLO_RGBD_TEST_OUTPUT', DEFAULT_OUTPUT)]
    if os.environ.get('YOLO_RGBD_TEST_MODEL'):
        argv += ['--model', os.environ['YOLO_RGBD_TEST_MODEL']]
    assert run(argv) == 0, 'some samples failed: see summary.yaml in the output folder'
