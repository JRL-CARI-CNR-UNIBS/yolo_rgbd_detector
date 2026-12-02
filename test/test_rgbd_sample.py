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

"""Tests of the RGB-D sample files (no ROS, no model)."""

import os

import numpy as np
import pytest

from yolo_rgbd_detector.rgbd_sample import (
    check_expected,
    depth_preview,
    depth_to_mm,
    find_samples,
    load_sample,
    RgbdSample,
    save_sample,
)


def _sample(name='s'):
    bgr = np.zeros((4, 6, 3), np.uint8)
    bgr[1, 2] = (10, 20, 30)
    depth = np.arange(24, dtype=np.uint16).reshape(4, 6) * 100
    return RgbdSample(name=name, bgr=bgr, depth_mm=depth, frame_id='cam',
                      k=[500.0, 0, 3, 0, 500.0, 2, 0, 0, 1], d=[0.1, 0, 0, 0, 0],
                      distortion_model='plumb_bob', source='/wrist',
                      stamp={'sec': 3, 'nanosec': 4}, classes=['cup', 'red box'],
                      min_score=0.4, expected={'cup': 2})


def test_round_trip(tmp_path):
    s = _sample()
    save_sample(str(tmp_path / 's'), s)
    r = load_sample(str(tmp_path / 's'))
    assert r.name == 's'
    assert np.array_equal(r.bgr, s.bgr)
    assert r.depth_mm.dtype == np.uint16 and np.array_equal(r.depth_mm, s.depth_mm)
    assert (r.frame_id, r.k, r.d, r.distortion_model) == (s.frame_id, s.k, s.d, 'plumb_bob')
    assert (r.source, r.stamp, r.classes, r.min_score, r.expected) == \
        ('/wrist', {'sec': 3, 'nanosec': 4}, ['cup', 'red box'], 0.4, {'cup': 2})


def test_size_mismatch(tmp_path):
    s = _sample()
    s.depth_mm = s.depth_mm[:3]
    with pytest.raises(ValueError):
        save_sample(str(tmp_path / 's'), s)


def test_depth_to_mm():
    m = np.array([[0.5, np.nan], [np.inf, 70.0]], np.float32)
    assert depth_to_mm(m, '32FC1').tolist() == [[500, 0], [0, 65535]]
    raw = np.array([[1, 2]], np.uint16)
    assert depth_to_mm(raw, '16UC1').tolist() == [[1, 2]]
    with pytest.raises(ValueError):
        depth_to_mm(raw, 'rgb8')


def test_find_samples(tmp_path):
    for n in ('b', 'a', 'sub/c'):
        save_sample(str(tmp_path / n), _sample(os.path.basename(n)))
    (tmp_path / 'empty').mkdir()
    found = [os.path.relpath(p, tmp_path) for p in find_samples(str(tmp_path))]
    assert found == ['a', 'b', os.path.join('sub', 'c')]
    assert find_samples(str(tmp_path / 'a')) == [str(tmp_path / 'a')]


def test_check_expected():
    assert check_expected({'cup': 2}, ['cup', 'bowl', 'cup']) == []
    assert check_expected({'cup': 1, 'box': 1}, ['cup', 'cup']) == \
        ['cup: expected 1, got 2', 'box: expected 1, got 0']


def test_depth_preview():
    vis = depth_preview(_sample().depth_mm)
    assert vis.shape == (4, 6, 3) and vis.dtype == np.uint8
    assert (vis[0, 0] == 0).all()          # depth 0 = no data = black
