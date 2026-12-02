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
RGB-D samples on disk: one directory per frame.

Layout of ``<sample>/``::

    color.png     8-bit BGR image
    depth.png     16-bit depth in millimeters, aligned to color (0 = no data)
    sample.yaml   camera intrinsics, frame, classes to detect, expected objects

``sample.yaml``::

    camera:
      frame_id: wrist_color_optical_frame
      width: 640
      height: 480
      k: [fx, 0, cx, 0, fy, cy, 0, 0, 1]
      d: [...]                  # distortion (stored, not used)
      distortion_model: plumb_bob
    source: /wrist              # camera namespace it was recorded from
    stamp: {sec: 0, nanosec: 0}
    classes: [cup, bowl]        # request classes (empty = node default)
    min_score: 0.0              # 0 = node default
    expected: {cup: 2, bowl: 1} # exact counts checked by detect_folder (empty = no check)

Only numpy, OpenCV and PyYAML: no ROS imports.
"""

from dataclasses import dataclass, field
import os
from typing import Dict, List

import cv2
import numpy as np
import yaml

COLOR_FILE = 'color.png'
DEPTH_FILE = 'depth.png'
META_FILE = 'sample.yaml'


@dataclass
class RgbdSample:
    """One RGB-D frame with its camera and test metadata."""

    name: str
    bgr: np.ndarray                 # H x W x 3 uint8
    depth_mm: np.ndarray            # H x W uint16, millimeters
    frame_id: str
    k: List[float]                  # 3x3 row-major intrinsics
    d: List[float] = field(default_factory=list)
    distortion_model: str = ''
    source: str = ''
    stamp: Dict[str, int] = field(default_factory=lambda: {'sec': 0, 'nanosec': 0})
    classes: List[str] = field(default_factory=list)
    min_score: float = 0.0
    expected: Dict[str, int] = field(default_factory=dict)


def depth_to_mm(depth: np.ndarray, encoding: str) -> np.ndarray:
    """Convert a raw depth image (16UC1 mm or 32FC1 m) to uint16 millimeters."""
    if encoding in ('16UC1', 'mono16'):
        return depth.astype(np.uint16)
    if encoding == '32FC1':
        mm = np.nan_to_num(depth.astype(np.float64) * 1000.0, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(np.round(mm), 0, 65535).astype(np.uint16)
    raise ValueError(f"Unsupported depth encoding '{encoding}' (16UC1 or 32FC1)")


def is_sample_dir(path: str) -> bool:
    """Tell whether a directory holds a sample."""
    return all(os.path.isfile(os.path.join(path, f)) for f in (COLOR_FILE, DEPTH_FILE, META_FILE))


def find_samples(root: str) -> List[str]:
    """Return the sample directories under root (root itself or its subdirectories), sorted."""
    if is_sample_dir(root):
        return [root]
    found = []
    for dirpath, dirnames, _ in os.walk(root):
        dirnames.sort()
        if is_sample_dir(dirpath):
            found.append(dirpath)
    return sorted(found)


def save_sample(path: str, s: RgbdSample) -> None:
    """Write a sample directory (created if missing, files overwritten)."""
    if s.depth_mm.shape[:2] != s.bgr.shape[:2]:
        raise ValueError(f'depth {s.depth_mm.shape[:2]} and color {s.bgr.shape[:2]} sizes differ')
    os.makedirs(path, exist_ok=True)
    if not cv2.imwrite(os.path.join(path, COLOR_FILE), s.bgr):
        raise IOError(f'Cannot write {path}/{COLOR_FILE}')
    if not cv2.imwrite(os.path.join(path, DEPTH_FILE), s.depth_mm.astype(np.uint16)):
        raise IOError(f'Cannot write {path}/{DEPTH_FILE}')
    h, w = s.bgr.shape[:2]
    meta = {
        'camera': {'frame_id': s.frame_id, 'width': int(w), 'height': int(h),
                   'k': [float(v) for v in s.k], 'd': [float(v) for v in s.d],
                   'distortion_model': s.distortion_model},
        'source': s.source,
        'stamp': {'sec': int(s.stamp.get('sec', 0)), 'nanosec': int(s.stamp.get('nanosec', 0))},
        'classes': list(s.classes),
        'min_score': float(s.min_score),
        'expected': {str(k): int(v) for k, v in s.expected.items()},
    }
    with open(os.path.join(path, META_FILE), 'w') as f:
        yaml.safe_dump(meta, f, sort_keys=False, default_flow_style=None)


def load_sample(path: str) -> RgbdSample:
    """Read a sample directory."""
    bgr = cv2.imread(os.path.join(path, COLOR_FILE), cv2.IMREAD_COLOR)
    depth = cv2.imread(os.path.join(path, DEPTH_FILE), cv2.IMREAD_UNCHANGED)
    if bgr is None or depth is None:
        raise IOError(f'{path}: cannot read {COLOR_FILE} / {DEPTH_FILE}')
    if depth.dtype != np.uint16 or depth.ndim != 2:
        raise ValueError(f'{path}: {DEPTH_FILE} must be a 16-bit single channel PNG (mm)')
    if depth.shape != bgr.shape[:2]:
        raise ValueError(f'{path}: depth {depth.shape} and color {bgr.shape[:2]} sizes differ')
    with open(os.path.join(path, META_FILE)) as f:
        meta = yaml.safe_load(f) or {}
    cam = meta.get('camera') or {}
    k = cam.get('k') or []
    if len(k) != 9:
        raise ValueError(f'{path}: camera.k must have 9 elements')
    return RgbdSample(
        name=os.path.basename(os.path.normpath(path)), bgr=bgr, depth_mm=depth,
        frame_id=cam.get('frame_id', '') or 'camera_color_optical_frame',
        k=[float(v) for v in k], d=[float(v) for v in cam.get('d') or []],
        distortion_model=cam.get('distortion_model', '') or '',
        source=meta.get('source', '') or '',
        stamp=meta.get('stamp') or {'sec': 0, 'nanosec': 0},
        classes=[str(c) for c in meta.get('classes') or [] if c],
        min_score=float(meta.get('min_score') or 0.0),
        expected={str(k): int(v) for k, v in (meta.get('expected') or {}).items()})


def check_expected(expected: Dict[str, int], class_names: List[str]) -> List[str]:
    """Compare detected class names with the expected counts; return the mismatches."""
    counts: Dict[str, int] = {}
    for c in class_names:
        counts[c] = counts.get(c, 0) + 1
    return [f'{c}: expected {n}, got {counts.get(c, 0)}'
            for c, n in expected.items() if counts.get(c, 0) != n]


def depth_preview(depth_mm: np.ndarray) -> np.ndarray:
    """Return a color-mapped BGR view of a depth image (black = no data)."""
    valid = depth_mm > 0
    vis = np.zeros(depth_mm.shape + (3,), np.uint8)
    if valid.any():
        lo, hi = np.percentile(depth_mm[valid], (2, 98))
        norm = np.clip((depth_mm.astype(np.float32) - lo) / max(hi - lo, 1.0), 0.0, 1.0)
        vis = cv2.applyColorMap((255 * norm).astype(np.uint8), cv2.COLORMAP_TURBO)
        vis[~valid] = 0
    return vis
