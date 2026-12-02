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

r"""
Run the detector on the RGB-D samples of a folder and save the results.

The detector node runs in this process (no service, no camera, no TF): each
sample becomes one ``~/detect`` request, with the 3D outputs in the camera
frame. For each sample ``<output>/<sample>/`` gets:

    annotated.png   detections drawn on the color image
    depth.png       color-mapped depth, to check the alignment
    result.yaml     request, objects (class, score, color, 3D box), check

and ``<output>/summary.yaml`` lists all samples. A sample with ``expected``
counts in its ``sample.yaml`` is PASS or FAIL; the exit code is 1 when a
sample fails or gives an error.

Examples::

    ros2 run yolo_rgbd_detector detect_folder
    ros2 run yolo_rgbd_detector detect_folder --data ~/.ros/yolo_rgbd_samples \
        --model yoloe-11s-seg.pt --classes cup bowl
"""

import argparse
from datetime import datetime
import os
import sys
import time
from typing import List, Optional

from ament_index_python.packages import get_package_share_directory, PackageNotFoundError
import cv2
from cv_bridge import CvBridge
from object_detection_msgs.srv import DetectObjects
import rclpy
from rclpy.parameter import Parameter
from sensor_msgs.msg import CameraInfo
import yaml

from yolo_rgbd_detector.rgbd_sample import (
    check_expected,
    depth_preview,
    find_samples,
    load_sample,
    RgbdSample,
)

ROS_HOME = os.environ.get('ROS_HOME', os.path.expanduser('~/.ros'))
DEFAULT_OUTPUT = os.path.join(ROS_HOME, 'yolo_rgbd_detection_test')


def _share(*parts) -> str:
    try:
        return os.path.join(get_package_share_directory('yolo_rgbd_detector'), *parts)
    except PackageNotFoundError:
        return ''


def build_parser() -> argparse.ArgumentParser:
    """Command line arguments."""
    p = argparse.ArgumentParser(prog='ros2 run yolo_rgbd_detector detect_folder',
                                description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--data', default=_share('test', 'data'),
                   help='folder of samples, or one sample (default: %(default)s)')
    p.add_argument('--output', default=DEFAULT_OUTPUT, help='default: %(default)s')
    p.add_argument('--params-file', default=_share('config', 'params.yaml'),
                   help='detector parameters (default: %(default)s)')
    p.add_argument('--model', default='', help='override the model parameter')
    p.add_argument('--vocabulary', default='', choices=['', 'auto', 'open', 'closed'])
    p.add_argument('--device', default='', help='override the device parameter')
    p.add_argument('--classes', nargs='*', default=None,
                   help="override the samples' classes")
    p.add_argument('--min-score', type=float, default=None,
                   help="override the samples' min_score")
    return p


def make_request(s: RgbdSample, bridge: CvBridge, classes, min_score) -> DetectObjects.Request:
    """Build the service request of one sample."""
    color = bridge.cv2_to_imgmsg(s.bgr, encoding='bgr8')
    depth = bridge.cv2_to_imgmsg(s.depth_mm, encoding='16UC1')
    for msg in (color, depth):
        msg.header.frame_id = s.frame_id
        msg.header.stamp.sec = int(s.stamp.get('sec', 0))
        msg.header.stamp.nanosec = int(s.stamp.get('nanosec', 0))
    h, w = s.bgr.shape[:2]
    info = CameraInfo(header=color.header, height=h, width=w, k=s.k, d=s.d,
                      distortion_model=s.distortion_model)
    return DetectObjects.Request(
        color_images=[color], depth_images=[depth], camera_infos=[info], target_frame='',
        classes=list(s.classes if classes is None else classes),
        min_score=float(s.min_score if min_score is None else min_score))


def _vec(v) -> List[float]:
    return [round(float(v.x), 4), round(float(v.y), 4), round(float(v.z), 4)]


def objects_to_yaml(res) -> list:
    """Return the objects of a response as plain data."""
    out = []
    for o in res.objects:
        b = o.detection_2d.bbox
        d = {'id': o.id, 'class': o.class_name, 'score': round(float(o.score), 3),
             'color': o.color, 'has_3d': bool(o.has_3d),
             'box_2d': {'center': [round(b.center.position.x, 1), round(b.center.position.y, 1)],
                        'size': [round(b.size_x, 1), round(b.size_y, 1)]}}
        if o.has_3d:
            bb = o.detection_3d.bbox
            d['box_3d'] = {'center': _vec(bb.center.position), 'size': _vec(bb.size)}
            d['surface_centroid'] = _vec(o.surface_centroid)
            d['num_points'] = int(o.num_points)
        out.append(d)
    return out


def run_sample(node, bridge, path, out_root, classes, min_score) -> dict:
    """Detect on one sample and write its outputs; return its summary entry."""
    entry = {'sample': path}
    try:
        s = load_sample(path)
    except (IOError, ValueError) as err:
        return dict(entry, status='ERROR', message=str(err))
    req = make_request(s, bridge, classes, min_score)
    out = os.path.join(out_root, s.name)
    os.makedirs(out, exist_ok=True)
    cv2.imwrite(os.path.join(out, 'depth.png'), depth_preview(s.depth_mm))

    node.last_debug_images = []
    t0 = time.monotonic()
    res = node._srv_detect(req, DetectObjects.Response())
    dt = time.monotonic() - t0
    if node.last_debug_images:
        cv2.imwrite(os.path.join(out, 'annotated.png'), node.last_debug_images[0])

    names = [o.class_name for o in res.objects]
    if not res.success:
        status, mismatches = 'ERROR', []
    elif s.expected:
        mismatches = check_expected(s.expected, names)
        status = 'FAIL' if mismatches else 'PASS'
    else:
        status, mismatches = 'DONE', []
    result = {
        'sample': path, 'status': status, 'message': res.message,
        'time_s': round(dt, 3),
        'request': {'classes': list(req.classes), 'min_score': float(req.min_score),
                    'frame': s.frame_id},
        'expected': s.expected, 'mismatches': mismatches,
        'objects': objects_to_yaml(res),
    }
    with open(os.path.join(out, 'result.yaml'), 'w') as f:
        yaml.safe_dump(result, f, sort_keys=False, default_flow_style=None)
    return dict(entry, name=s.name, status=status, message=res.message,
                time_s=round(dt, 3), objects=sorted(names), mismatches=mismatches)


def _overrides(args) -> List[Parameter]:
    p = [Parameter('publish_debug', Parameter.Type.BOOL, True)]
    if args.model:
        p.append(Parameter('model', Parameter.Type.STRING, args.model))
    if args.vocabulary:
        p.append(Parameter('vocabulary', Parameter.Type.STRING, args.vocabulary))
    if args.device:
        p.append(Parameter('device', Parameter.Type.STRING, args.device))
    return p


def run(argv: Optional[List[str]] = None) -> int:
    """Run on all samples; return the exit code."""
    argv = argv if argv is not None else sys.argv
    args = build_parser().parse_args(rclpy.utilities.remove_ros_args(argv)[1:])
    samples = find_samples(os.path.expanduser(args.data)) if args.data else []
    if not samples:
        print(f"No samples (color.png + depth.png + sample.yaml) in '{args.data}'")
        return 1
    out_root = os.path.expanduser(args.output)
    os.makedirs(out_root, exist_ok=True)

    from yolo_rgbd_detector.detector_node import YoloRgbdDetector  # imports Ultralytics
    cli = ['--ros-args', '--params-file', args.params_file] if args.params_file else []
    context = rclpy.Context()
    rclpy.init(args=argv, context=context)
    node = None
    try:
        node = YoloRgbdDetector(context=context, cli_args=cli,
                                parameter_overrides=_overrides(args))
        bridge = CvBridge()
        entries = []
        for path in samples:
            e = run_sample(node, bridge, path, out_root, args.classes, args.min_score)
            entries.append(e)
            extra = '; '.join(e.get('mismatches') or [])
            print(f"{e['status']:5s} {e.get('name', path)}: {e.get('message', '')}"
                  + (f' [{extra}]' if extra else ''))
        summary = {
            'date': datetime.now().isoformat(timespec='seconds'),
            'model': node.get_parameter('model').value,
            'params_file': args.params_file, 'data': args.data,
            'counts': {k: sum(e['status'] == k for e in entries)
                       for k in ('PASS', 'FAIL', 'ERROR', 'DONE')},
            'samples': entries,
        }
        with open(os.path.join(out_root, 'summary.yaml'), 'w') as f:
            yaml.safe_dump(summary, f, sort_keys=False, default_flow_style=None)
        print(f"{summary['counts']} -> {out_root}")
        return 1 if summary['counts']['FAIL'] or summary['counts']['ERROR'] else 0
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.shutdown(context=context)


def main(argv=None) -> None:
    """Entry point."""
    sys.exit(run(argv))


if __name__ == '__main__':
    main()
