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
Save RGB-D frames from a camera as test samples (see ``rgbd_sample.py``).

Examples::

    # one frame from the wrist RealSense of the cell
    ros2 run yolo_rgbd_detector save_rgbd --camera wrist --name cups_on_table \
        --classes cup bowl --expected cup=2 bowl=1

    # 5 frames, one every 2 s (names <name>_000, <name>_001, ...)
    ros2 run yolo_rgbd_detector save_rgbd --camera wrist --name tray --count 5 --period 2

    # ENTER saves a frame, q + ENTER quits
    ros2 run yolo_rgbd_detector save_rgbd --camera wrist --name scene --interactive

Topics (RealSense layout, ``<camera>`` = ``--camera``):
``/<camera>/color/image_raw``, ``/<camera>/aligned_depth_to_color/image_raw``,
``/<camera>/color/camera_info``. The depth must be aligned to color
(RealSense: ``align_depth.enable:=true``).
"""

import argparse
from datetime import datetime
import os
import sys
import time

from cv_bridge import CvBridge
import rclpy
from rclpy.node import Node

from yolo_rgbd_detector.detect_once import grab_frame
from yolo_rgbd_detector.rgbd_sample import depth_to_mm, RgbdSample, save_sample

DEFAULT_OUTPUT = os.path.join(os.environ.get('ROS_HOME', os.path.expanduser('~/.ros')),
                              'yolo_rgbd_samples')


def parse_expected(items):
    """Parse ``class=count`` items."""
    out = {}
    for it in items:
        name, sep, count = it.rpartition('=')
        if not sep or not name:
            raise argparse.ArgumentTypeError(f"--expected wants class=count, got '{it}'")
        out[name] = int(count)
    return out


def build_parser() -> argparse.ArgumentParser:
    """Command line arguments."""
    p = argparse.ArgumentParser(prog='ros2 run yolo_rgbd_detector save_rgbd',
                                description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--camera', default='camera', help='camera namespace (cell: wrist)')
    p.add_argument('--output-dir', default=DEFAULT_OUTPUT,
                   help='where the sample directories are written (default: %(default)s)')
    p.add_argument('--name', default='', help='sample name (default: date and time)')
    p.add_argument('--classes', nargs='*', default=[], help='classes stored in sample.yaml')
    p.add_argument('--expected', nargs='*', default=[], metavar='CLASS=N',
                   help='expected counts stored in sample.yaml (e.g. cup=2)')
    p.add_argument('--min-score', type=float, default=0.0)
    p.add_argument('--count', type=int, default=1, help='number of frames')
    p.add_argument('--period', type=float, default=1.0, help='[s] between frames')
    p.add_argument('--interactive', action='store_true',
                   help='save a frame at each ENTER, q + ENTER to quit')
    p.add_argument('--timeout', type=float, default=10.0)
    return p


def main(argv=None) -> None:
    """Entry point."""
    argv = argv if argv is not None else sys.argv
    args = build_parser().parse_args(rclpy.utilities.remove_ros_args(argv)[1:])
    expected = parse_expected(args.expected)
    base = args.name or datetime.now().strftime('%Y%m%d_%H%M%S')
    rclpy.init(args=argv)
    node = Node('save_rgbd')
    bridge = CvBridge()
    code = 0
    try:
        i = 0
        while True:
            if args.interactive:
                if input(f'[{i}] ENTER = save, q = quit: ').strip().lower() == 'q':
                    break
            elif i >= args.count:
                break
            elif i > 0:
                time.sleep(args.period)
            frame = grab_frame(node, args.camera, args.timeout)
            if frame is None:
                print(f'No synchronized images from /{args.camera} within {args.timeout} s '
                      '(is align_depth enabled?)')
                code = 1
                break
            color, depth, info = frame
            raw = bridge.imgmsg_to_cv2(depth, desired_encoding='passthrough')
            single = args.count == 1 and not args.interactive
            name = base if single else f'{base}_{i:03d}'
            path = os.path.join(os.path.expanduser(args.output_dir), name)
            save_sample(path, RgbdSample(
                name=name, bgr=bridge.imgmsg_to_cv2(color, desired_encoding='bgr8'),
                depth_mm=depth_to_mm(raw, depth.encoding), frame_id=color.header.frame_id,
                k=list(info.k), d=list(info.d), distortion_model=info.distortion_model,
                source=f'/{args.camera}',
                stamp={'sec': color.header.stamp.sec, 'nanosec': color.header.stamp.nanosec},
                classes=args.classes, min_score=args.min_score, expected=expected))
            print(f'Saved {path}')
            i += 1
    except (KeyboardInterrupt, EOFError):
        pass
    except ValueError as err:
        print(f'Error: {err}')
        code = 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
