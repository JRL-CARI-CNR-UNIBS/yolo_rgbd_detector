# RGB-D test samples

One directory per frame: `color.png` (BGR), `depth.png` (16-bit, mm, aligned
to color), `sample.yaml` (camera intrinsics, `classes`, `expected` counts).
See `yolo_rgbd_detector/rgbd_sample.py` for the format.

Record them with `save_rgbd` (see the README, *Test on recorded frames*),
copy the directories here, then `colcon build` (they are installed in
`share/yolo_rgbd_detector/test/data`) and run:

```bash
ros2 run yolo_rgbd_detector detect_folder
```

Results: `~/.ros/yolo_rgbd_detection_test/`.
