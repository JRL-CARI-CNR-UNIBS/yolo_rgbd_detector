^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
Changelog for package yolo_rgbd_detector
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Unreleased
----------
* Open-vocabulary models (YOLO-World, YOLOE): the request ``classes`` are text
  prompts. New ``vocabulary`` parameter (``auto``, ``open``, ``closed``).
* ``save_rgbd``: record RGB-D frames from a camera as test samples.
* ``detect_folder``: run the detector on a folder of samples, results in
  ``~/.ros/yolo_rgbd_detection_test``; ``test/test_detect_folder.py`` runs it on
  ``test/data``.
* Debug image colors from the class name (stable with open vocabularies).
* Fix: request errors crashed the service on ROS distributions without
  ``Logger.warn`` (now ``warning``).

0.1.0 (2026-11-17)
------------------
* First release.
* ``~/detect`` service (``object_detection_msgs/DetectObjects``) based on
  Ultralytics YOLO, no continuous camera subscription.
* Three input modes per view: color + aligned depth + camera_info, organized
  RGB point cloud, color + camera_info + any point cloud.
* Multiple views per call, each with its own TF, with optional merging of the
  same object seen from different views.
* Oriented 3D boxes in ``target_frame`` computed from mask points, with
  occluder removal and depth band filtering.
* Dominant color name and mean RGB for each object.
* ``detect_once`` command-line client, launch file and parameter file.
* Documentation: ``docs/API.md`` and ``docs/TUTORIAL.md``.
