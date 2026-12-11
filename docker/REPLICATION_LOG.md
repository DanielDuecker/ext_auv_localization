---
venue: IROS
year: 2019
repo: danielduecker__ext_auv_localization
url: https://github.com/danielduecker/ext_auv_localization
commit: 54f0cce
paper: "Towards an Open-Source Micro Robot Oceanarium: A Low-Cost, Modular, and Mobile Underwater Motion-Capture System"
languages: Python
ros: ROS 1 Melodic
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/sim_tank.py, docker/offline_check.py, docker/shim/
base_image: ros:melodic-ros-base-bionic
gpu_required: "no"
data: synthetic
demo: upstream ekf_node.py fed by simulated AprilTag detections of the 5-tag cube from cameras 1/2/4/6 along a known trajectory; /ekf_position scored against ground truth
run_command: docker build -t osrr/danielduecker__ext_auv_localization:demo . && docker run --rm --runtime=runc osrr/danielduecker__ext_auv_localization:demo
result: partial
result_detail: "synthetic 40 s tank run: 2188 EKF estimates, 3D position RMSE 1.08 cm (max 2.7 cm) with 1 cm tag noise, PASS; simultaneous camera frames make the EKF diverge (RMSE 3-23 m) due to an unlocked callback race; no paper data or real cameras"
fixes: shim ekf.msg -> ext_auv_localization.msg (wrong package name in imports); shim apriltags2_ros.msg -> apriltag_ros.msg (renamed package); pin pyquaternion 0.9.5 and symengine 0.4.0 for Python 2; run nodes with python -u so readiness can be detected
image_size: 1.8 GB
build_minutes: 1
work_minutes: 50
date: "2026-12-11"
---

## Summary

ROS 1 / Python 2 EKF that fuses AprilTag detections from several fixed tank cameras into the pose of a
micro AUV carrying a 5-tag cube. This is the estimator of the IROS 2019 low-cost underwater motion-capture
system. The package builds in a Melodic container with two import shims and no change to upstream files.
There are no data, launch files or calibrations for another tank, so the demo runs the **unmodified upstream
node** on a synthetic tank. Tag detections are generated with the upstream measurement model (`camera.h_cam`)
and the node's own hard-coded camera poses. The EKF tracks a 3D trajectory to 1.08 cm RMSE under 1 cm
measurement noise. I also found a threading race in the node: when the cameras' frames arrive at the same
time, the estimate diverges. The result is `partial` because the paper's experiments (real cameras, real
tank, apriltag detection on images, accuracy against ground truth) could not be reproduced.

## Repository

- Paper identification: the index had no paper. The README title is "Low-Cost Visual Loclaization [sic] for
  Micro Underwater Robots", the owner is Daniel Duecker, and the code comments are signed "kevin". A web search
  found the matching IROS 2019 paper (pp. 8048-8053): Duecker, Eusemann, Kreuzer, "Towards an Open-Source
  Micro Robot Oceanarium: A Low-Cost, Modular, and Mobile Underwater Motion-Capture System". It is an
  open-source motion-capture system for small tanks built on fiducial markers. The topic, authors and venue all
  match, but the repository itself does not cite the paper.
- Git remote `https://github.com/danielduecker/ext_auv_localization`, single commit `54f0cce` ("Create README.md").
- Contents: catkin package `ext_auv_localization` (2 msgs), `src/ekf_node.py`, `src/camera_model.py`
  (measurement model plus symbolic Jacobian), `src/ekf_model.py` (EKF), and `src/get_camera_pos_ori.py`
  (camera calibration helper). Python 2 (`print` statements, mixed tab/space indentation). No tests, launch
  files or data.

## Steps

1. Read the code. The nodes import `from ekf.msg import callback_data`, but the package is
   `ext_auv_localization`, and `from apriltags2_ros.msg import AprilTagDetectionArray`, which was renamed
   `apriltag_ros` with the same message definitions. Both are handled by alias packages in `docker/shim` on
   `PYTHONPATH`. `symengine` is imported but unused.
2. Wrote the `Dockerfile` (`ros:melodic-ros-base-bionic`, apt `ros-melodic-apriltag-ros`, `tf`, `python-sympy`;
   pip `pyquaternion==0.9.5`, and `symengine==0.4.0`, for which a cp27 wheel exists, with a stub as fallback).
   `catkin_make` succeeds and the build takes about 1 min.
3. Wrote `docker/sim_tank.py`. The cube moves on a 20 s lap (x 1.1-2.9 m, y 0.7-1.3 m, z 0.7-0.9 m, yaw 0).
   For cameras 1/2/4/6 (the ones `ekf_node.py` subscribes to) it computes the tag positions with the upstream
   `camera.h_cam`, inverts the node's `x_scale`/`z_scale` corrections and adds 1 cm Gaussian noise. A tag is
   published only if it faces the camera and lies inside a 90 deg field of view. The script compares
   `/ekf_position` against ground truth at the message stamp.
4. First run hung: the readiness check waited for `Done!` from `ekf_node.py`, but stdout was buffered. Fixed
   with `python -u`.
5. `sim_tank` could not create a camera object without the slow Jacobian step, because `camera` is an
   old-style Python 2 class (`AttributeError: class camera has no attribute '__new__'`). Fixed by subclassing it.
6. First full run: FAIL. The estimate tracked to 2-4 cm most of the time but blew up whenever the cube was near
   cameras 1/2 (`t=15.0s ... mean |err|=41.79 m`, 3D RMSE 22.9 m, max 300 m).
7. Diagnosis. I wrote `docker/offline_check.py`, which drives the upstream `camera.callcam()` and
   `EkfLocalization` directly with deterministic, sequential calls and the same measurements. Upstream
   Jacobian: 3D RMSE 0.0108 m. Finite-difference Jacobian of `h_cam`: 0.0108 m. So the filter math is fine.
   The upstream Jacobian does use the old "boat" tag offsets instead of the cube offsets in `h_cam`, but this
   only affects the angle columns and does not matter here. The live failure comes from rospy running each
   subscriber in its own thread: four camera messages with the same stamp lead to concurrent `callcam()` calls
   (predict, linearise, update) on the shared, unlocked EKF state.
8. Added `_stagger` to the simulator (default true: the four cameras fire at evenly spaced phases, like
   unsynchronised real cameras). Staggered: PASS, 1.07 cm RMSE, the same as offline. `_stagger:=false`: FAIL,
   3.2 m RMSE (max 62 m). The size of the blow-up varies with scheduling.

## Result

```
[demo] ekf_node ready (6 cameras initialised)
[demo] t=  5.1s gt=(2.900 0.986 0.852) last-20 mean |err|=0.0084 m  estimates=280
[demo] t= 15.1s gt=(1.100 0.990 0.747) last-20 mean |err|=0.0103 m  estimates=828
[demo] t= 35.0s gt=(1.100 0.999 0.746) last-20 mean |err|=0.0084 m  estimates=1916
[demo] tag detections published: 4736, EKF estimates: 2188 (1915 after 5s warm-up)
[demo] position RMSE x=0.0053 y=0.0067 z=0.0066  3D=0.0108 m  max 3D err=0.0273 m (noise 0.010 m/axis)
[demo] RESULT: PASS (3D RMSE 0.0108 m, tolerance 0.050 m)

[offline] jacobian=upstream  steps=2100  3D RMSE=0.0108 m  median=0.0096 m  max=0.0274 m  frac>0.1m=0.000
[offline] jacobian=numeric   steps=2100  3D RMSE=0.0108 m  median=0.0095 m  max=0.0279 m  frac>0.1m=0.000

# _stagger:=false (simultaneous frames)
[demo] position RMSE x=1.5298 y=2.3744 z=1.5597  3D=3.2266 m  max 3D err=62.2206 m (noise 0.010 m/axis)
[demo] RESULT: FAIL (3D RMSE 3.2266 m, tolerance 0.050 m)
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/danielduecker__ext_auv_localization.git
cd danielduecker__ext_auv_localization
docker build --progress=plain -t osrr/danielduecker__ext_auv_localization:demo .
docker run --rm osrr/danielduecker__ext_auv_localization:demo                     # ~60 s, ends with [demo] RESULT
docker run --rm osrr/danielduecker__ext_auv_localization:demo \
    /catkin_ws/src/ext_auv_localization/docker/run_demo.sh _stagger:=false _duration:=40   # exposes the race
docker run --rm osrr/danielduecker__ext_auv_localization:demo bash -c \
    'source devel/setup.bash && python src/ext_auv_localization/docker/offline_check.py 40 0.01'
```

(On hosts whose default Docker runtime is nvidia, add `--runtime=runc`; no GPU is needed.)

## Limitations / notes

- Synthetic data only: no image-based AprilTag detection, no real cameras or tank, and no comparison with the
  paper's experiments or accuracy numbers. The measurement generator uses the same `h_cam` model the EKF uses,
  so this checks the estimator plumbing and its consistency, not how well the model matches reality.
- Yaw is held at 0 in the trajectory. The node forces roll/pitch/yaw to 0 before each update
  (`set_xhat345_to_zero`), and `h_cam` ignores roll/pitch, so the method is effectively position-only.
- Upstream issues found: unlocked concurrent subscriber callbacks share the EKF (divergence when frames
  coincide; a `threading.Lock` around `callcam` would fix it); `compute_jacobian` uses the "boat" tag offsets
  while `h_cam` uses the cube offsets; wrong `ekf.msg` package name; dependency on the renamed `apriltags2_ros`;
  camera poses hard-coded for the authors' tank.
- CPU only; GPU not used.
