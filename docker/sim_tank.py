#!/usr/bin/env python
"""Synthetic tank for the ext_auv_localization EKF (replication demo, not upstream).

Publishes apriltag_ros/AprilTagDetectionArray on /tag_detections{1,2,4,6} as the four
cameras configured in upstream src/ekf_node.py would see the 5-tag cube (ids 45..49)
moving along a known trajectory, then compares /ekf_position against ground truth.

Measurements are generated with the upstream camera model itself (camera.h_cam, the
paper's measurement function) using the exact camera poses / scale factors of
ekf_node.py, inverting the node's x_scale / z_scale corrections, plus Gaussian noise.
A tag is reported only if it faces the camera and lies inside a 90 deg field of view.
By default (_stagger:=true) the four cameras fire at evenly spaced phases; with _stagger:=false
all four publish at the same instant, which exposes a race in upstream ekf_node.py (rospy runs
each subscriber callback in its own thread and callcam() mutates the shared EKF without a lock).

Prints per-axis RMSE and `[demo] RESULT: PASS|FAIL`.
"""
from __future__ import print_function

import math
import os
import sys

import numpy as np
import rospy
from apriltag_ros.msg import AprilTagDetection, AprilTagDetectionArray
from geometry_msgs.msg import PoseWithCovarianceStamped

sys.path.insert(0, os.environ.get('EXT_AUV_SRC', '/catkin_ws/src/ext_auv_localization/src'))
import camera_model  # noqa: E402  (upstream module)

SCALE_X = 1 + 0.04 / 1.2
# (cam_id, t_x, t_y, t_z, a, b, g, z_scale) -- copied from upstream ekf_node.py (cams subscribed there)
CAMS = [
    (1, 0.21, 1.51 - 0.025, 0.82, 0, -0.09, 0, 1 / 1.09),
    (2, 0.20, 0.555 - 0.05, 0.81, 0, -0.08, -0.042, 1 / 1.085),
    (4, 3.985, 0.515, 0.805, 0, -0.044, math.pi - 0.065, 1 / 1.1),
    (6, 3.985, 1.51, 0.81, 0, -0.11, math.pi + 0.015, 1 / 1.09),
]
# tag offsets in the cube frame ("new offsets" in camera_model.h_cam), ids 45..49
OFFSETS = np.array([[0.075, 0, 0], [0, -0.075, 0], [-0.075, 0, 0], [0, 0, -0.075], [0, 0.085, 0]])
TAG_IDS = [45, 46, 47, 48, 49]


class _Cam(camera_model.camera):  # upstream camera is an old-style py2 class: skip its __init__
    def __init__(self):
        pass


def make_cam(cid, tx, ty, tz, a, b, g, zs):
    # build an upstream camera object without the slow symbolic Jacobian (only h_cam is needed)
    c = _Cam()
    c._cam_id, c._t_x, c._t_y, c._t_z, c._a, c._b, c._g = cid, tx, ty, tz, a, b, g
    c._z_scale, c._x_scale = zs, SCALE_X
    return c


def ground_truth(t):
    w = 2 * math.pi / 20.0  # 20 s lap
    return np.array([2.0 + 0.9 * math.sin(w * t),
                     1.0 + 0.30 * math.sin(2 * w * t),
                     0.80 + 0.10 * math.sin(w * t + 1.0),
                     0.0, 0.0, 0.0])


class Sim(object):
    def __init__(self):
        self.rate = rospy.get_param('~rate', 15.0)
        self.duration = rospy.get_param('~duration', 40.0)
        self.warmup = rospy.get_param('~warmup', 5.0)
        self.noise = rospy.get_param('~noise', 0.01)
        self.tol = rospy.get_param('~rmse_tol', 0.05)
        self.stagger = rospy.get_param('~stagger', True)
        self.rng = np.random.RandomState(0)
        self.cams = [(make_cam(*c), c) for c in CAMS]
        self.pubs = {c[0]: rospy.Publisher('/tag_detections%d' % c[0], AprilTagDetectionArray, queue_size=1)
                     for c in CAMS}
        self.errors = []
        self.n_est = 0
        self.n_tags = 0
        self.t0 = None
        rospy.Subscriber('/ekf_position', PoseWithCovarianceStamped, self.on_est, queue_size=100)

    def visible(self, cam, gt, k):
        _, tx, ty, tz, a, b, g, _ = cam
        tag_w = gt[:3] + OFFSETS[k]  # yaw = 0 in this trajectory
        to_cam = np.array([tx, ty, tz]) - tag_w
        if np.dot(OFFSETS[k], to_cam) <= 0:      # tag faces away
            return False
        view = np.array([math.cos(g), math.sin(g), 0.0])  # optical axis (yaw only)
        cosang = np.dot(view, -to_cam) / np.linalg.norm(to_cam)
        return cosang > math.cos(math.radians(45))

    def step(self, t, stamp):
        gap = 1.0 / (self.rate * len(self.cams))
        for c, params in self.cams:
            if self.stagger:  # cameras fire at different phases (no concurrent EKF callbacks)
                stamp = rospy.Time.now()
                t = stamp.to_sec() - self.t0
            gt = ground_truth(t)
            h = c.h_cam(gt.reshape(6, 1)).reshape(15)
            arr = AprilTagDetectionArray()
            arr.header.stamp = stamp
            arr.header.frame_id = 'camera%d' % params[0]
            for k in range(5):
                if not self.visible(params, gt, k):
                    continue
                d = AprilTagDetection()
                d.id = [TAG_IDS[k]]
                d.size = [0.06]
                n = self.rng.normal(0, self.noise, 3)
                d.pose.header = arr.header
                d.pose.pose.pose.position.x = (h[3 * k] + n[0]) / SCALE_X
                d.pose.pose.pose.position.y = h[3 * k + 1] + n[1]
                d.pose.pose.pose.position.z = (h[3 * k + 2] + n[2]) / params[7]
                d.pose.pose.pose.orientation.w = 1.0
                arr.detections.append(d)
                self.n_tags += 1
            self.pubs[params[0]].publish(arr)
            if self.stagger:
                rospy.sleep(gap)

    def on_est(self, msg):
        if self.t0 is None:
            return
        t = msg.header.stamp.to_sec() - self.t0
        self.n_est += 1
        if t < self.warmup:
            return
        gt = ground_truth(t)
        p = msg.pose.pose.position
        self.errors.append([p.x - gt[0], p.y - gt[1], p.z - gt[2]])

    def run(self):
        rospy.sleep(2.0)  # let the EKF node connect
        r = rospy.Rate(self.rate)
        self.t0 = rospy.Time.now().to_sec()
        last_print = -1
        while not rospy.is_shutdown():
            now = rospy.Time.now()
            t = now.to_sec() - self.t0
            if t > self.duration:
                break
            self.step(t, now)
            if int(t) % 5 == 0 and int(t) != last_print and self.errors:
                last_print = int(t)
                e = np.array(self.errors[-20:])
                print('[demo] t=%5.1fs gt=(%.3f %.3f %.3f) last-20 mean |err|=%.4f m  estimates=%d'
                      % ((t,) + tuple(ground_truth(t)[:3]) + (np.mean(np.linalg.norm(e, axis=1)), self.n_est)))
                sys.stdout.flush()
            r.sleep()
        rospy.sleep(1.0)
        e = np.array(self.errors)
        if len(e) == 0:
            print('[demo] no /ekf_position estimates received')
            print('[demo] RESULT: FAIL')
            return 1
        rmse = np.sqrt(np.mean(e ** 2, axis=0))
        rmse3 = np.sqrt(np.mean(np.sum(e ** 2, axis=1)))
        print('[demo] tag detections published: %d, EKF estimates: %d (%d after %.0fs warm-up)'
              % (self.n_tags, self.n_est, len(e), self.warmup))
        print('[demo] position RMSE x=%.4f y=%.4f z=%.4f  3D=%.4f m  max 3D err=%.4f m (noise %.3f m/axis)'
              % (rmse[0], rmse[1], rmse[2], rmse3, np.max(np.linalg.norm(e, axis=1)), self.noise))
        ok = rmse3 < self.tol and len(e) > 100
        print('[demo] RESULT: %s (3D RMSE %.4f m, tolerance %.3f m)' % ('PASS' if ok else 'FAIL', rmse3, self.tol))
        return 0 if ok else 1


if __name__ == '__main__':
    rospy.init_node('sim_tank')
    sys.exit(Sim().run())
