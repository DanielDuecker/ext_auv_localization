#!/usr/bin/env python
"""Offline (no roscore) diagnostic of the upstream EKF on the synthetic tank of sim_tank.py.

Drives upstream camera.callcam() + EkfLocalization directly (publishers mocked) with the same
synthetic detections, deterministic time stepping, and two measurement Jacobians:
  upstream  - camera.compute_jacobian() as shipped (symbolic, hard-coded "boat" tag offsets)
  numeric   - finite-difference Jacobian of camera.h_cam() (the measurement model actually used)
Prints 3D position RMSE / max error for each. Usage: python offline_check.py [seconds] [noise]
"""
from __future__ import print_function

import math
import os
import sys

import numpy as np
import rospy

sys.path.insert(0, os.environ.get('EXT_AUV_SRC', '/catkin_ws/src/ext_auv_localization/src'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_model  # noqa: E402
import ekf_model  # noqa: E402
import sim_tank  # noqa: E402
from apriltag_ros.msg import AprilTagDetection, AprilTagDetectionArray  # noqa: E402


class _Null(object):
    def publish(self, *a, **k):
        pass

    def sendTransform(self, *a, **k):
        pass


def numeric_jac(cam):
    def f(x0, x1, x2, x3, x4, x5):
        x = np.array([x0, x1, x2, x3, x4, x5], dtype=float).reshape(6, 1)
        h0 = cam.h_cam(x.copy()).reshape(15)
        J = np.zeros((15, 6))
        for i in range(6):
            dx = np.zeros((6, 1))
            dx[i] = 1e-6
            J[:, i] = (cam.h_cam(x + dx).reshape(15) - h0) / 1e-6
        return J
    return f


def run(mode, seconds, noise, rate=15.0):
    R = np.diag([0.1 ** 2, 0.1 ** 2, 0.5 ** 2] * 5)
    cams = []
    for (cid, tx, ty, tz, a, b, g, zs) in sim_tank.CAMS:
        c = camera_model.camera(cid, tx, ty, tz, a, b, g, R, z_scale=zs, x_scale=sim_tank.SCALE_X)
        if mode == 'numeric':
            c._H_jac_func = numeric_jac(c)
        cams.append((c, (cid, tx, ty, tz, a, b, g, zs)))
    Q = np.diag([0.3 ** 2] * 3 + [0.1 ** 2] * 3)
    ekf = ekf_model.EkfLocalization(np.array([2.0, 0.8, 0.8, 0, 0, 0]).reshape(6, 1),
                                    np.diag([1000.0] * 3 + [0.5] * 3), Q, _Null(), _Null())
    ekf._pub = _Null()
    sim = sim_tank.Sim.__new__(sim_tank.Sim)
    rng = np.random.RandomState(0)
    errs = []
    for k in range(int(seconds * rate)):
        t = k / rate
        gt = sim_tank.ground_truth(t)
        for c, params in cams:
            h = c.h_cam(gt.reshape(6, 1)).reshape(15)
            arr = AprilTagDetectionArray()
            arr.header.stamp = rospy.Time.from_sec(1000 + t)
            for j in range(5):
                if not sim.visible(params, gt, j):
                    continue
                d = AprilTagDetection()
                d.id = (sim_tank.TAG_IDS[j],)  # tuple, as after ROS deserialisation
                n = rng.normal(0, noise, 3)
                d.pose.pose.pose.position.x = (h[3 * j] + n[0]) / sim_tank.SCALE_X
                d.pose.pose.pose.position.y = h[3 * j + 1] + n[1]
                d.pose.pose.pose.position.z = (h[3 * j + 2] + n[2]) / params[7]
                arr.detections.append(d)
            c.callcam(ekf, _Null(), 1, arr)
            if t >= 5.0:
                errs.append(np.linalg.norm(ekf.get_x_hat()[:3, 0] - gt[:3]))
    e = np.array(errs)
    print('[offline] jacobian=%-8s  steps=%d  3D RMSE=%.4f m  median=%.4f m  max=%.4f m  frac>0.1m=%.3f'
          % (mode, len(e), np.sqrt(np.mean(e ** 2)), np.median(e), e.max(), np.mean(e > 0.1)))
    return np.sqrt(np.mean(e ** 2))


if __name__ == '__main__':
    secs = float(sys.argv[1]) if len(sys.argv) > 1 else 40.0
    noise = float(sys.argv[2]) if len(sys.argv) > 2 else 0.01
    run('upstream', secs, noise)
    run('numeric', secs, noise)
