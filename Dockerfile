# ext_auv_localization -- multi-camera AprilTag EKF of the IROS 2019 "Micro Robot Oceanarium"
# low-cost underwater motion-capture system (Duecker, Eusemann, Kreuzer). ROS 1 Melodic, Python 2.
#
# Build:   docker build --progress=plain -t osrr/danielduecker__ext_auv_localization:demo .
#
# Demo (headless, ~60 s, CPU only): roscore + upstream src/ekf_node.py fed by docker/sim_tank.py, which
# renders AprilTag detections of the 5-tag cube for cameras 1/2/4/6 (poses from ekf_node.py) along a known
# trajectory and scores /ekf_position against ground truth; ends with "[demo] RESULT: PASS|FAIL".
#          docker run --rm --runtime=runc --name osrr_extauv osrr/danielduecker__ext_auv_localization:demo
#          docker run --rm --runtime=runc osrr/danielduecker__ext_auv_localization:demo \
#              /catkin_ws/src/ext_auv_localization/docker/run_demo.sh _duration:=60 _noise:=0.02
#          # simultaneous camera frames -> exposes the upstream callback race (EKF diverges, FAIL):
#          docker run --rm --runtime=runc osrr/danielduecker__ext_auv_localization:demo \
#              /catkin_ws/src/ext_auv_localization/docker/run_demo.sh _stagger:=false
#          # offline (no roscore) check: upstream vs finite-difference Jacobian, deterministic stepping
#          docker run --rm --runtime=runc osrr/danielduecker__ext_auv_localization:demo bash -c \
#              'source devel/setup.bash && python src/ext_auv_localization/docker/offline_check.py 40 0.01'
#
# Real use (cameras + apriltag_ros publishing /tag_detections{1,2,4,6}):
#          docker run --rm -it --net=host osrr/danielduecker__ext_auv_localization:demo \
#              bash -c 'source /catkin_ws/devel/setup.bash && python /catkin_ws/src/ext_auv_localization/src/ekf_node.py'
#
# Notes: upstream imports `ekf.msg` and `apriltags2_ros.msg`; docker/shim provides both as aliases of
# ext_auv_localization.msg and apriltag_ros.msg (PYTHONPATH set in run_demo.sh / ENV below).
FROM ros:melodic-ros-base-bionic

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
        python-pip python-numpy python-sympy python-catkin-tools \
        ros-melodic-tf ros-melodic-tf2-ros ros-melodic-apriltag-ros ros-melodic-geometry-msgs \
    && rm -rf /var/lib/apt/lists/*
# pyquaternion: last Python-2 compatible release; symengine is imported but unused -> stub if no py2 wheel
RUN pip install --no-cache-dir pyquaternion==0.9.5 \
    && (pip install --no-cache-dir symengine==0.4.0 || \
        (mkdir -p /opt/stubs && echo '# stub: symengine imported but unused by ext_auv_localization' > /opt/stubs/symengine.py))
ENV PYTHONPATH=/opt/stubs

COPY . /catkin_ws/src/ext_auv_localization
RUN . /opt/ros/melodic/setup.sh && cd /catkin_ws && catkin_make
ENV PYTHONPATH=/catkin_ws/src/ext_auv_localization/docker/shim:/opt/stubs
ENV ROS_DOMAIN_ID=97
WORKDIR /catkin_ws
CMD ["/catkin_ws/src/ext_auv_localization/docker/run_demo.sh"]
