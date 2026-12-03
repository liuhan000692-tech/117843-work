#!/bin/bash

# 杀死残留节点（极速版）
rosnode kill -a
sleep 0.5

# 极速一键启动（统一工作空间：demo）
gnome-terminal --window -e 'bash -c "roscore; exec bash"' \
--tab -e 'bash -c "sleep 2; source ~/117843/devel/setup.bash; roslaunch abot_bringup robot_with_imu.launch; exec bash"' \
--tab -e 'bash -c "sleep 4; source ~/117843/devel/setup.bash; roslaunch robot_slam gmapping.launch; exec bash"' \
--tab -e 'bash -c "sleep 5; source ~/117843/devel/setup.bash; roslaunch robot_slam view_nav.launch; exec bash"' \
--tab -e 'bash -c "sleep 6; source ~/117843/devel/setup.bash; roslaunch track_tag usb_cam_with_calibration.launch; exec bash"' \
--tab -e 'bash -c "sleep 7; source ~/117843/devel/setup.bash; roslaunch track_tag ar_track_camera.launch; exec bash"' \
--tab -e 'bash -c "sleep 8; cd ~/117843/src/abot_vlm/scripts && python3 identify_service.py; exec bash"' \
--tab -e 'bash -c "sleep 10; source ~/117843/devel/setup.bash; roslaunch robot_slam navigation.launch; exec bash"' \
--tab -e 'bash -c "sleep 12; source ~/117843/devel/setup.bash; python ~/117843/src/TTS_audio/scripts/TTS.py; exec bash"' \
--tab -e 'bash -c "sleep 13; source ~/117843/devel/setup.bash; cd ~/117843/ && python2 LZR_run.py; exec bash"' \
--tab -e 'bash -c "sleep 14; cd ~/117843/src/robot_slam/scripts; python start.py; exec bash"'
