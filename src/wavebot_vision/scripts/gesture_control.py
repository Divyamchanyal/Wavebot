#!/usr/bin/env python3
import cv2
import rospy
import mediapipe as mp
import os
import time
from geometry_msgs.msg import Twist
from std_msgs.msg import Float64
from collections import deque
import numpy as np
import signal
import subprocess

# ROS Setup
rospy.init_node('wavebot_gesture_control', anonymous=True)
arm_pub = rospy.Publisher('/arm_controller/command', Float64, queue_size=1)
cmd_vel_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)

# Constants
WAVE_THRESHOLD = 40
WAVE_HISTORY = 10
ROBOT_WAVE_ANGLE = 1.2
CAMERA_INDEX = 0
FORWARD_SPEED = 0.3
FIST_HISTORY = 7
FIST_MOVE_THRESHOLD = 40  # Pixels

# State
robot_activated = False
wave_history = deque(maxlen=WAVE_HISTORY)
fist_cx_history = deque(maxlen=FIST_HISTORY)
last_wave_time = time.time()
last_cmd_time = time.time()
is_moving = False

# MediaPipe Setup
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

def is_fist(hand_landmarks):
    tips = [8, 12, 16, 20]
    pip_joints = [6, 10, 14, 18]
    closed = 0
    for tip, pip in zip(tips, pip_joints):
        if hand_landmarks.landmark[tip].y > hand_landmarks.landmark[pip].y:
            closed += 1
    return closed >= 3

def is_open_hand(hand_landmarks):
    tips = [8, 12, 16, 20]
    pip_joints = [6, 10, 14, 18]
    open_fingers = 0
    for tip, pip in zip(tips, pip_joints):
        if hand_landmarks.landmark[tip].y < hand_landmarks.landmark[pip].y:
            open_fingers += 1
    return open_fingers >= 4

def is_victory_gesture(hand_landmarks):
    """
    Detect 'victory' gesture: index and middle fingers extended, others folded.
    """
    # Index finger extended
    index_tip = hand_landmarks.landmark[8]
    index_pip = hand_landmarks.landmark[6]
    index_extended = index_tip.y < index_pip.y

    # Middle finger extended
    middle_tip = hand_landmarks.landmark[12]
    middle_pip = hand_landmarks.landmark[10]
    middle_extended = middle_tip.y < middle_pip.y

    # Other fingers folded (thumb, ring, pinky)
    folded = 0
    for tip, pip in [(4, 3), (16, 14), (20, 18)]:
        if hand_landmarks.landmark[tip].y > hand_landmarks.landmark[pip].y:
            folded += 1

    return index_extended and middle_extended and folded >= 2

def detect_wave():
    if len(wave_history) < WAVE_HISTORY:
        return False
    dx = wave_history[-1] - wave_history[0]
    return abs(dx) > WAVE_THRESHOLD

def stop_robot():
    global is_moving
    if is_moving:
        twist = Twist()
        twist.linear.x = 0.0
        twist.angular.z = 0.0
        cmd_vel_pub.publish(twist)
        rospy.loginfo("Stop Gesture Detected → Robot Stopped")
        is_moving = False

def shutdown_robot():
    rospy.logwarn("Victory Sign Detected! Shutting down Robot...")

    # Stop robot movement
    stop_robot()

    # Close Gazebo and kill all ROS nodes
    try:
        os.system("pkill gzclient")
        os.system("pkill gzserver")
        os.system("rosnode kill -a")
        rospy.signal_shutdown("Victory sign shutdown")
        cv2.destroyAllWindows()
        exit(0)
    except Exception as e:
        rospy.logerr(f"Shutdown Error: {e}")
        exit(1)

def main():
    global robot_activated, last_wave_time, last_cmd_time, is_moving

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        rospy.logerr("Unable to access camera.")
        return

    print("Wave to activate robot. It will wave back!")
    print("Fist moving right will move robot forward.")
    print("Open hand will stop the robot.")
    print("Use victory sign to shut down the robot")

    while not rospy.is_shutdown():
        success, frame = cap.read()
        if not success:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(rgb)

        if results.multi_hand_landmarks:
            hand = results.multi_hand_landmarks[0]
            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

            wrist = hand.landmark[0]
            cx = int(wrist.x * frame.shape[1])
            cy = int(wrist.y * frame.shape[0])
            cv2.circle(frame, (cx, cy), 6, (0, 255, 255), -1)

            # Shutdown robot if gun gesture
            if is_victory_gesture(hand):
                shutdown_robot()

            # Activation wave
            if not robot_activated:
                wave_history.append(cx)
                if detect_wave() and time.time() - last_wave_time > 3:
                    print("Wave Detected! Activating robot...")
                    robot_activated = True
                    last_wave_time = time.time()

                    os.system("gnome-terminal -- bash -c 'roslaunch wavebot_description arm_control.launch; exec bash'")
                    rospy.sleep(10)

                    arm_pub.publish(ROBOT_WAVE_ANGLE)
                    rospy.sleep(1)
                    arm_pub.publish(0.0)
                    rospy.loginfo("Robot waved back!")

            # Robot already activated
            else:
                # Stop gesture
                if is_open_hand(hand):
                    stop_robot()

                # Fist to right = move forward, Fist to left = move backward
                elif is_fist(hand):
                    fist_cx_history.append(cx)
                    if len(fist_cx_history) == FIST_HISTORY:
                        dx = fist_cx_history[-1] - fist_cx_history[0]

                        # Move forward
                        if dx > FIST_MOVE_THRESHOLD and (time.time() - last_cmd_time > 2):
                            rospy.loginfo("Fist moved right → Moving Forward")
                            twist = Twist()
                            twist.linear.x = FORWARD_SPEED
                            twist.angular.z = 0.0
                            cmd_vel_pub.publish(twist)
                            last_cmd_time = time.time()
                            is_moving = True

                        # Move backward
                        elif dx < -FIST_MOVE_THRESHOLD and (time.time() - last_cmd_time > 2):
                            rospy.loginfo("Fist moved left → Moving Backward")
                            twist = Twist()
                            twist.linear.x = -FORWARD_SPEED
                            twist.angular.z = 0.0
                            cmd_vel_pub.publish(twist)
                            last_cmd_time = time.time()
                            is_moving = True

                else:
                    fist_cx_history.clear()
        else:
            wave_history.clear()
            fist_cx_history.clear()

        cv2.imshow("WaveBot Camera", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()