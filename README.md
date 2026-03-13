# WaveBot – Hand Gesture Controlled Robot using ROS

WaveBot is a ROS-based robotic system that allows a robot to be controlled using hand gestures.  
The system uses a pre-trained MediaPipe machine learning pipeline to detect hand gestures in real time and convert them into motion commands for robot navigation.

## Features

- Real-time hand gesture detection
- Gesture-to-motion command mapping
- ROS node communication for robot control
- Intuitive human-robot interaction

## System Architecture

1. Camera captures real-time video feed
2. MediaPipe ML pipeline detects hand landmarks
3. Gesture recognition module classifies gestures
4. ROS nodes translate gestures into robot motion commands
5. Robot executes navigation commands

## Technologies Used

- ROS (Robot Operating System)
- Python
- MediaPipe
- OpenCV
- Linux
