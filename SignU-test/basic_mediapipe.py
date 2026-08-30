import cv2
import mediapipe as mp

print('Testing MediaPipe...')

# 初始化MediaPipe
mp_face_detection = mp.solutions.face_detection
mp_drawing = mp.solutions.drawing_utils

print('MediaPipe initialized successfully!')
