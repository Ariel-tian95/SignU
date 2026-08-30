import mediapipe
print('MediaPipe version:', mediapipe.__version__)
print('Modules:', dir(mediapipe))

try:
    from mediapipe import solutions
    print('solutions module exists')
except ImportError as e:
    print('Error importing solutions:', e)
