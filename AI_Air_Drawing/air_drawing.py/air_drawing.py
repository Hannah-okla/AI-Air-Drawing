import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=1,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)
detector = vision.HandLandmarker.create_from_options(options)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

cap = cv2.VideoCapture(0)
canvas = None
prev_x, prev_y = 0, 0

colors = {
    "1": (255, 0, 255),
    "2": (255, 0, 0),
    "3": (0, 255, 0),
    "4": (0, 0, 255),
}
current_color = colors["1"]

while True:
    success, frame = cap.read()
    if not success:
        break

    frame = cv2.flip(frame, 1)
    if canvas is None:
        canvas = np.zeros_like(frame)

    h, w, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    result = detector.detect(mp_image)

    if result.hand_landmarks:
        landmarks = result.hand_landmarks[0]

        for start_idx, end_idx in HAND_CONNECTIONS:
            x_s, y_s = int(landmarks[start_idx].x * w), int(landmarks[start_idx].y * h)
            x_e, y_e = int(landmarks[end_idx].x * w), int(landmarks[end_idx].y * h)
            cv2.line(frame, (x_s, y_s), (x_e, y_e), (255, 255, 255), 2)

        for lm in landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            cv2.circle(frame, (cx, cy), 6, (0, 0, 255), cv2.FILLED)
            cv2.circle(frame, (cx, cy), 7, (0, 255, 0), 2)

        x1, y1 = int(landmarks[8].x * w), int(landmarks[8].y * h)
        index_up = landmarks[8].y < landmarks[6].y
        middle_up = landmarks[12].y < landmarks[10].y

        if index_up and not middle_up:
            cv2.circle(frame, (x1, y1), 10, current_color, cv2.FILLED)
            if prev_x == 0 and prev_y == 0:
                prev_x, prev_y = x1, y1
            cv2.line(canvas, (prev_x, prev_y), (x1, y1), current_color, 5)
            prev_x, prev_y = x1, y1
        else:
            prev_x, prev_y = 0, 0

    combined = cv2.addWeighted(frame, 0.7, canvas, 1.0, 0)
    cv2.imshow("AI Air Drawing", combined)

    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        canvas = np.zeros_like(frame)
    elif key < 128 and chr(key) in colors:
        current_color = colors[chr(key)]

cap.release()
detector.close()
cv2.destroyAllWindows()