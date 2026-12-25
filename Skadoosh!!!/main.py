import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pyvirtualcam
import time

cap = cv2.VideoCapture(0)

# Grab initial frame dimensions to match virtual camera & pixel shuffle list
ret, first_frame = cap.read()
if not ret:
    raise RuntimeError("Could not read from camera.")
h, w, _ = first_frame.shape
total_pixels = h * w

# 1. Initialize MediaPipe HandLandmarker
base_options = python.BaseOptions(model_asset_path="hand_landmarker.task")
options = vision.HandLandmarkerOptions(base_options=base_options, num_hands=1)
detector = vision.HandLandmarker.create_from_options(options)

# 2. Pre-shuffle all pixel coordinates for the dissolve transition
y_indices, x_indices = np.indices((h, w))
coords = np.column_stack((y_indices.ravel(), x_indices.ravel()))
np.random.shuffle(coords)
shuffled_y = coords[:, 0]
shuffled_x = coords[:, 1]

# 3. Transition state variables
is_blackout = False
pixels_blacked_out = 0
dissolve_speed = 15000      # Pixels turned black per frame
last_toggle_time = 0
cooldown = 1.5              # Seconds to wait before another peace sign toggles it

def is_peace_sign(hand_lms):
    index_up = hand_lms[8].y < hand_lms[6].y
    middle_up = hand_lms[12].y < hand_lms[10].y
    ring_down = hand_lms[16].y > hand_lms[14].y
    pinky_down = hand_lms[20].y > hand_lms[18].y
    return index_up and middle_up and ring_down and pinky_down

# --- NEW: Open Virtual Camera & Stream to Google Meet ---
with pyvirtualcam.Camera(width=w, height=h, fps=30, fmt=pyvirtualcam.PixelFormat.BGR) as cam:
    print(f"Virtual camera started: {cam.device}")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Can't receive frame. Try changing VideoCapture index!")
            break

        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Detect peace sign on raw frame
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        results = detector.detect(mp_image)

        if results.hand_landmarks:
            for hand_lms in results.hand_landmarks:
                if is_peace_sign(hand_lms) and (time.time() - last_toggle_time > cooldown):
                    is_blackout = not is_blackout
                    last_toggle_time = time.time()
                    print(f"Blackout mode: {is_blackout}")

                    if not is_blackout:
                        pixels_blacked_out = 0

        # Apply pixel-by-pixel blackout
        if is_blackout:
            pixels_blacked_out = min(total_pixels, pixels_blacked_out + dissolve_speed)
            frame[shuffled_y[:pixels_blacked_out], shuffled_x[:pixels_blacked_out]] = 0

        # --- NEW: Send processed frame to Google Meet ---
        cam.send(frame)
        cam.sleep_until_next_frame()

        # Optional: Keep preview window while testing (remove both lines later to save RAM)
        cv2.imshow("Preview", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
