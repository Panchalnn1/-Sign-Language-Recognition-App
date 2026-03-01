import cv2
import mediapipe as mp
import numpy as np
import os
import time

# Initialize MediaPipe
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Open webcam
cap = cv2.VideoCapture(0)

# Ask for sign name
sign_name = input("Enter the sign name: ").strip()

# Create directory for this sign
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
base_dir = os.path.join(SCRIPT_DIR, r"..\..\data\raw\hand_data")
sign_dir = os.path.join(base_dir, sign_name)
os.makedirs(sign_dir, exist_ok=True)

print(f"📷 Capturing data for sign: '{sign_name}'")
print("Press 'q' to quit early.")

frames_to_capture = 50
captured_frames = 0

while cap.isOpened() and captured_frames < frames_to_capture:
    ret, frame = cap.read()
    if not ret:
        print("❌ Camera error")
        break

    frame = cv2.flip(frame, 1)
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Extract landmarks
            single_hand = []
            for lm in hand_landmarks.landmark:
                single_hand.extend([lm.x, lm.y, lm.z])

            # Save landmark file as 0.npy, 1.npy, ...
            save_path = os.path.join(sign_dir, f"{captured_frames}.npy")
            np.save(save_path, np.array(single_hand))

            captured_frames += 1
            print(f"✅ Saved frame {captured_frames}/{frames_to_capture}")

            time.sleep(0.3)  # small delay for variation

    cv2.imshow("Capture Hand Data", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

print(f"💾 Done! {captured_frames} samples saved in '{sign_dir}'")
