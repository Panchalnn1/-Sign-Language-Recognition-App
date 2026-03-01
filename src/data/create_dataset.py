import cv2
import mediapipe as mp
import numpy as np

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=True,   # For image dataset
    max_num_hands=1,
    min_detection_confidence=0.5
)

def extract_hand_landmarks(image_path, draw=False):
    """
    Extract hand landmarks from an image.

    Args:
        image_path (str): Path to image
        draw (bool): Draw landmarks on image if True

    Returns:
        np.array (63,) if hand detected
        None if no hand detected
    """

    image = cv2.imread(image_path)
    if image is None:
        print("❌ Image not found")
        return None

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if not results.multi_hand_landmarks:
        return None

    landmarks = []
    hand_landmarks = results.multi_hand_landmarks[0]

    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x, lm.y, lm.z])

    if draw:
        mp_drawing.draw_landmarks(
            image,
            hand_landmarks,
            mp_hands.HAND_CONNECTIONS
        )
        cv2.imshow("Hand Landmarks", image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return np.array(landmarks)
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(SCRIPT_DIR, r"..\..\data\raw\asl_alphabet_train\asl_alphabet_train")
SAVE_DIR = os.path.join(SCRIPT_DIR, r"..\..\data\processed\training")
for label in os.listdir(DATASET_DIR):   # A, B, C...
    label_path = os.path.join(DATASET_DIR, label)
    save_label_path = os.path.join(SAVE_DIR, label)
    os.makedirs(save_label_path, exist_ok=True)

    image_files = os.listdir(label_path)
    for idx, img_name in enumerate(image_files):
        img_path = os.path.join(label_path, img_name)
        landmarks=extract_hand_landmarks(img_path)
        if landmarks is not None:
            np.save(
                os.path.join(save_label_path, f"{idx}.npy"),
                landmarks
            )
        if idx==200:
            break
        print(f"Saved landmarks for {img_name} in {label}")

