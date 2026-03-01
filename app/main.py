from flask import Flask, render_template, Response
import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as rt
from collections import Counter

app = Flask(__name__)

# ========== MODEL ==========
import os
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
onnx_path = os.path.join(SCRIPT_DIR, r"..\models\hand_gesture_model.onnx")
sess = rt.InferenceSession(onnx_path)
input_name = sess.get_inputs()[0].name
output_name = sess.get_outputs()[0].name
label_map = {i: chr(i + 65) for i in range(26)}

# ========== MEDIAPIPE ==========
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

def extract_features(hand_landmarks):
    features = []
    for lm in hand_landmarks.landmark:
        features.extend([lm.x, lm.y, lm.z])
    return np.array(features, dtype=np.float32)

# ========== CAMERA ==========
cap = cv2.VideoCapture(0)
prediction_buffer = []
BUFFER_SIZE = 6

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(frame_rgb)

        gesture = "Detecting..."
        confidence = 0

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

                features = extract_features(hand_landmarks)
                features = np.expand_dims(features, axis=0)

                prediction = sess.run([output_name], {input_name: features})[0]
                pred_class = np.argmax(prediction[0])
                conf = np.max(prediction[0])

                if conf > 0.6:
                    prediction_buffer.append(pred_class)
                    if len(prediction_buffer) > BUFFER_SIZE:
                        prediction_buffer.pop(0)

                    stable_class = Counter(prediction_buffer).most_common(1)[0][0]
                    gesture = label_map.get(stable_class, "Unknown")
                    confidence = conf

        # UI Overlay
        cv2.rectangle(frame, (0, 0), (w, 80), (0, 0, 0), -1)
        cv2.putText(frame, f"Gesture: {gesture}", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)

        cv2.putText(frame, f"Conf: {confidence:.2f}", (w-200, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

        # Encode frame
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True)
