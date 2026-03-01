
# import onnxruntime as rt
# import numpy as np
# import os



# def predict_with_onnx(onnx_path, data):
#     try:
#         sess = rt.InferenceSession(onnx_path)
#         input_name = sess.get_inputs()[0].name
#         output_name = sess.get_outputs()[0].name
        
#         print(f"✅ ONNX loaded: {onnx_path}")
#         print(f"Input name: {input_name}, shape: {sess.get_inputs()[0].shape}")
        
#         prediction = sess.run([output_name], {input_name: data})[0]
#         pred_class = np.argmax(prediction[0])
#         confidence = np.max(prediction[0])
        
#         return pred_class, confidence, prediction[0]
#     except Exception as e:
#         print(f"❌ ONNX Error: {e}")
#         return None, None, None
    

    
# # === LOAD YOUR REAL DATA ===
# data_path = r"E:\all  projects\sign-language-recog\training\B\3.npy"
# data = np.load(data_path).astype(np.float32)
# data = np.expand_dims(data, axis=0)  # (1, 63)
# print(f"Input data: {data_path}")
# print(f"Data shape: {data.shape}")


# # Label map
# label_map = {i: chr(i + 65) for i in range(26)}


# # ONNX
# onnx_class, onnx_conf, onnx_probs = predict_with_onnx(
#     r'c:\Users\nayan\Downloads\hand_gesture_model.onnx', data
# )
# print(f"ONNX Prediction: Class index {onnx_class}, Gesture '{label_map.get(onnx_class, 'Unknown')}', Confidence {onnx_conf:.4f}")

import onnxruntime as rt
import numpy as np
import os
import cv2
import mediapipe as mp

def predict_with_onnx(onnx_path, data):
    try:
        sess = rt.InferenceSession(onnx_path)
        input_name = sess.get_inputs()[0].name
        output_name = sess.get_outputs()[0].name
        
        print(f"✅ ONNX loaded: {onnx_path}")
        print(f"Input name: {input_name}, shape: {sess.get_inputs()[0].shape}")
        
        prediction = sess.run([output_name], {input_name: data})[0]
        pred_class = np.argmax(prediction[0])
        confidence = np.max(prediction[0])
        
        return pred_class, confidence, prediction[0]
    except Exception as e:
        print(f"❌ ONNX Error: {e}")
        return None, None, None

# === LIVE VIDEO PREDICTION WITH HAND LANDMARKS ===
def extract_features(hand_landmarks, h, w):
    """Extract 21 hand landmarks x 3 (x,y,z) = 63 features"""
    features = []
    for lm in hand_landmarks.landmark:
        features.extend([lm.x, lm.y, lm.z])
    return np.array(features, dtype=np.float32)

# Label map (A-Z = 0-25)
label_map = {i: chr(i + 65) for i in range(26)}

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

# Load ONNX model
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
onnx_path = os.path.join(SCRIPT_DIR, r'..\..\models\hand_gesture_model.onnx')
print(f"Loading ONNX model: {onnx_path}")

# Open webcam
cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("✅ Live prediction started! Press 'q' to quit.")
print("Make clear hand gestures (A-Z letters) in front of camera.")

frame_count = 0
prediction_buffer = []  # Buffer for stable predictions
BUFFER_SIZE = 10

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    
    frame = cv2.flip(frame, 1)  # Mirror effect
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)
    
    h, w, _ = frame.shape
    
    # Prediction display area
    cv2.rectangle(frame, (10, 30), (400, 100), (0, 0, 0), -1)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),
                mp_drawing.DrawingSpec(color=(245,66,230), thickness=2)
            )
            
            # Extract features and predict
            features = extract_features(hand_landmarks, h, w)
            features = np.expand_dims(features, axis=0)  # (1, 63)
            
            onnx_class, onnx_conf, onnx_probs = predict_with_onnx(onnx_path, features)
            
            if onnx_class is not None and onnx_conf > 0.6:  # Confidence threshold
                # Add to buffer for stability
                prediction_buffer.append((onnx_class, onnx_conf))
                if len(prediction_buffer) > BUFFER_SIZE:
                    prediction_buffer.pop(0)
                
                # Get most common prediction from buffer
                if len(prediction_buffer) == BUFFER_SIZE:
                    most_common = max(set(prediction_buffer), key=prediction_buffer.count)
                    stable_class, stable_conf = most_common
                    
                    gesture = label_map.get(stable_class, 'Unknown')
                    
                    # Display prediction
                    cv2.putText(frame, f"Gesture: {gesture}", (20, 60), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                    cv2.putText(frame, f"Conf: {stable_conf:.2f}", (20, 90), 
                               cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    print(f"🔥 LIVE PREDICTION: '{gesture}' (Class {stable_class}) - Conf: {stable_conf:.3f}")
            else:
                cv2.putText(frame, "No confident prediction", (20, 70), 
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    else:
        cv2.putText(frame, "No hand detected", (20, 70), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
    
    # Instructions
    cv2.putText(frame, "Press 'q' to quit | Show clear hand gestures", (10, h-20), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    
    cv2.imshow('Hand Gesture Recognition - LIVE', frame)
    
    frame_count += 1
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# === TEST WITH YOUR SAVED .npy FILE ===
print("\n" + "="*60)
print("TESTING WITH SAVED .npy FILE")
print("="*60)

data_path = os.path.join(SCRIPT_DIR, r"..\..\data\processed\training\B\3.npy")
if os.path.exists(data_path):
    data = np.load(data_path).astype(np.float32)
    data = np.expand_dims(data, axis=0)
    
    print(f"✅ Testing with: {data_path}")
    print(f"Data shape: {data.shape}")
    
    onnx_class, onnx_conf, onnx_probs = predict_with_onnx(onnx_path, data)
    if onnx_class is not None:
        gesture = label_map.get(onnx_class, 'Unknown')
        print(f"🎯 FILE TEST - Prediction: '{gesture}' (Class {onnx_class})")
        print(f"   Confidence: {onnx_conf:.4f}")
        print(f"   Top 3 probs: {np.argsort(onnx_probs)[-3:][::-1]}")
    else:
        print("❌ File test failed")
else:
    print(f"⚠️  File not found: {data_path}")

cap.release()
cv2.destroyAllWindows()
print("\n✅ COMPLETE! Real-time gesture recognition ready.")
