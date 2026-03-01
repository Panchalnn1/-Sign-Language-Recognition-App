import cv2
import mediapipe as mp

# Initialize MediaPipe Hands and Drawing utils
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils  # For drawing landmarks

# For video processing (set static_image_mode=False)
hands = mp_hands.Hands(
    static_image_mode=False,  # Video/stream mode
    max_num_hands=1,
    min_detection_confidence=0.5,  # Slightly higher for stability
    min_tracking_confidence=0.5
)

# Open video file (replace with your video path; use 0 for webcam)
cap = cv2.VideoCapture(0)  # Or cv2.VideoCapture(0) for live cam

# Optional: Save output video
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_with_landmarks.mp4', fourcc, 30.0, (int(cap.get(3)), int(cap.get(4))))

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        print("❌ End of video or no frame")
        break
    
    # Flip frame horizontally for mirror effect (optional, good for live)
    frame = cv2.flip(frame, 1)
    
    # Convert BGR to RGB for MediaPipe
    image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    # Draw on original BGR frame
    if results.multi_hand_landmarks:
        print("✅ Hand detected in frame")
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks and connections
            mp_drawing.draw_landmarks(
                frame,  # Image to draw on
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,  # Connections between landmarks
                mp_drawing.DrawingSpec(color=(245,117,66), thickness=2, circle_radius=4),  # Landmark style
                mp_drawing.DrawingSpec(color=(245,66,230), thickness=2)  # Connection style
            )
            # Optional: Print some landmarks (e.g., wrist and index tip)
            for lm in [hand_landmarks.landmark[0], hand_landmarks.landmark[8]]:  # 0=wrist, 8=index tip
                h, w, _ = frame.shape
                x, y = int(lm.x * w), int(lm.y * h)
                print(f"Landmark: ({x}, {y})")
    
    # Display and write frame
    cv2.imshow('Hand Landmarks in Video', frame)
    out.write(frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to quit
        break

cap.release()
out.release()
cv2.destroyAllWindows()
print("✅ Video processing complete. Check 'output_with_landmarks.mp4'")
