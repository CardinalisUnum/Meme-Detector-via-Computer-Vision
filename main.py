import cv2
import mediapipe as mp

# --- SETUP ---
mp_drawing = mp.solutions.drawing_utils 
mp_drawing_styles = mp.solutions.drawing_styles
mp_holistic = mp.solutions.holistic

# Initialize the webcam
cap = cv2.VideoCapture(0)

# Check if camera opened
if not cap.isOpened():
    print("Error: Camera not accessible.")
    exit()

print("Diagnostic Mode Started. Press 'q' to exit.")

# Start the Holistic tracker (Face + Hands + Pose)
with mp_holistic.Holistic(
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5) as holistic:
    
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            print("Ignoring empty camera frame.")
            continue

        # 1. FLIP AND CONVERT
        # Flip horizontally for a "mirror" feel
        frame = cv2.flip(frame, 1)
        # MediaPipe requires RGB input
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        # 2. PROCESS THE IMAGE
        # This is where the heavy lifting happens
        results = holistic.process(image)
        
        # 3. DRAW THE DIAGNOSTICS
        # Convert back to BGR so OpenCV can render it
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        # A. Draw Face Mesh
        mp_drawing.draw_landmarks(
            image,
            results.face_landmarks,
            mp_holistic.FACEMESH_TESSELATION,
            landmark_drawing_spec=None,
            connection_drawing_spec=mp_drawing_styles.get_default_face_mesh_tesselation_style())

        # B. Draw Right Hand
        mp_drawing.draw_landmarks(
            image,
            results.right_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS)

        # C. Draw Left Hand
        mp_drawing.draw_landmarks(
            image,
            results.left_hand_landmarks,
            mp_holistic.HAND_CONNECTIONS)

        # D. Draw Body Pose (Shoulders, Arms)
        mp_drawing.draw_landmarks(
            image,
            results.pose_landmarks,
            mp_holistic.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style())

        # 4. DISPLAY
        cv2.imshow('Computer Vision Diagnostics', image)
        
        if cv2.waitKey(5) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()