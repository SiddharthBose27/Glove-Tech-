import cv2
import mediapipe as mp
import pyautogui
import numpy as np
import screen_brightness_control as sbc

# Initialize MediaPipe hands and drawing utilities
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)
mp_drawing = mp.solutions.drawing_utils

# Initialize webcam
cap = cv2.VideoCapture(0)
screen_width, screen_height = pyautogui.size()

# Calculate Euclidean distance
def calculate_distance(point1, point2):
    return np.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)

# Variables to track previous states
prev_fingers_up = [False, False, False, False]

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    frame_height, frame_width, _ = frame.shape
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            landmarks = [(lm.x * frame_width, lm.y * frame_height) for lm in hand_landmarks.landmark]

            # Detect which fingers are up
            fingers_up = [
                hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y,  # Index finger up
                hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y,  # Middle finger up
                hand_landmarks.landmark[16].y < hand_landmarks.landmark[14].y,  # Ring finger up
                hand_landmarks.landmark[20].y < hand_landmarks.landmark[18].y  # Pinky finger up
            ]

            # 1. Cursor Movement (Index Finger Up, Others Down)
            if fingers_up == [True, False, False, False]:
                screen_x = int(screen_width / frame_width * landmarks[8][0])
                screen_y = int(screen_height / frame_height * landmarks[8][1])
                pyautogui.moveTo(screen_x, screen_y)
                print("Cursor Moving")

            # 2. Single Click Detection (Thumb Touches CMC Joint)
            thumb_tip = (int(landmarks[4][0]), int(landmarks[4][1]))
            thumb_cmc = (int(landmarks[10][0]), int(landmarks[10][1]))
            thumb_cmc_distance = calculate_distance(thumb_tip, thumb_cmc)
            if thumb_cmc_distance < 20:
                pyautogui.click()
                print("Single Click")

            # 3. Scrolling (Exactly 2 fingers up: Index and Middle)
            if fingers_up == [True, True, False, False]:
                pyautogui.scroll(10)
                print("Scrolling Up")
            elif prev_fingers_up == [True, True, False, False] and fingers_up == [False, False, False, False]:
                pyautogui.scroll(-1000)
                print("Scrolling Down")

            # 4. Volume Control (Exactly 3 fingers up: Index, Middle, and Ring)
            if fingers_up == [True, True, True, False]:
                pyautogui.press('volumeup')
                print("Volume Increased")
            elif prev_fingers_up == [True, True, True, False] and fingers_up == [False, False, False, False]:
                for i in range(5):
                    pyautogui.press('volumedown')
                print("Volume Decreased")

            # 5. Brightness Control (Vertical Hand Movement)
            hand_center_y = hand_landmarks.landmark[0].y * frame_height
            if prev_fingers_up == [False, False, False, False]:  # Only when no fingers are up
                if fingers_up == [False, True, True, True]:  # Middle finger rises
                    sbc.set_brightness(min(100, sbc.get_brightness(display=0)[0] + 50), display=0)
                    print("Brightness Increased")
                elif fingers_up == [False, False, False, False]:  # Middle finger rises
                    sbc.set_brightness(max(0, sbc.get_brightness(display=0)[0] - 8), display=0)
                    print("Brightness Decreased")

            # Update previous state
            prev_fingers_up = fingers_up

    # Display frame
    cv2.imshow("Glove Tech", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):  # Press 'q' to exit
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
