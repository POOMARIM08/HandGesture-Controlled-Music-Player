import cv2
import mediapipe as mp
import csv
import os


mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1)
mp_draw = mp.solutions.drawing_utils

cap = cv2.VideoCapture(0)

gesture_id = int(input("Enter gesture number: "))
data = []

print("Press 's' to save a sample, 'q' to quit")

while True:
    success, img = cap.read()
    img = cv2.flip(img, 1)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    results = hands.process(img_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(img, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.append(lm.x)
                landmarks.append(lm.y)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('s'):
                if len(landmarks) == 42:
                    landmarks.append(gesture_id)
                    data.append(landmarks)
                    print(f"Sample saved ({len(data)})")
                else:
                    print("Incomplete hand detected. Try again.")
            elif key == ord('q'):
                break

    cv2.putText(img, f"Gesture ID: {gesture_id}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
    cv2.imshow("Collecting Gesture Data", img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

if data:
    os.makedirs("gesture_data", exist_ok=True)
    with open(f"gesture_data/gesture_{gesture_id}.csv", "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(data)

    print(f"\nTotal samples saved: {len(data)}")
else:
    print("\nNo data collected. Try again.")
