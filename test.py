import cv2
import mediapipe as mp
import numpy as np
import pickle
import os
import pygame
import time
import warnings
warnings.filterwarnings("ignore")


with open("gesture_knn_model.pkl", "rb") as f:
    knn = pickle.load(f)

gesture_labels = {
    0: 'Play',
    1: 'Pause',
    2: 'Next',
    3: 'Previous',
    4: 'Volume Up',
    5: 'Volume Down',
    6: 'Mute/Unmute'
}

song_dir = "songs"
songs = [f for f in os.listdir(song_dir) if f.endswith(".mp3")]
current_song_index = 0

pygame.mixer.init()
pygame.mixer.music.load(os.path.join(song_dir, songs[current_song_index]))
is_playing = False
volume = 0.5
pygame.mixer.music.set_volume(volume)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(max_num_hands=1)
mp_draw = mp.solutions.drawing_utils
cap = cv2.VideoCapture(0)

prev_label = -1
last_action_time = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(rgb)

    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            landmarks = []
            for lm in hand_landmarks.landmark:
                landmarks.extend([lm.x, lm.y])

            prediction = knn.predict([landmarks])[0]

            if prediction != prev_label or (time.time() - last_action_time) > 2:
                prev_label = prediction
                last_action_time = time.time()
                print("Detected:", gesture_labels[prediction])

                if prediction == 0:  # Play
                    if not is_playing:
                        pygame.mixer.music.play()
                        is_playing = True
                elif prediction == 1:  # Pause
                    pygame.mixer.music.pause()
                    is_playing = False
                elif prediction == 2:  # Next
                    current_song_index = (current_song_index + 1) % len(songs)
                    pygame.mixer.music.load(os.path.join(song_dir, songs[current_song_index]))
                    pygame.mixer.music.play()
                    is_playing = True
                elif prediction == 3:  # Previous
                    current_song_index = (current_song_index - 1) % len(songs)
                    pygame.mixer.music.load(os.path.join(song_dir, songs[current_song_index]))
                    pygame.mixer.music.play()
                    is_playing = True
                elif prediction == 4:  # Volume Up
                    volume = min(1.0, volume + 0.1)
                    pygame.mixer.music.set_volume(volume)
                elif prediction == 5:  # Volume Down
                    volume = max(0.0, volume - 0.1)
                    pygame.mixer.music.set_volume(volume)
                elif prediction == 6:  # Mute/Unmute
                    if volume > 0:
                        old_volume = volume
                        volume = 0
                    else:
                        volume = old_volume
                    pygame.mixer.music.set_volume(volume)

    cv2.imshow("Hand Gesture Music Controller", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
