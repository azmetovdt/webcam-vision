import cv2
import mediapipe as mp
import numpy as np
import random
from pythonosc import udp_client

# Настройки для визуализации
STYLE_COLOR = (255, 255, 255) # Чисто белый
STYLE_THICKNESS_LINE = 1
STYLE_RADIUS_JOINT = 2
HISTORY_LEN = 15             # Длина хвоста глитча
GLITCH_DENSITY = 3           # Сколько "нитей" глитча на один сустав

osc_client = udp_client.SimpleUDPClient("127.0.0.1", 8000)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.7)

# Переменные для хранения истории
hand_history = [] # Список для хранения координат

cap = cv2.VideoCapture(1) # Твой индекс камеры

cv2.namedWindow("Tracking", cv2.WINDOW_NORMAL)

def draw_glitch(image, landmark_list, history):
    # Добавляем текущие координаты в историю
    current_frame_landmarks = []
    for lm in landmark_list:
        current_frame_landmarks.append((int(lm.x * image.shape[1]), int(lm.y * image.shape[0])))
    history.append(current_frame_landmarks)

    # Ограничиваем длину истории
    if len(history) > HISTORY_LEN:
        history.pop(0)

    # Рисуем глитч
    for h in range(len(history)):
        opacity = int((h / len(history)) * 255) # Затухание
        color = (opacity, opacity, opacity) # Белый с прозрачностью

        for i, lm_coords in enumerate(history[h]):
            x, y = lm_coords
            
            # Эффект жидкого протекания вниз
            y_offset = (len(history) - h) * 3  # Смещение вниз от возраста
            x_offset_base = (len(history) - h) * 1.5 # Базовое смещение вбок

            # Рисуем глитч-нити
            for d in range(GLITCH_DENSITY):
                glitch_x = x + random.uniform(-x_offset_base, x_offset_base)
                glitch_y = y + random.uniform(y_offset * 0.5, y_offset * 2)

                # Тонкая линия глитча
                cv2.line(image, (x, y), (int(glitch_x), int(glitch_y)), color, 1)

    return image

def draw_artsy_skeleton(image, landmark_list):
    # Список пар индексов для рисования линий скелета
    CONNECTIONS = [
        # Большой палец
        (0, 1), (1, 2), (2, 3), (3, 4),
        # Указательный
        (0, 5), (5, 6), (6, 7), (7, 8),
        # Средний
        (0, 9), (9, 10), (10, 11), (11, 12),
        # Безымянный
        (0, 13), (13, 14), (14, 15), (15, 16),
        # Мизинец
        (0, 17), (17, 18), (18, 19), (19, 20),
        # Соединения между пальцами (необязательно)
        (5, 9), (9, 13), (13, 17)
    ]

    h, w, c = image.shape
    coords = []
    for lm in landmark_list:
        coords.append((int(lm.x * w), int(lm.y * h)))

    # 1. Рисуем белые линии скелета
    for connection in CONNECTIONS:
        start_idx = connection[0]
        end_idx = connection[1]
        cv2.line(image, coords[start_idx], coords[end_idx], STYLE_COLOR, STYLE_THICKNESS_LINE, cv2.LINE_AA)

    # 2. Рисуем белые точки суставов
    for coord in coords:
        cv2.circle(image, coord, STYLE_RADIUS_JOINT, STYLE_COLOR, -1) # -1 для заливки

    return image

while cap.isOpened():
    success, image = cap.read()
    if not success:
        continue

    # Зеркалим изображение для более интуитивного управления
    image = cv2.flip(image, 1)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # 1. Сначала применяем эффект глитча
            image = draw_glitch(image, hand_landmarks.landmark, hand_history)

            # 2. Затем поверх рисуем чистый белый скелет
            image = draw_artsy_skeleton(image, hand_landmarks.landmark)
            
            # Отправка OSC (указательный палец)
            index_finger = hand_landmarks.landmark[8]
            osc_client.send_message("/hand/index_x", index_finger.x)
            osc_client.send_message("/hand/index_y", index_finger.y)

    # Добавляем надписи (для стиля)
    cv2.putText(image, "GLITCH_HANDS_V1", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, STYLE_COLOR, 1, cv2.LINE_AA)

    cv2.imshow("Tracking", image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()