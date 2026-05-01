import cv2
import mediapipe as mp
import numpy as np
from pythonosc import udp_client
import time

# ==========================================
# РЕЖИМ ТЕСТИРОВАНИЯ (ОПТИМИЗАЦИЯ)
# ==========================================
TEST_MODE = True           # Включить сжатие для повышения FPS
RESOLUTION_SCALE = 0.5     # 0.5 означает сжатие картинки в 2 раза
# ==========================================

# Настройки Pipeline и Графики
OSC_IP = "127.0.0.1"
OSC_PORT = 8000
DROID_URL = "http://127.0.0.1:4747/video"

SKELETON_COLOR = (220, 220, 220) # Грязновато-белый для пленочного стиля

osc_client = udp_client.SimpleUDPClient(OSC_IP, OSC_PORT)

mp_hands = mp.solutions.hands
hands = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6, max_num_hands=1)

print("Подключение к камере...")
cap = cv2.VideoCapture(DROID_URL)

attempts = 0
while not cap.isOpened() and attempts < 5:
    print(f"Ожидание потока DroidCam (попытка {attempts + 1}/5)...")
    time.sleep(0.5)
    cap.release()
    cap = cv2.VideoCapture(DROID_URL)
    attempts += 1

if not cap.isOpened():
    print("❌ Критическая ошибка: Не удалось получить поток.")
    exit()

cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]

def apply_film_noise(image):
    """Добавляет мелкий атмосферный пленочный шум и слегка десатурирует"""
    # Шум делаем менее агрессивным (от -12 до 12 вместо -25 до 25)
    noise = np.random.randint(-12, 12, image.shape, dtype=np.int16)
    noisy_img = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    
    # Обесцвечивание для эффекта сырой пленки
    hsv = cv2.cvtColor(noisy_img, cv2.COLOR_BGR2HSV).astype(np.int16)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 0.75, 0, 255) # Слегка снижаем насыщенность
    hsv = hsv.astype(np.uint8)
    noisy_img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    
    return noisy_img

print("Пайплайн запущен. Чтение из DroidCam ADB. Нажми 'q' для выхода.")

# Глобальные переменные для эффекта
trail_canvas = None
prev_coords = None

while cap.isOpened():
    success, image = cap.read()
    if not success:
        continue

    image = cv2.flip(image, 1)
    
    orig_h, orig_w = image.shape[:2]

    if TEST_MODE:
        image = cv2.resize(image, (0, 0), fx=RESOLUTION_SCALE, fy=RESOLUTION_SCALE)

    h_img, w_img, c_img = image.shape
    
    # Инициализация канваса для следа, если он пуст
    if trail_canvas is None or trail_canvas.shape != (h_img, w_img, c_img):
        trail_canvas = np.zeros((h_img, w_img, c_img), dtype=np.uint8)
        prev_coords = None

    # Затухание старого следа 
    trail_canvas = cv2.addWeighted(trail_canvas, 0.90, np.zeros_like(trail_canvas), 0, 0)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    current_coords = None

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            current_coords = [(int(lm.x * w_img), int(lm.y * h_img)) for lm in hand_landmarks.landmark]
            
            # Интерполируем кадры, чтобы след был полностью сплошным без разрывов
            if prev_coords is not None:
                steps = 6  # Количество шагов интерполяции (чем больше, тем плотнее заливка следа)
                for t in range(1, steps + 1):
                    alpha = t / steps
                    interp_coords = [
                        (int(p[0] * (1 - alpha) + c[0] * alpha), int(p[1] * (1 - alpha) + c[1] * alpha)) 
                        for p, c in zip(prev_coords, current_coords)
                    ]
                    for connection in CONNECTIONS:
                        cv2.line(trail_canvas, interp_coords[connection[0]], interp_coords[connection[1]], SKELETON_COLOR, 1, cv2.LINE_AA)
            else:
                for connection in CONNECTIONS:
                    cv2.line(trail_canvas, current_coords[connection[0]], current_coords[connection[1]], SKELETON_COLOR, 1, cv2.LINE_AA)
            
            # Отправка OSC
            index_y = hand_landmarks.landmark[8].y
            index_x = hand_landmarks.landmark[8].x
            osc_client.send_message("/hand/index_x", index_x)
            osc_client.send_message("/hand/index_y", index_y)
            
            # Запоминаем текущие координаты для следующего кадра
            prev_coords = current_coords
    else:
        # Если рука не найдена в этом кадре, прерываем линию
        prev_coords = None

    # Накладываем светящийся след на оригинальное изображение
    final_img = cv2.add(image, trail_canvas)
    
    if TEST_MODE:
        # ВАЖНО: Апскейлим картинку ДО добавления шума.
        # Используем INTER_LINEAR, чтобы сам трейл и камера были мягкими.
        final_img = cv2.resize(final_img, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # Применяем шум ПОСЛЕ масштабирования, чтобы зерно было размером в 1 пиксель
    # и выглядело как настоящая мелкая пленочная зернистость.
    final_img = apply_film_noise(final_img)

    status_text = "TRAIL_FILM [TEST_MODE ON]" if TEST_MODE else "TRAIL_FILM [PROD]"
    cv2.putText(final_img, status_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    cv2.imshow("Tracking", final_img)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
