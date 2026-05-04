import cv2
import mediapipe as mp
import numpy as np
from pythonosc import udp_client
import time
import random
import threading

class ThreadedCamera:
    def __init__(self, src_or_cap):
        if isinstance(src_or_cap, str) or isinstance(src_or_cap, int):
            self.cap = cv2.VideoCapture(src_or_cap)
        else:
            self.cap = src_or_cap
            
        # Пытаемся отключить внутренний буфер OpenCV
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.grabbed, self.frame = self.cap.read()
        self.started = False
        self.read_lock = threading.Lock()

    def start(self):
        if self.started:
            return self
        self.started = True
        self.thread = threading.Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()
        return self

    def update(self):
        while self.started:
            grabbed, frame = self.cap.read()
            with self.read_lock:
                self.grabbed = grabbed
                self.frame = frame

    def read(self):
        with self.read_lock:
            if not self.grabbed:
                return False, None
            # Возвращаем копию, чтобы избежать конфликтов при чтении/записи
            return self.grabbed, self.frame.copy()

    def isOpened(self):
        return self.cap.isOpened()

    def release(self):
        self.started = False
        if hasattr(self, 'thread'):
            self.thread.join()
        self.cap.release()

# ==========================================
# РЕЖИМ ТЕСТИРОВАНИЯ (ОПТИМИЗАЦИЯ)
# ==========================================
TEST_MODE = True           # Включить сжатие для повышения FPS
RESOLUTION_SCALE = 1    # 0.5 означает сжатие картинки в 2 раза

# ИСТОЧНИК ВИДЕО
# Укажите индекс камеры (целое число: 0, 1...) ИЛИ путь к видеофайлу (строка: "video.mp4")
INPUT_SOURCE = "video.mp4"
# ==========================================

# Настройки Pipeline и Графики
OSC_IP = "127.0.0.1"
OSC_PORT = 8000
DROID_URL = "http://127.0.0.1:4747/video"

# --- ПАРАМЕТРЫ ЭФФЕКТОВ (ДЕФОЛТЫ) ---
PARAMS = {
    "Trail_Fade": 1,
    "Max_Thickness": 0,
    "Noise_Intensity": 0,
    "Color_Saturation": 75,
    "Halation_Blur": 41,
    "Halation_R": 0,
    "Halation_G": 0,
    "Halation_B": 0,
    "Skeleton_Luma": 255,
    "L_Thumb_En": 1,
    "L_Thumb_Thick": 1,
    "L_Thumb_Luma": 200,
    "L_Index_En": 1,
    "L_Index_Thick": 1,
    "L_Index_Luma": 200,
    "L_Middle_En": 1,
    "L_Middle_Thick": 1,
    "L_Middle_Luma": 200,
    "L_Ring_En": 1,
    "L_Ring_Thick": 1,
    "L_Ring_Luma": 200,
    "L_Pinky_En": 1,
    "L_Pinky_Thick": 1,
    "L_Pinky_Luma": 200,
    "FX_Wobble": 0,
    "FX_Dash": 0,
    "FX_Particles": 0,
    "Env_Edges_En": 1,          # 0/1: Вкл/выкл сканирование среды
    "Env_Edges_Thick": 1,       # Толщина контуров мебели
    "Env_Edges_Luma": 255,       # Яркость контуров (тускло для минимализма)
    "Env_Edges_T1": 115,         # Чувствительность Canny 1
    "Env_Edges_T2": 254,         # Чувствительность Canny 2
    "Env_Approx": 0            # Сила аппроксимации
}

def update_param(val, key):
    PARAMS[key] = val

osc_client = udp_client.SimpleUDPClient(OSC_IP, OSC_PORT)

mp_hands = mp.solutions.hands
# ТЕПЕРЬ ОТСЛЕЖИВАЕМ 2 РУКИ
hands = mp_hands.Hands(min_detection_confidence=0.6, min_tracking_confidence=0.6, max_num_hands=2)

print(f"Подключение к источнику: {INPUT_SOURCE}...")
cap = cv2.VideoCapture(INPUT_SOURCE)

is_video_file = isinstance(INPUT_SOURCE, str) and not str(INPUT_SOURCE).startswith("http")

# Если это камера или поток, пытаемся восстановить DroidCam, если INPUT_SOURCE не открылся
if not is_video_file and not cap.isOpened():
    attempts = 0
    while not cap.isOpened() and attempts < 5:
        print(f"Ожидание потока DroidCam (попытка {attempts + 1}/5)...")
        time.sleep(0.5)
        cap.release()
        cap = cv2.VideoCapture(DROID_URL)
        attempts += 1

if not cap.isOpened():
    print("❌ Критическая ошибка: Не удалось получить поток или открыть файл.")
    exit()

if not is_video_file:
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

# Создаем окна с настройками (UI) и разбиваем параметры на группы
WIN_MAIN = "Settings: Main & Background"
WIN_FX = "Settings: FX"
WIN_FINGERS = "Settings: Finger Lines"

cv2.namedWindow(WIN_MAIN, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_MAIN, 450, 650)

cv2.namedWindow(WIN_FX, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_FX, 450, 200)

cv2.namedWindow(WIN_FINGERS, cv2.WINDOW_NORMAL)
cv2.resizeWindow(WIN_FINGERS, 450, 750)

cv2.namedWindow("Tracking", cv2.WINDOW_NORMAL)

# Конфигурация UI: (Отображаемое имя, Внутренний ключ, Максимальное значение, Окно)
UI_CONFIG = [
    # Главные и Фон
    ("Trail Fade (%)", "Trail_Fade", 100, WIN_MAIN),
    ("Max Trail Thickness", "Max_Thickness", 30, WIN_MAIN),
    ("Skeleton Brightness", "Skeleton_Luma", 255, WIN_MAIN),
    ("Film Noise Intensity", "Noise_Intensity", 50, WIN_MAIN),
    ("Color Saturation (%)", "Color_Saturation", 100, WIN_MAIN),
    ("Halation Glow Blur", "Halation_Blur", 100, WIN_MAIN),
    ("Halation Glow Red", "Halation_R", 300, WIN_MAIN),
    ("Halation Glow Green", "Halation_G", 300, WIN_MAIN),
    ("Halation Glow Blue", "Halation_B", 300, WIN_MAIN),
    ("Env Scan (0=Off, 1=On)", "Env_Edges_En", 1, WIN_MAIN),
    ("Env Edge Thickness", "Env_Edges_Thick", 10, WIN_MAIN),
    ("Env Edge Brightness", "Env_Edges_Luma", 255, WIN_MAIN),
    ("Env Canny Sens 1", "Env_Edges_T1", 255, WIN_MAIN),
    ("Env Canny Sens 2", "Env_Edges_T2", 255, WIN_MAIN),
    ("Env Approx Strength", "Env_Approx", 100, WIN_MAIN),

    # Эффекты HUD
    ("Line Glitch Wobble", "FX_Wobble", 50, WIN_FX),
    ("Line Dash Length", "FX_Dash", 50, WIN_FX),
    ("Data Particles Count", "FX_Particles", 10, WIN_FX),

    # Пальцы
    ("Thumb Line Enable", "L_Thumb_En", 1, WIN_FINGERS),
    ("Thumb Line Thick", "L_Thumb_Thick", 10, WIN_FINGERS),
    ("Thumb Line Bright", "L_Thumb_Luma", 255, WIN_FINGERS),
    
    ("Index Line Enable", "L_Index_En", 1, WIN_FINGERS),
    ("Index Line Thick", "L_Index_Thick", 10, WIN_FINGERS),
    ("Index Line Bright", "L_Index_Luma", 255, WIN_FINGERS),
    
    ("Middle Line Enable", "L_Middle_En", 1, WIN_FINGERS),
    ("Middle Line Thick", "L_Middle_Thick", 10, WIN_FINGERS),
    ("Middle Line Bright", "L_Middle_Luma", 255, WIN_FINGERS),
    
    ("Ring Line Enable", "L_Ring_En", 1, WIN_FINGERS),
    ("Ring Line Thick", "L_Ring_Thick", 10, WIN_FINGERS),
    ("Ring Line Bright", "L_Ring_Luma", 255, WIN_FINGERS),
    
    ("Pinky Line Enable", "L_Pinky_En", 1, WIN_FINGERS),
    ("Pinky Line Thick", "L_Pinky_Thick", 10, WIN_FINGERS),
    ("Pinky Line Bright", "L_Pinky_Luma", 255, WIN_FINGERS)
]

for label, key, max_val, win_name in UI_CONFIG:
    cv2.createTrackbar(label, win_name, PARAMS[key], max_val, lambda val, k=key: update_param(val, k))

CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17)
]

# Генерируем огромный статический буфер шума один раз (для оптимизации скорости)
# 2000x2000 хватит для любого стандартного разрешения вебкамеры
print("Генерация статического буфера шума (оптимизация)...")
STATIC_NOISE = np.random.randint(-50, 51, (2000, 2000, 3), dtype=np.int16)

def apply_film_noise(image):
    intensity = PARAMS["Noise_Intensity"]
    if intensity > 0:
        h, w, c = image.shape
        # Вырезаем случайный кусок из заранее сгенерированного буфера
        # Это работает В ДЕСЯТКИ РАЗ быстрее, чем np.random.randint каждый кадр!
        max_y = STATIC_NOISE.shape[0] - h
        max_x = STATIC_NOISE.shape[1] - w
        if max_y > 0 and max_x > 0:
            oy = random.randint(0, max_y - 1)
            ox = random.randint(0, max_x - 1)
            noise_slice = STATIC_NOISE[oy:oy+h, ox:ox+w]
            
            # Масштабируем интенсивность (буфер сгенерирован для 50)
            if intensity != 50:
                noise_slice = (noise_slice * (intensity / 50.0)).astype(np.int16)
                
            noisy_img = np.clip(image.astype(np.int16) + noise_slice, 0, 255).astype(np.uint8)
        else:
            # Fallback if image is larger than 2000x2000
            noise = np.random.randint(-intensity, intensity + 1, image.shape, dtype=np.int16)
            noisy_img = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    else:
        noisy_img = image.copy()
    
    sat_mult = PARAMS["Color_Saturation"] / 100.0
    if sat_mult != 1.0:
        hsv = cv2.cvtColor(noisy_img, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_mult, 0, 255)
        noisy_img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    
    return noisy_img

def apply_halation(image, trail_canvas):
    blur_val = PARAMS["Halation_Blur"]
    if blur_val < 1: blur_val = 1
    
    blur_size = int(blur_val * (RESOLUTION_SCALE if TEST_MODE else 1.0))
    if blur_size % 2 == 0: blur_size += 1
    if blur_size < 3: blur_size = 3
    
    blurred_trail = cv2.GaussianBlur(trail_canvas, (blur_size, blur_size), 0)
    
    halation_mask = blurred_trail.astype(np.float32)
    halation_mask[:,:,0] *= (PARAMS["Halation_B"] / 100.0)
    halation_mask[:,:,1] *= (PARAMS["Halation_G"] / 100.0)
    halation_mask[:,:,2] *= (PARAMS["Halation_R"] / 100.0)
    
    halation_mask = np.clip(halation_mask, 0, 255).astype(np.uint8)
    
    return cv2.add(image, halation_mask)

def draw_digital_line(img, p1, p2, color, thickness):
    wobble = PARAMS.get("FX_Wobble", 0)
    dash = PARAMS.get("FX_Dash", 0)
    particles = PARAMS.get("FX_Particles", 0)
    
    if wobble == 0 and dash == 0 and particles == 0:
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)
        return

    x1, y1 = p1
    x2, y2 = p2
    dist = np.hypot(x2 - x1, y2 - y1)
    
    if dist < 1:
        return
        
    dx, dy = (x2 - x1) / dist, (y2 - y1) / dist
    px, py = -dy, dx
    
    if dash > 0 or wobble > 0:
        step = max(1, int(dash)) if dash > 0 else 10
        prev_pt = (x1, y1)
        for i in range(step, int(dist) + step, step):
            t = min(i / dist, 1.0)
            cx = x1 + (x2 - x1) * t
            cy = y1 + (y2 - y1) * t
            
            if wobble > 0:
                offset = random.randint(-wobble, wobble)
                cx += px * offset
                cy += py * offset
                
            curr_pt = (int(cx), int(cy))
            
            draw_segment = True
            if dash > 0:
                segment_idx = i // step
                if segment_idx % 2 == 0:
                    draw_segment = False
                    
            if draw_segment:
                cv2.line(img, prev_pt, curr_pt, color, thickness, cv2.LINE_AA)
                
            prev_pt = curr_pt
    else:
        cv2.line(img, p1, p2, color, thickness, cv2.LINE_AA)
        
    if particles > 0:
        current_time = time.time()
        for p in range(particles):
            speed = 0.8
            t = ((current_time * speed) + (p / particles)) % 1.0
            
            px_curr = int(x1 + (x2 - x1) * t)
            py_curr = int(y1 + (y2 - y1) * t)
            
            cv2.circle(img, (px_curr, py_curr), thickness + 2, (255, 255, 255), -1)
            cv2.circle(img, (px_curr, py_curr), thickness + 4, color, 1)

def draw_sci_fi_hud(image, all_hands_coords):
    """Рисует динамическую текстовую информацию вокруг пальцев и линии соединения"""
    hud_color = (200, 255, 200) # Бледно-зеленый (олдскульный радар/интерфейс)
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    for i, coords in enumerate(all_hands_coords):
        # Рисуем данные у указательного пальца (точка 8)
        ix, iy = coords[8]
        
        # Динамический шум-текст
        noise_text = f"SYS.H{i}-0x{random.randint(0, 4095):04X}"
        # cv2.putText(image, noise_text, (ix + 15, iy - 15), font, 0.4, hud_color, 1, cv2.LINE_AA)
        
        # Крестик-прицел на указательном пальце
        cv2.line(image, (ix - 8, iy), (ix + 8, iy), hud_color, 1)
        cv2.line(image, (ix, iy - 8), (ix, iy + 8), hud_color, 1)
        
        # Дополнительная случайная дата у большого пальца (точка 4)
        tx, ty = coords[4]
        if random.random() > 0.5:
            cv2.putText(image, f"V:{random.randint(10, 99)}", (tx - 30, ty + 20), font, 0.3, hud_color, 1, cv2.LINE_AA)

    # Если рук две, соединяем их пальцы (если включено в UI)
    if len(all_hands_coords) == 2:
        finger_configs = [
            (4, "L_Thumb"),
            (8, "L_Index"),
            (12, "L_Middle"),
            (16, "L_Ring"),
            (20, "L_Pinky")
        ]
        
        for tip_idx, prefix in finger_configs:
            if PARAMS.get(f"{prefix}_En", 1) == 1:
                luma = PARAMS.get(f"{prefix}_Luma", 200)
                h_color = (luma, luma, luma)
                h_thick = PARAMS.get(f"{prefix}_Thick", 1)
                if h_thick < 1: h_thick = 1
                
                p1 = all_hands_coords[0][tip_idx]
                p2 = all_hands_coords[1][tip_idx]
                
                # Соединяем одинаковые пальцы цифровой линией
                draw_digital_line(image, p1, p2, h_color, h_thick)
                
                # Оставляем текст с расстоянием только для указательного пальца, чтобы не захламлять
                if tip_idx == 8:
                    mx, my = (p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2
                    dist = np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
                    dist_text = f"LINK DIST: {dist:.1f}px"
                    cv2.putText(image, dist_text, (mx - 50, my - 15), font, 0.35, hud_color, 1, cv2.LINE_AA)
                    
                    # Случайный "цифровой шум" вдоль линии связи
                    if random.random() > 0.2:
                        for _ in range(4):
                            ox, oy = random.randint(-40, 40), random.randint(-40, 40)
                            noise_char = random.choice(['1', '0', '*', '#', '+', '-', 'ERR', 'SYNC'])
                            cv2.putText(image, noise_char, (mx + ox, my + oy), font, 0.3, hud_color, 1, cv2.LINE_AA)


print("Пайплайн запущен. Нажми 'q' для выхода.")

trail_canvas = None
# Словари для отслеживания параметров нескольких рук
prev_coords_dict = {}
smoothed_thickness_dict = {}

if is_video_file:
    # Для видеофайлов читаем напрямую (без отдельного потока), чтобы не пропускать кадры
    cam = cap
    # Узнаем FPS видео для контроля скорости воспроизведения
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps == 0 or np.isnan(video_fps): video_fps = 30
    frame_delay_ms = max(1, int(1000 / video_fps))
    
    # Настраиваем сохранение видео
    orig_w_cap = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h_cap = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter('output_processed.mp4', fourcc, video_fps, (orig_w_cap, orig_h_cap))
    print(f"Начат рендер видео в 'output_processed.mp4' ({orig_w_cap}x{orig_h_cap} @ {video_fps} FPS)")
else:
    # Запускаем чтение в отдельном потоке, передавая уже открытый cap
    cam = ThreadedCamera(cap).start()
    # Даем камере время на инициализацию
    time.sleep(1.0)
    frame_delay_ms = 1

if not cam.isOpened():
    print("❌ Критическая ошибка: Источник закрыт.")
    exit()

while cam.isOpened():
    start_time = time.time()
    
    success, image = cam.read()
    if not success or image is None:
        if is_video_file:
            print("Обработка видео завершена! Сохранено в 'output_processed.mp4'")
            break
        else:
            continue

    # Зеркалим только если это вебкамера
    if not is_video_file:
        image = cv2.flip(image, 1)
    
    orig_h, orig_w = image.shape[:2]

    if TEST_MODE:
        image = cv2.resize(image, (0, 0), fx=RESOLUTION_SCALE, fy=RESOLUTION_SCALE)

    h_img, w_img, c_img = image.shape

    # --- ЭДЖ-ДЕТЕКТ (Контуры окружения) ---
    if PARAMS.get("Env_Edges_En", 0) == 1:
        e_luma = PARAMS.get("Env_Edges_Luma", 80)
        e_thick = max(1, PARAMS.get("Env_Edges_Thick", 1))
        t1 = PARAMS.get("Env_Edges_T1", 50)
        t2 = PARAMS.get("Env_Edges_T2", 150)
        
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # 1. Bilateral Filter вместо Gaussian + CLAHE для сглаживания текстур, но сохранения краев
        blurred = cv2.bilateralFilter(gray, 5, 75, 75)
        edges = cv2.Canny(blurred, t1, t2)
        
        # 2. Увеличенная дилатация для соединения разрывов контуров крупных объектов
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        edges = cv2.dilate(edges, kernel, iterations=1)
        edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
        
        # 3. RETR_EXTERNAL для игнорирования внутренних деталей (одежда, тексты, фактура)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        edge_canvas = np.zeros_like(image)
        for cnt in contours:
            # Считаем ПЛОЩАДЬ вместо длины для фильтрации "крупных объектов"
            area = cv2.contourArea(cnt)
            min_area = 3000 * (RESOLUTION_SCALE**2 if TEST_MODE else 1.0) # Порог для площади
            
            if area > min_area:
                # 4. Вычисляем Convex Hull (выпуклую оболочку) для "голографического" стиля
                hull = cv2.convexHull(cnt)
                
                # Аппроксимируем саму оболочку для более резких "геометрических" форм
                approx_val = PARAMS.get("Env_Approx", 15) / 1000.0
                hull_length = cv2.arcLength(hull, True)
                approx_hull = cv2.approxPolyDP(hull, approx_val * hull_length, True)

                color = (e_luma, e_luma, e_luma)
                # Рисуем оболочку
                cv2.drawContours(edge_canvas, [approx_hull], -1, color, e_thick, cv2.LINE_8)
                
                # Вычисляем центр масс для рисования прицела (таргетинга)
                M = cv2.moments(hull)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    
                    # Рисуем прицел / маркер в центре
                    s = 8
                    cv2.line(edge_canvas, (cx - s, cy), (cx + s, cy), color, 1, cv2.LINE_8)
                    cv2.line(edge_canvas, (cx, cy - s), (cx, cy + s), color, 1, cv2.LINE_8)
                    cv2.circle(edge_canvas, (cx, cy), 3, color, -1, cv2.LINE_8)
                    
                    # Текст таргетинга (пасхалки)
                    if random.random() > 0.8:
                        texts = ["TGT_LOCK", "SYS.OPT", "LINK_ACT", "OBJ_SCAN", "//TRACKING"]
                        cv2.putText(edge_canvas, random.choice(texts), (cx + 12, cy - 12), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1, cv2.LINE_8)
                        
                        # Координаты как данные для визуального шума
                        cv2.putText(edge_canvas, f"[{cx}:{cy}]", (cx + 12, cy + 12), 
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, 1, cv2.LINE_8)
                    
        # Накладываем контуры на основное изображение до эффектов
        image = cv2.add(image, edge_canvas)
        
    if trail_canvas is None or trail_canvas.shape != (h_img, w_img, c_img):
        trail_canvas = np.zeros((h_img, w_img, c_img), dtype=np.uint8)
        prev_coords_dict.clear()
        smoothed_thickness_dict.clear()

    fade_mult = PARAMS["Trail_Fade"] / 100.0
    trail_canvas = cv2.addWeighted(trail_canvas, fade_mult, np.zeros_like(trail_canvas), 0, 0)

    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)

    all_current_coords = []
    trail_color = (220, 220, 220)

    if results.multi_hand_landmarks:
        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            current_coords = [(int(lm.x * w_img), int(lm.y * h_img)) for lm in hand_landmarks.landmark]
            all_current_coords.append(current_coords)
            
            thickness = 1
            if i in prev_coords_dict:
                prev_coords = prev_coords_dict[i]
                dist = np.sqrt((current_coords[0][0] - prev_coords[0][0])**2 + (current_coords[0][1] - prev_coords[0][1])**2)
                
                max_t = PARAMS["Max_Thickness"]
                scaled_max_t = int(max_t * (RESOLUTION_SCALE if TEST_MODE else 1.0))
                scaled_max_t = max(2, scaled_max_t)
                
                target_thickness = int(scaled_max_t - (dist / 15.0))
                target_thickness = max(1, target_thickness)
                target_thickness = min(scaled_max_t, target_thickness)
                
                if i not in smoothed_thickness_dict:
                    smoothed_thickness_dict[i] = float(target_thickness)
                else:
                    smoothed_thickness_dict[i] = smoothed_thickness_dict[i] * 0.8 + target_thickness * 0.2
                
                thickness = int(round(smoothed_thickness_dict[i]))
            
            if i in prev_coords_dict:
                prev_coords = prev_coords_dict[i]
                steps = 6
                for t in range(1, steps + 1):
                    alpha = t / steps
                    interp_coords = [
                        (int(p[0] * (1 - alpha) + c[0] * alpha), int(p[1] * (1 - alpha) + c[1] * alpha)) 
                        for p, c in zip(prev_coords, current_coords)
                    ]
                    for connection in CONNECTIONS:
                        cv2.line(trail_canvas, interp_coords[connection[0]], interp_coords[connection[1]], trail_color, thickness, cv2.LINE_AA)
            else:
                for connection in CONNECTIONS:
                    cv2.line(trail_canvas, current_coords[connection[0]], current_coords[connection[1]], trail_color, thickness, cv2.LINE_AA)
            
            # Для OSC отсылаем данные первой найденной руки
            if i == 0:
                index_y = hand_landmarks.landmark[8].y
                index_x = hand_landmarks.landmark[8].x
                osc_client.send_message("/hand/index_x", index_x)
                osc_client.send_message("/hand/index_y", index_y)
            
            prev_coords_dict[i] = current_coords
            
        # Удаляем из словаря потерянные руки
        keys_to_remove = [k for k in prev_coords_dict.keys() if k >= len(results.multi_hand_landmarks)]
        for k in keys_to_remove:
            del prev_coords_dict[k]
            if k in smoothed_thickness_dict:
                del smoothed_thickness_dict[k]
    else:
        prev_coords_dict.clear()
        smoothed_thickness_dict.clear()

    # Сборка финального изображения
    glow_img = apply_halation(image, trail_canvas)
    final_img = cv2.add(glow_img, trail_canvas)
    
    # Отрисовка яркого текущего скелета поверх свечения
    luma = PARAMS["Skeleton_Luma"]
    if luma > 0:
        for coords in all_current_coords:
            for connection in CONNECTIONS:
                cv2.line(final_img, coords[connection[0]], coords[connection[1]], (luma, luma, luma), 1, cv2.LINE_AA)

    if TEST_MODE:
        final_img = cv2.resize(final_img, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        # Масштабируем координаты рук обратно для отрисовки HUD в полном разрешении
        upscaled_coords = []
        for coords in all_current_coords:
            upscaled = [(int(x / RESOLUTION_SCALE), int(y / RESOLUTION_SCALE)) for x, y in coords]
            upscaled_coords.append(upscaled)
    else:
        upscaled_coords = all_current_coords

    # Отрисовка динамического интерфейса поверх растянутой картинки
    if upscaled_coords:
        draw_sci_fi_hud(final_img, upscaled_coords)

    # Финальный шум пленки
    final_img = apply_film_noise(final_img)

    # status_text = "TRAIL_FILM+HUD [TEST_MODE ON]" if TEST_MODE else "TRAIL_FILM+HUD [PROD]"
    # if is_video_file: status_text += " (VIDEO FILE)"
    # cv2.putText(final_img, status_text, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    cv2.imshow("Tracking", final_img)
    
    if is_video_file and 'out_video' in locals():
        out_video.write(final_img)

    processing_time_ms = (time.time() - start_time) * 1000
    wait_time = 1 if is_video_file else max(1, int(frame_delay_ms - processing_time_ms))

    if cv2.waitKey(wait_time) & 0xFF == ord('q'):
        break

cap.release()
if 'out_video' in locals():
    out_video.release()
cv2.destroyAllWindows()