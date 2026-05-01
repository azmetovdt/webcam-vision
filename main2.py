import cv2

for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) # CAP_DSHOW часто помогает в Windows
    if cap.isOpened():
        print(f"✅ Камера найдена на индексе: {i}")
        cap.release()
    else:
        print(f"❌ Индекс {i} пуст")