import cv2
from ultralytics import YOLO


# --------- НАСТРОЙКИ ----------
MODEL_PATH = "yolov8n.pt"
CAMERA_INDEX = 0

CONF_THRESHOLD = 0.35
IOU_THRESHOLD = 0.5

VEHICLE_CLASSES = {"car", "truck", "bus", "motorbike"}

MIN_DELTA_X = 2  # минимальный сдвиг по X, чтобы засчитать пересечение

# верхняя дорога
UP_ROAD_Y_TOP = 220
UP_ROAD_Y_BOTTOM = 260

# нижняя дорога
DOWN_ROAD_Y_TOP = 295
DOWN_ROAD_Y_BOTTOM = 395

# рабочая область по X (чтобы отрезать здание слева и мусор по краям)
ROI_X_LEFT = 250     # подстрой под свой кадр
ROI_X_RIGHT = 1300

# фильтр по размеру объекта (чтобы убрать здание-«bus» и прочие гиганты)
MAX_VEHICLE_AREA = 80000
MAX_VEHICLE_HEIGHT = 180

# фильтр «почти стоит»
STATIONARY_FRAMES_THRESHOLD = 15   # сколько кадров подряд можно почти не двигаться
STATIONARY_DELTA_X = 1             # максимум пикселей по X, чтобы считать "стоит"
# ------------------------------


def main():
    model = YOLO(MODEL_PATH)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("Не удалось открыть камеру")
        return

    line_x = None  # общая x‑координата линий

    last_center_x = {}      # track_id -> предыдущий cx
    stationary_frames = {}  # track_id -> сколько кадров почти не двигается

    count_up = 0         # по верхней дороге
    count_down = 0       # по нижней дороге

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        h, w = frame.shape[:2]
        if line_x is None:
            line_x = w // 2

        results = model.track(
            frame,
            persist=True,
            conf=CONF_THRESHOLD,
            iou=IOU_THRESHOLD,
        )

        r = results[0]
        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes.xyxy.cpu().numpy()
            clss = r.boxes.cls.cpu().numpy()
            ids = r.boxes.id
            names = r.names

            if ids is not None:
                ids = ids.cpu().numpy().astype(int)

                for box, track_id, cls_id in zip(boxes, ids, clss):
                    x1, y1, x2, y2 = box.astype(int)
                    label = names[int(cls_id)]

                    # 1. только транспорт
                    if label not in VEHICLE_CLASSES:
                        continue

                    # 2. фильтр по размеру (убрать здание и слишком большие объекты)
                    width = x2 - x1
                    height = y2 - y1
                    area = width * height

                    if area > MAX_VEHICLE_AREA or height > MAX_VEHICLE_HEIGHT:
                        continue

                    # 3. центр бокса
                    cx = int((x1 + x2) / 2)
                    cy = int((y1 + y2) / 2)

                    # 4. рабочая область по X (отрезаем левый верхний угол с зданием)
                    if not (ROI_X_LEFT <= cx <= ROI_X_RIGHT):
                        continue

                    # рисуем bbox и центр
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.circle(frame, (cx, cy), 4, (255, 0, 0), -1)
                    cv2.putText(
                        frame,
                        f"{label} #{track_id}",
                        (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 0),
                        1,
                        cv2.LINE_AA,
                    )

                    # 5. трекинг по X + фильтр "почти стоит"
                    prev_cx = last_center_x.get(track_id, None)
                    last_center_x[track_id] = cx

                    if prev_cx is None:
                        stationary_frames[track_id] = 0
                        continue

                    delta_x = cx - prev_cx

                    # считаем кадры без движения
                    if abs(delta_x) <= STATIONARY_DELTA_X:
                        stationary_frames[track_id] = stationary_frames.get(track_id, 0) + 1
                    else:
                        stationary_frames[track_id] = 0

                    # если объект давно почти не двигается — игнорируем его
                    if stationary_frames[track_id] >= STATIONARY_FRAMES_THRESHOLD:
                        continue

                    # порог для подсчёта пересечения
                    if abs(delta_x) < MIN_DELTA_X:
                        continue

                    # 6. был слева от линии, стал справа, или наоборот
                    crossed = (prev_cx < line_x and cx >= line_x) or \
                              (prev_cx > line_x and cx <= line_x)

                    if not crossed:
                        continue

                    # 7. в какой дорожной зоне по Y находится центр
                    in_up_road = UP_ROAD_Y_TOP <= cy <= UP_ROAD_Y_BOTTOM
                    in_down_road = DOWN_ROAD_Y_TOP <= cy <= DOWN_ROAD_Y_BOTTOM

                    if in_up_road:
                        count_up += 1
                    elif in_down_road:
                        count_down += 1

        # рисуем две красные линии по дорогам
        cv2.line(
            frame,
            (line_x, UP_ROAD_Y_TOP),
            (line_x, UP_ROAD_Y_BOTTOM),
            (0, 0, 255),
            2,
        )
        cv2.line(
            frame,
            (line_x, DOWN_ROAD_Y_TOP),
            (line_x, DOWN_ROAD_Y_BOTTOM),
            (0, 0, 255),
            2,
        )

        # вывод счётчиков
        cv2.putText(
            frame,
            f"UP_ROAD: {count_up}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"DOWN_ROAD: {count_down}",
            (10, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (0, 255, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow("Vehicle counter (two road lines, filtered)", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
