import cv2
import numpy as np
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment
from collections import defaultdict
import random

def ccw(A, B, C):
    return (C[1]-A[1]) * (B[0]-A[0]) > (B[1]-A[1]) * (C[0]-A[0])

def intersect(A, B, C, D):
    return ccw(A, C, D) != ccw(B, C, D) and ccw(A, B, C) != ccw(A, B, D)

def get_iou(bb1, bb2):
    x_left = max(bb1[0], bb2[0])
    y_top = max(bb1[1], bb2[1])
    x_right = min(bb1[2], bb2[2])
    y_bottom = min(bb1[3], bb2[3])
    if x_right < x_left or y_bottom < y_top: return 0.0
    intersection = (x_right - x_left) * (y_bottom - y_top)
    area1 = (bb1[2] - bb1[0]) * (bb1[3] - bb1[1])
    area2 = (bb2[2] - bb2[0]) * (bb2[3] - bb2[1])
    return intersection / float(area1 + area2 - intersection)

class KalmanBoxTracker:
    count = 0
    def __init__(self, bbox):
        self.kf = cv2.KalmanFilter(7, 4)
        self.kf.measurementMatrix = np.array([[1,0,0,0,0,0,0],[0,1,0,0,0,0,0],[0,0,1,0,0,0,0],[0,0,0,1,0,0,0]], np.float32)
        self.kf.transitionMatrix = np.array([[1,0,0,0,1,0,0],[0,1,0,0,0,1,0],[0,0,1,0,0,0,1],[0,0,0,1,0,0,0],[0,0,0,0,1,0,0],[0,0,0,0,0,1,0],[0,0,0,0,0,0,1]], np.float32)
        self.kf.processNoiseCov = np.eye(7, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        self.kf.errorCovPost = np.eye(7, dtype=np.float32) * 1.0

        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        s = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        r = (bbox[2] - bbox[0]) / float(bbox[3] - bbox[1])

        self.kf.statePost = np.array([cx, cy, s, r, 0, 0, 0], dtype=np.float32).reshape((7,1))
        self.time_since_update = 0
        self.id = KalmanBoxTracker.count
        KalmanBoxTracker.count += 1
        self.history = []
        self.hits = 0
        self.hit_streak = 0
        self.age = 0

    def update(self, bbox):
        self.time_since_update = 0
        self.history = []
        self.hits += 1
        self.hit_streak += 1
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        s = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])
        r = (bbox[2] - bbox[0]) / float(bbox[3] - bbox[1])
        self.kf.correct(np.array([cx, cy, s, r], dtype=np.float32).reshape((4,1)))

    def predict(self):
        if (self.kf.statePost[6] + self.kf.statePost[2]) <= 0:
            self.kf.statePost[6] *= 0.0
        self.kf.predict()
        self.age += 1
        if self.time_since_update > 0:
            self.hit_streak = 0
        self.time_since_update += 1
        self.history.append(self.get_state())
        return self.history[-1]

    def get_state(self):
        state = self.kf.statePost
        cx = state[0,0]
        cy = state[1,0]
        s = state[2,0]
        r = state[3,0]
        w = np.sqrt(s * r)
        h = s / w
        return [cx - w/2, cy - h/2, cx + w/2, cy + h/2]

class Tracker:
    def __init__(self, max_age=10, min_hits=3, iou_threshold=0.3):
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.trackers = []
        self.frame_count = 0

    def update(self, dets):
        self.frame_count += 1
        trks = np.zeros((len(self.trackers), 5))
        to_del = []
        ret = []

        for t, trk in enumerate(trks):
            pos = self.trackers[t].predict()
            trk[:] = [pos[0], pos[1], pos[2], pos[3], 0]
            if np.any(np.isnan(pos)):
                to_del.append(t)

        trks = np.ma.compress_rows(np.ma.masked_invalid(trks))
        for t in reversed(to_del):
            self.trackers.pop(t)

        matched, unmatched_dets, unmatched_trks = self.associate_detections_to_trackers(dets, trks, self.iou_threshold)

        for m in matched:
            self.trackers[m[1]].update(dets[m[0]])

        for i in unmatched_dets:
            trk = KalmanBoxTracker(dets[i])
            self.trackers.append(trk)

        i = len(self.trackers)
        for trk in reversed(self.trackers):
            d = trk.get_state()
            if (trk.time_since_update < 1) and (trk.hit_streak >= self.min_hits or self.frame_count <= self.min_hits):
                ret.append(np.concatenate((d, [trk.id])).reshape(1,-1))
            i -= 1
            if trk.time_since_update > self.max_age:
                self.trackers.pop(i)

        if len(ret) > 0:
            return np.concatenate(ret)
        return np.empty((0, 5))

    def associate_detections_to_trackers(self, detections, trackers, iou_threshold=0.3):
        if len(trackers) == 0:
            return np.empty((0, 2), dtype=int), np.arange(len(detections)), np.empty((0, 5), dtype=int)

        iou_matrix = np.zeros((len(detections), len(trackers)), dtype=np.float32)
        for d, det in enumerate(detections):
            for t, trk in enumerate(trackers):
                iou_matrix[d, t] = get_iou(det, trk)

        if min(iou_matrix.shape) > 0:
            a = (iou_matrix > iou_threshold).astype(np.int32)
            if a.sum(1).max() == 1 and a.sum(0).max() == 1:
                matched_indices = np.stack(np.where(a), axis=1)
            else:
                matched_indices = linear_sum_assignment(-iou_matrix)
                matched_indices = np.asarray(matched_indices).T
        else:
            matched_indices = np.empty(shape=(0,2))

        unmatched_detections = []
        for d, det in enumerate(detections):
            if d not in matched_indices[:, 0]:
                unmatched_detections.append(d)

        unmatched_trackers = []
        for t, trk in enumerate(trackers):
            if t not in matched_indices[:, 1]:
                unmatched_trackers.append(t)

        matches = []
        for m in matched_indices:
            if iou_matrix[m[0], m[1]] < iou_threshold:
                unmatched_detections.append(m[0])
                unmatched_trackers.append(m[1])
            else:
                matches.append(m.reshape(1, 2))

        if len(matches) == 0:
            matches = np.empty((0, 2), dtype=int)
        else:
            matches = np.concatenate(matches, axis=0)

        return matches, np.array(unmatched_detections), np.array(unmatched_trackers)

# --- KONFIGURASI PINTU ---
# Silakan ubah koordinat ini agar pas dengan posisi pintu di kamera
# Format: (X, Y)
DOOR1_PT1 = (100, 800) # Pintu Bawah - Kiri
DOOR1_PT2 = (1000, 800) # Pintu Bawah - Kanan

DOOR2_PT1 = (200, 100) # Pintu Kiri - Atas
DOOR2_PT2 = (50, 900)  # Pintu Kiri - Bawah

model = YOLO("yolov8n.pt")
cap = cv2.VideoCapture("rtsp://admin:%40digisionjaya@192.168.100.24:8554/Streaming/Channels/101")
# cap = cv2.VideoCapture("https://cam.digision.dev/digision")
tracker = Tracker()

# Counter Variabel
masuk_pintu1 = 0          # Keluar kantor via pintu 1
masuk_kantor_pintu1 = 0   # Masuk kantor via pintu 1
masuk_pintu2 = 0          # Keluar kantor via pintu 2
masuk_kantor_pintu2 = 0   # Masuk kantor via pintu 2

track_history = defaultdict(list)
counted_door1 = set()
counted_door2 = set()

cv2.namedWindow("IP-Camera", cv2.WINDOW_NORMAL)
colors = [(random.randint(0,255), random.randint(0,255), random.randint(0,255)) for _ in range(1000)]

frame_counter = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame_counter += 1
    if frame_counter % 2 != 0:
        continue

    # Deteksi dan pelacakan dilakukan setiap frame agar tracking lebih mulus
    results = model(frame, verbose=False, classes=[0]) # Kelas 0 adalah person

    detections = []
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            if conf > 0.3:
                detections.append([x1, y1, x2, y2])

    if len(detections) > 0:
        tracks = tracker.update(np.array(detections))
    else:
        tracks = tracker.update(np.empty((0, 5)))

    # Draw lines
    cv2.line(frame, DOOR1_PT1, DOOR1_PT2, (0, 255, 255), 3) # Kuning
    cv2.putText(frame, "Pintu 1", (DOOR1_PT1[0], DOOR1_PT1[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

    cv2.line(frame, DOOR2_PT1, DOOR2_PT2, (255, 255, 0), 3) # Cyan
    cv2.putText(frame, "Pintu 2", (DOOR2_PT1[0], DOOR2_PT1[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    for track in tracks:
        x1, y1, x2, y2, track_id = map(int, track)
        cx, cy = int((x1 + x2) / 2), int(y2) # Menggunakan center kaki agar lebih akurat dengan garis lantai

        color = colors[track_id % len(colors)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, f"ID: {track_id}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.circle(frame, (cx, cy), 5, color, -1)

        # Update history
        track_history[track_id].append((cx, cy))
        if len(track_history[track_id]) > 30:
            track_history[track_id].pop(0)

        # Draw history trail
        if len(track_history[track_id]) > 1:
            pts = np.array(track_history[track_id], np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], isClosed=False, color=color, thickness=2)

        if len(track_history[track_id]) >= 2:
            prev_pt = track_history[track_id][-2]
            curr_pt = track_history[track_id][-1]

            # Cek perpotongan garis Pintu 1
            if track_id not in counted_door1 and intersect(DOOR1_PT1, DOOR1_PT2, prev_pt, curr_pt):
                if prev_pt[1] < curr_pt[1]: # y nambah -> turun layar -> masuk ke pintu 1 (Keluar Kantor)
                    masuk_pintu1 += 1
                else: # y kurang -> naik layar -> masuk ke kantor (Dari Pintu 1)
                    masuk_kantor_pintu1 += 1
                counted_door1.add(track_id)

            # Cek perpotongan garis Pintu 2
            if track_id not in counted_door2 and intersect(DOOR2_PT1, DOOR2_PT2, prev_pt, curr_pt):
                if prev_pt[0] > curr_pt[0]: # x kurang -> ke kiri -> masuk ke pintu 2 (Keluar Kantor)
                    masuk_pintu2 += 1
                else: # x nambah -> ke kanan -> masuk ke kantor (Dari Pintu 2)
                    masuk_kantor_pintu2 += 1
                counted_door2.add(track_id)

    # Draw UI
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, 10), (450, 180), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, f"Pintu 1 (Bawah) - Keluar Kantor   : {masuk_pintu1}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Pintu 1 (Bawah) - Masuk ke Kantor : {masuk_kantor_pintu1}", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.putText(frame, f"Pintu 2 (Kiri)  - Keluar Kantor   : {masuk_pintu2}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv2.putText(frame, f"Pintu 2 (Kiri)  - Masuk ke Kantor : {masuk_kantor_pintu2}", (20, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv2.imshow("IP-Camera", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()