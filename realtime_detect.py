# -*- coding: utf-8 -*-
import cv2
import torch
import timm
import numpy as np
from ultralytics import YOLO
from torchvision import transforms
from PIL import Image
import sys
from collections import deque, Counter
import math

# Fix for Windows UTF-8 encoding
if sys.stdout.encoding != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

# ================================
# CONFIG
# ================================
MODEL_PATH = r"classifier_best.pth"
YOLO_FACE_PATH = r"yolov8n-face.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# IMPORTANT — use SAME camera index that works in test_cam.py
CAM_INDEX = 0   # <---- CHANGE THIS to match your test_cam.py

# Runtime options
DEBUG = True  # set True to print model outputs and probs
CONF_THRESHOLD = 0.60  # when checkpoint has 2 classes, low-confidence -> 'normal'

# Temporal smoothing / tracking
FRAMES_TO_KEEP = 5  # history length per detected face
CENTER_MATCH_DIST = 80  # pixels, max distance to consider same face
TRACKER_TIMEOUT = 30  # frames to keep inactive trackers before removal

# trackers: id -> {center:(x,y), history:deque, last_seen:int}
trackers = {}
_next_tracker_id = 0
_frame_idx = 0
# ================================
# LOAD YOLO FACE DETECTOR
# ================================
print("Loading YOLO face model...")
yolo_face = YOLO(YOLO_FACE_PATH)

# ================================
# LOAD CLASSIFIER (EFFICIENTNET_B0)
# ================================
print("Loading CNN classifier...")

checkpoint = torch.load(MODEL_PATH, map_location="cpu")
num_classes = len(checkpoint.get("classes", []))
if num_classes == 0:
    num_classes = 3  # default to 3 classes
    
classifier = timm.create_model("efficientnet_b0", pretrained=False, num_classes=num_classes)
classifier.load_state_dict(checkpoint["model_state"])
classifier.to(DEVICE)
classifier.eval()

classes = checkpoint.get("classes", ["normal", "sleepy", "yawn"])

# ================================
# TRANSFORM
# ================================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ================================
# OPEN WEBCAM (FIXED)
# ================================
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)

# force resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("[ERROR] Unable to open webcam")
    exit()

print("[INFO] Webcam started. Press 'q' to quit.")

# ================================
# REAL-TIME LOOP
# ================================
while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARNING] Could not read frame")
        continue

    frame = cv2.flip(frame, 1)  # Mirror image (optional)

    results = yolo_face(frame, verbose=False)

    _frame_idx += 1
    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # extract face
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face_pil = transforms.functional.to_pil_image(face_rgb)
            face_tensor = transform(face_pil).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                pred = classifier(face_tensor)
                probs = torch.softmax(pred, dim=1).squeeze(0).cpu().numpy()
                label_index = int(probs.argmax())
                max_prob = float(probs.max())

                # base label mapping (before smoothing)
                if len(classes) >= 3:
                    base_label = classes[label_index] if label_index < len(classes) else 'unknown'
                else:
                    if DEBUG:
                        print(f"[DEBUG] raw probs={probs}, idx={label_index}, max_prob={max_prob:.3f}")
                    # fallback for 2-class model
                    base_label = 'normal' if max_prob < CONF_THRESHOLD else (classes[label_index] if label_index < len(classes) else 'unknown')

            # compute center and match to existing trackers
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            matched_id = None
            best_dist = None
            for tid, tr in list(trackers.items()):
                tx, ty = tr['center']
                dist = math.hypot(tx - cx, ty - cy)
                if dist <= CENTER_MATCH_DIST and (best_dist is None or dist < best_dist):
                    matched_id = tid
                    best_dist = dist

            if matched_id is None:
                # create new tracker
                tid = _next_tracker_id
                _next_tracker_id += 1
                trackers[tid] = {'center': (cx, cy), 'history': deque(maxlen=FRAMES_TO_KEEP), 'last_seen': _frame_idx}
                matched_id = tid
            else:
                # update center and last_seen
                trackers[matched_id]['center'] = (cx, cy)
                trackers[matched_id]['last_seen'] = _frame_idx

            # append this prediction to history
            trackers[matched_id]['history'].append((base_label, max_prob))

            # cleanup old trackers
            for tid, tr in list(trackers.items()):
                if _frame_idx - tr['last_seen'] > TRACKER_TIMEOUT:
                    del trackers[tid]

            # majority vote over history (by label count)
            hist = [h[0] for h in trackers[matched_id]['history']]
            if hist:
                most_common_label = Counter(hist).most_common(1)[0][0]
            else:
                most_common_label = base_label

            label = most_common_label

            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.rectangle(frame, (x1, y1), (x2, y2),
                          (0, 255, 0), 2)

    # SHOW the frame (fix for black window)
    cv2.imshow("Real-Time Yawn/Sleepy Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
