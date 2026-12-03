import os
import cv2
import time
import subprocess
import numpy as np
import tensorflow as tf
import mss
import pygetwindow as gw

# ==========================================
# 1. KONFIGURASI SCRCPY USB & MODEL
# ==========================================
SCRCPY_PATH = r"C:\Users\user\AppData\Local\Microsoft\WinGet\Packages\Genymobile.scrcpy_Microsoft.Winget.Source_8wekyb3d8bbwe\scrcpy-win64-v5.0.1\scrcpy.exe"

# Otomatis cek path di folder proyek UAS_cv dulu, jika tidak ada cek Downloads
if os.path.exists(r"exported_model\saved_model"):
    SAVED_MODEL_PATH = r"exported_model\saved_model"
else:
    SAVED_MODEL_PATH = r"C:\Users\user\Downloads\exported_model\saved_model"

# Pemetaan Nama Kelas, Warna (BGR), & Threshold
CLASS_CONFIG = {
    1: {"name": "IC",       "color": (255, 140, 0), "thresh": 0.55},  # Biru Terang
    2: {"name": "LED",      "color": (0, 255, 0),   "thresh": 0.55},  # Hijau Neon
    3: {"name": "Resistor", "color": (0, 165, 255), "thresh": 0.28},  # Oranye (lebih sensitif untuk bodi tipis)
}

# ==========================================
# 2. PIPELINE PREPROCESSING (OPSIONAL / TOGGLE TOMBOL 'P')
# ==========================================
def preprocess_image(frame):
    denoised = cv2.GaussianBlur(frame, (3, 3), 0)

    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_normalized = clahe.apply(l_channel)
    light_normalized = cv2.cvtColor(cv2.merge((l_normalized, a_channel, b_channel)), cv2.COLOR_LAB2BGR)

    sharpen_kernel = np.array([
        [ 0, -1,  0],
        [-1,  5, -1],
        [ 0, -1,  0]
    ], dtype=np.float32)
    return cv2.filter2D(light_normalized, -1, sharpen_kernel)

# ==========================================
# 3. KONTROL KAMERA & SENTER HP VIA USB
# ==========================================
def start_phone_camera():
    window_title = "HP_CAM_STREAM"
    cmd = [
        SCRCPY_PATH,
        "--video-source=camera",
        "--camera-facing=back",
        "--camera-size=1280x720",
        "--camera-torch",
        "--no-audio",
        f"--window-title={window_title}",
        "--window-borderless",
        "--window-x=50",
        "--window-y=50",
        "--window-width=640"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    for _ in range(20):
        wins = gw.getWindowsWithTitle(window_title)
        if wins:
            return proc, wins[0]
        time.sleep(0.5)
    return proc, None

# ==========================================
# 4. CENTROID TRACKER REAL-TIME
# ==========================================
class SimpleTracker:
    def __init__(self, max_distance=70):
        self.next_id = 1
        self.objects = {}
        self.max_distance = max_distance

    def update(self, centroids):
        if len(centroids) == 0:
            self.objects.clear()
            return {}

        if len(self.objects) == 0:
            for c in centroids:
                self.objects[self.next_id] = c
                self.next_id += 1
            return self.objects

        updated_objects = {}
        used_ids = set()

        for cx, cy in centroids:
            best_id = None
            min_dist = self.max_distance
            for obj_id, (ox, oy) in self.objects.items():
                if obj_id in used_ids:
                    continue
                dist = np.hypot(cx - ox, cy - oy)
                if dist < min_dist:
                    min_dist = dist
                    best_id = obj_id

            if best_id is not None:
                updated_objects[best_id] = (cx, cy)
                used_ids.add(best_id)
            else:
                updated_objects[self.next_id] = (cx, cy)
                self.next_id += 1

        self.objects = updated_objects
        return self.objects

# ==========================================
# 5. MAIN LOOP DETEKSI & TRACKING
# ==========================================
def main():
    print(f"[INFO] Memuat model SSDLite-MobileNetV2 dari: {SAVED_MODEL_PATH}")
    detect_fn = tf.saved_model.load(SAVED_MODEL_PATH)
    print("[SUKSES] Model siap!")

    print("[INFO] Menghubungkan kamera & menyalakan senter HP via USB...")
    scrcpy_proc, cam_win = start_phone_camera()

    if cam_win is None:
        print("[ERROR] Jendela kamera HP gagal terbuka. Pastikan kabel USB & USB Debugging aktif.")
        if scrcpy_proc:
            scrcpy_proc.terminate()
        return

    sct = mss.mss()
    tracker = SimpleTracker(max_distance=70)
    prev_time = time.time()

    # Default False agar sama persis dengan evaluasi test.py (mAP 89.18%); tekan 'P' untuk ON/OFF filter
    use_filter = False

    print("[INFO] Kontrol Keyboard:")
    print("       - Tekan 'P' untuk ON/OFF filter CLAHE+Sharpen")
    print("       - Tekan 'Q' untuk keluar")

    try:
        while True:
            # Potong 2 piksel pinggiran jendela agar tidak ada garis border window yang mengganggu
            monitor = {
                "top": cam_win.top + 2,
                "left": cam_win.left + 2,
                "width": max(10, cam_win.width - 4),
                "height": max(10, cam_win.height - 4)
            }
            screenshot = np.array(sct.grab(monitor))
            raw_frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

            if use_filter:
                processed_frame = preprocess_image(raw_frame)
            else:
                processed_frame = raw_frame.copy()

            display_frame = processed_frame.copy()
            h, w, _ = display_frame.shape

            # PENTING: Resize eksplisit ke 320x320 sesuai konfigurasi Roboflow (Stretch to 320x320)
            model_input_bgr = cv2.resize(processed_frame, (320, 320), interpolation=cv2.INTER_LINEAR)
            rgb_frame = cv2.cvtColor(model_input_bgr, cv2.COLOR_BGR2RGB)
            input_tensor = tf.convert_to_tensor(rgb_frame, dtype=tf.uint8)[tf.newaxis, ...]
            detections = detect_fn(input_tensor)

            boxes = detections['detection_boxes'][0].numpy()
            classes = detections['detection_classes'][0].numpy().astype(int)
            scores = detections['detection_scores'][0].numpy()

            current_centroids = []
            valid_detections = []
            counts = {"IC": 0, "LED": 0, "Resistor": 0}

            # Catat skor tertinggi mentah untuk debugging langsung di layar
            top_raw_text = "-"
            if len(scores) > 0 and classes[0] in CLASS_CONFIG:
                top_raw_text = f"{CLASS_CONFIG[classes[0]]['name']} ({scores[0]*100:.0f}%)"

            for i in range(len(scores)):
                cls_id = classes[i]
                if cls_id not in CLASS_CONFIG:
                    continue

                if scores[i] >= CLASS_CONFIG[cls_id]["thresh"]:
                    ymin, xmin, ymax, xmax = boxes[i]
                    left, right = int(xmin * w), int(xmax * w)
                    top, bottom = int(ymin * h), int(ymax * h)
                    cx, cy = (left + right) // 2, (top + bottom) // 2

                    current_centroids.append((cx, cy))
                    valid_detections.append((left, top, right, bottom, cx, cy, cls_id, scores[i]))
                    counts[CLASS_CONFIG[cls_id]["name"]] += 1

            tracked_objects = tracker.update(current_centroids)

            # Gambar bounding box & ID tracking
            for left, top, right, bottom, cx, cy, cls_id, score in valid_detections:
                info = CLASS_CONFIG[cls_id]
                name = info["name"]
                color = info["color"]

                track_id = "?"
                for oid, (ox, oy) in tracked_objects.items():
                    if ox == cx and oy == cy:
                        track_id = oid
                        break

                cv2.rectangle(display_frame, (left, top), (right, bottom), color, 2)
                cv2.circle(display_frame, (cx, cy), 4, color, -1)

                label = f"#{track_id} {name} {score*100:.0f}%"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                cv2.rectangle(display_frame, (left, max(0, top - th - 8)), (left + tw + 6, top), color, -1)
                cv2.putText(display_frame, label, (left + 3, max(12, top - 4)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 2)

            # Panel status FPS, skor mentah, & mode filter
            curr_time = time.time()
            fps = 1.0 / max(1e-5, curr_time - prev_time)
            prev_time = curr_time

            cv2.rectangle(display_frame, (10, 10), (330, 118), (20, 20, 20), -1)
            cv2.putText(display_frame, f"FPS: {fps:.1f} | Filter [P]: {'ON' if use_filter else 'OFF (RAW)'}", (20, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
            cv2.putText(display_frame, f"IC: {counts['IC']} | LED: {counts['LED']} | Res: {counts['Resistor']}",
                        (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 255, 200), 1)
            cv2.putText(display_frame, f"Top Raw Score: {top_raw_text}",
                        (20, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 255), 1)
            cv2.putText(display_frame, "Tekan 'P' ubah filter | 'Q' keluar", (20, 108),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1)

            cv2.imshow("Deteksi & Tracking Komponen (USB)", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), ord('Q')]:
                break
            elif key in [ord('p'), ord('P')]:
                use_filter = not use_filter

    finally:
        cv2.destroyAllWindows()
        scrcpy_proc.terminate()
        print("[INFO] Senter & kamera HP USB ditutup.")

if __name__ == "__main__":
    main()