import os
import cv2
import time
import subprocess
import numpy as np
import tensorflow as tf
import mss
import pygetwindow as gw
import serial
import serial.tools.list_ports

# ==========================================
# 1. KONFIGURASI SCRCPY USB, MODEL, & SERIAL
# ==========================================
SCRCPY_PATH = r"C:\Users\user\AppData\Local\Microsoft\WinGet\Packages\Genymobile.scrcpy_Microsoft.Winget.Source_8wekyb3d8bbwe\scrcpy-win64-v5.0.1\scrcpy.exe"

if os.path.exists(r"exported_model\saved_model"):
    SAVED_MODEL_PATH = r"exported_model\saved_model"
else:
    SAVED_MODEL_PATH = r"C:\Users\user\Downloads\exported_model\saved_model"

SERIAL_PORT = "AUTO"   # Otomatis cari port NodeMCU (atau ganti manual misal "COM3")
BAUD_RATE = 115200
STABLE_FRAMES_REQUIRED = 5   # Harus stabil 5 frame berturut-turut sebelum sortir

# --- Pengaman supaya motor tidak "ngok-ngokan" kena perintah berulang ---
SORT_TIMEOUT = 15.0          # detik. Satu siklus sortir di ino sekitar 5-6 detik,
                             # jadi 15 detik itu aman (dulu 8 detik terlalu mepet)
SIM_DURATION = 2.0           # lama simulasi kalau MCU tidak terhubung
COOLDOWN_AFTER_DONE = 1.0    # detik jeda setelah DONE sebelum boleh sortir lagi
REQUIRE_EMPTY_AFTER_SORT = True   # harus "kosong" dulu sebelum sortir berikutnya
EMPTY_FRAMES_REQUIRED = 10        # kosong 10 frame berturut-turut = siap lagi

# Pemetaan Nama Kelas, Warna, Threshold, & Perintah Serial ke NodeMCU
# IC -> '1' (0 deg) | LED -> '2' (-30 deg) | Resistor -> '3' (+30 deg)
CLASS_CONFIG = {
    1: {"name": "IC",       "color": (255, 140, 0), "thresh": 0.55, "cmd": b"1", "angle": "0 deg"},
    2: {"name": "LED",      "color": (0, 255, 0),   "thresh": 0.55, "cmd": b"2", "angle": "-30 deg"},
    3: {"name": "Resistor", "color": (0, 165, 255), "thresh": 0.28, "cmd": b"3", "angle": "+30 deg"},
}

# ==========================================
# 2. KONEKSI SERIAL OTOMATIS KE NODEMCU
# ==========================================
def find_nodemcu_port():
    ports = list(serial.tools.list_ports.comports())

    # Prioritas 1: chip USB-serial yang umum di NodeMCU
    for p in ports:
        desc = (p.description + " " + p.device).lower()
        if any(k in desc for k in ["ch340", "ch341", "cp210", "nodemcu"]):
            return p.device

    # Prioritas 2: nama umum lainnya
    for p in ports:
        desc = (p.description + " " + p.device).lower()
        if any(k in desc for k in ["usb serial", "uart", "usb-serial"]):
            return p.device

    return None


def connect_nodemcu(port_pref="AUTO", baud=115200):
    target_port = port_pref if port_pref != "AUTO" else find_nodemcu_port()

    if not target_port:
        print("[PERINGATAN] Port COM NodeMCU tidak ditemukan! Program berjalan dalam mode simulasi tanpa motor.")
        return None

    try:
        ser = serial.Serial(target_port, baud, timeout=0.05)
        time.sleep(2.0)  # Tunggu reset otomatis NodeMCU saat port dibuka
        ser.reset_input_buffer()
        print(f"[SUKSES] Terhubung ke NodeMCU ESP8266 pada port {target_port} ({baud} baud)!")
        return ser
    except Exception as e:
        print(f"[ERROR] Gagal membuka port {target_port}: {e}")
        return None


def read_mcu_lines(mcu):
    """Baca semua baris yang masuk dari NodeMCU, kembalikan list teks."""
    lines = []
    try:
        while mcu.in_waiting > 0:
            line = mcu.readline().decode("utf-8", errors="ignore").strip()
            if line:
                lines.append(line)
    except Exception as e:
        print(f"[ERROR] Gagal baca serial: {e}")
    return lines

# ==========================================
# 3. PIPELINE PREPROCESSING (OPSIONAL / TOGGLE 'P')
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
# 4. KONTROL KAMERA & SENTER HP VIA USB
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
# 5. CENTROID TRACKER REAL-TIME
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
# 6. MAIN LOOP DETEKSI & KENDALI SERIAL
# ==========================================
def main():
    print(f"[INFO] Memuat model SSDLite-MobileNetV2 dari: {SAVED_MODEL_PATH}")
    detect_fn = tf.saved_model.load(SAVED_MODEL_PATH)
    print("[SUKSES] Model siap!")

    mcu = connect_nodemcu(SERIAL_PORT, BAUD_RATE)

    print("[INFO] Menghubungkan kamera & menyalakan senter HP via USB...")
    scrcpy_proc, cam_win = start_phone_camera()

    if cam_win is None:
        print("[ERROR] Jendela kamera HP gagal terbuka. Pastikan kabel USB & USB Debugging aktif.")
        if scrcpy_proc:
            scrcpy_proc.terminate()
        if mcu:
            mcu.close()
        return

    sct = mss.mss()
    tracker = SimpleTracker(max_distance=70)
    prev_time = time.time()
    use_filter = False

    # Variabel status handshake serial
    candidate_cls = None
    stable_count = 0
    is_sorting = False
    sort_start_time = 0.0
    status_text = "Menunggu komponen..."

    # Variabel "siap lagi" setelah sortir
    need_empty = False          # True = harus kosong dulu baru boleh sortir lagi
    empty_count = 0
    cooldown_until = 0.0

    def finish_sorting(msg):
        """Dipanggil saat satu siklus sortir selesai (DONE / timeout / simulasi)."""
        nonlocal is_sorting, candidate_cls, stable_count, status_text
        nonlocal need_empty, empty_count, cooldown_until
        is_sorting = False
        candidate_cls = None
        stable_count = 0
        empty_count = 0
        need_empty = REQUIRE_EMPTY_AFTER_SORT
        cooldown_until = time.time() + COOLDOWN_AFTER_DONE
        status_text = msg

    print("[INFO] Sistem Aktif! Tekan 'P' ubah filter | 'R' reset kunci sortir | 'Q' keluar.")

    try:
        while True:
            # 1. Cek balasan "DONE" dari NodeMCU jika sedang menyortir
            if is_sorting:
                elapsed = time.time() - sort_start_time

                if mcu is not None:
                    for resp in read_mcu_lines(mcu):
                        if "DONE" in resp:
                            finish_sorting("Selesai! Ambil komponen...")
                            print("[MCU] Selesai menyortir (DONE).")
                            break
                    else:
                        if elapsed > SORT_TIMEOUT:
                            finish_sorting("Timeout MCU. Cek kabel/power.")
                            print("[PERINGATAN] Tidak ada balasan DONE dari NodeMCU (timeout).")
                else:
                    if elapsed > SIM_DURATION:
                        finish_sorting("Simulasi selesai. Menunggu...")
            else:
                # Kosongkan sisa balasan lama (mis. DONE telat) biar tidak numpuk
                if mcu is not None:
                    read_mcu_lines(mcu)

            # 2. Tangkap layar jendela scrcpy
            monitor = {
                "top": cam_win.top + 2,
                "left": cam_win.left + 2,
                "width": max(10, cam_win.width - 4),
                "height": max(10, cam_win.height - 4)
            }
            screenshot = np.array(sct.grab(monitor))
            raw_frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

            processed_frame = preprocess_image(raw_frame) if use_filter else raw_frame.copy()
            display_frame = processed_frame.copy()
            h, w, _ = display_frame.shape

            # 3. Inferensi SSDLite-MobileNetV2 (320x320)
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

            best_cls_id = None
            best_score = 0.0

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

                    if scores[i] > best_score:
                        best_score = scores[i]
                        best_cls_id = cls_id

            # 4. Logika Stabilitas & Pengiriman Perintah Serial ke NodeMCU
            if not is_sorting:
                if time.time() < cooldown_until:
                    # Masih masa tenang setelah DONE: jangan kirim apa-apa
                    candidate_cls = None
                    stable_count = 0

                elif need_empty:
                    # Tunggu area kamera kosong dulu (komponen lama sudah pergi)
                    if best_cls_id is None:
                        empty_count += 1
                        status_text = f"Memastikan kosong ({empty_count}/{EMPTY_FRAMES_REQUIRED})"
                        if empty_count >= EMPTY_FRAMES_REQUIRED:
                            need_empty = False
                            empty_count = 0
                            status_text = "Siap! Menunggu komponen..."
                    else:
                        empty_count = 0
                        status_text = "Angkat komponen dulu..."

                elif best_cls_id is not None:
                    if best_cls_id == candidate_cls:
                        stable_count += 1
                    else:
                        candidate_cls = best_cls_id
                        stable_count = 1

                    cls_name = CLASS_CONFIG[best_cls_id]["name"]
                    status_text = f"Verifikasi: {cls_name} ({stable_count}/{STABLE_FRAMES_REQUIRED})"

                    if stable_count >= STABLE_FRAMES_REQUIRED:
                        cmd_byte = CLASS_CONFIG[best_cls_id]["cmd"]
                        angle_str = CLASS_CONFIG[best_cls_id]["angle"]
                        status_text = f"SORTIR -> {cls_name} ({angle_str})"
                        print(f"[KIRIM SERIAL] Kelas: {cls_name} | Byte: {cmd_byte} | Target Stepper 2: {angle_str}")

                        if mcu is not None:
                            try:
                                mcu.reset_input_buffer()   # buang sisa balasan lama
                                mcu.write(cmd_byte)
                                mcu.flush()
                            except Exception as e:
                                print(f"[ERROR] Gagal kirim serial: {e}")

                        is_sorting = True
                        sort_start_time = time.time()
                else:
                    candidate_cls = None
                    stable_count = 0
                    status_text = "Menunggu komponen..."

            # 5. Gambar Bounding Box & Tracking ID
            tracked_objects = tracker.update(current_centroids)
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

            # 6. Panel Status HUD
            curr_time = time.time()
            fps = 1.0 / max(1e-5, curr_time - prev_time)
            prev_time = curr_time

            cv2.rectangle(display_frame, (10, 10), (360, 118), (20, 20, 20), -1)
            cv2.putText(display_frame, f"FPS: {fps:.1f} | MCU: {'TERHUBUNG' if mcu else 'OFFLINE'}", (20, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
            cv2.putText(display_frame, f"IC: {counts['IC']} | LED: {counts['LED']} | Res: {counts['Resistor']}",
                        (20, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (200, 255, 200), 1)
            cv2.putText(display_frame, status_text,
                        (20, 84), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 220, 255), 2)
            cv2.putText(display_frame, "'P': Filter | 'R': Reset Kunci | 'Q': Keluar", (20, 108),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.43, (180, 180, 180), 1)

            cv2.imshow("Sistem Penyortir Otomatis (USB Serial)", display_frame)

            key = cv2.waitKey(1) & 0xFF
            if key in [ord('q'), ord('Q')]:
                break
            elif key in [ord('p'), ord('P')]:
                use_filter = not use_filter
            elif key in [ord('r'), ord('R')]:
                # Reset paksa: langsung siap deteksi lagi (tanpa nunggu kosong)
                is_sorting = False
                candidate_cls = None
                stable_count = 0
                need_empty = False
                empty_count = 0
                cooldown_until = 0.0
                if mcu is not None:
                    mcu.reset_input_buffer()
                status_text = "Kunci di-reset. Siap!"

    finally:
        cv2.destroyAllWindows()
        if scrcpy_proc:
            scrcpy_proc.terminate()
        if mcu:
            mcu.close()
        print("[INFO] Sistem ditutup dengan aman.")

if __name__ == "__main__":
    main() 