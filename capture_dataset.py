import cv2
import numpy as np
import os
import subprocess
import time
import mss
import pygetwindow as gw
from datetime import datetime

# ==========================================
# KONFIGURASI PATH SCRCPY & FOLDER DATASET
# ==========================================
# Sesuaikan path ini dengan lokasi file scrcpy.exe di laptopmu
SCRCPY_PATH = r"C:\Users\user\AppData\Local\Microsoft\WinGet\Packages\Genymobile.scrcpy_Microsoft.Winget.Source_8wekyb3d8bbwe\scrcpy-win64-v5.0.1\scrcpy.exe" 

BASE_DIR = "dataset"
CLASSES = {
    "1": "ic",
    "2": "led",
    "3": "resistor",
    "4": "campuran"
}

for folder_name in CLASSES.values():
    os.makedirs(os.path.join(BASE_DIR, folder_name), exist_ok=True)


def preprocess_image(frame):
    """
    Pipeline konvolusi & penyeragaman cahaya:
    1. Gaussian Blur 3x3 (menghapus noise halus)
    2. CLAHE pada ruang warna LAB (menyamakan pencahayaan)
    3. Konvolusi Sharpening (mempertegas tepi komponen elektronik)
    """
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
    sharpened = cv2.filter2D(light_normalized, -1, sharpen_kernel)
    return sharpened


def count_images(folder_path):
    return len([f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.png'))])


def start_phone_camera():
    """Menjalankan kamera belakang HP lewat USB tanpa instal aplikasi di HP"""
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
    
    # Tunggu hingga jendela kamera HP muncul
    for _ in range(20):
        wins = gw.getWindowsWithTitle(window_title)
        if wins:
            return proc, wins[0]
        time.sleep(0.5)
    return proc, None


def main():
    print("[INFO] Menghubungkan ke kamera HP via USB...")
    scrcpy_proc, cam_win = start_phone_camera()

    if cam_win is None:
        print("[ERROR] Jendela kamera HP gagal terbuka. Pastikan USB Debugging aktif dan SCRCPY_PATH benar.")
        if scrcpy_proc:
            scrcpy_proc.terminate()
        return

    current_key = "1"
    sct = mss.mss()

    print("\n=== KONTROL PENGAMBILAN DATASET (KAMERA HP USB) ===")
    print("[1] Folder IC | [2] Folder LED | [3] Folder Resistor | [4] Folder Campuran")
    print("[SPASI] Jepret & Simpan Hasil Konvolusi | [Q] Keluar")

    try:
        while True:
            # Ambil area koordinat jendela kamera HP secara real-time
            monitor = {
                "top": cam_win.top,
                "left": cam_win.left,
                "width": cam_win.width,
                "height": cam_win.height
            }
            screenshot = np.array(sct.grab(monitor))
            raw_frame = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)

            # Terapkan konvolusi & penyamaan cahaya
            processed_frame = preprocess_image(raw_frame)

            # Tampilkan hasil olahan di jendela Python
            display_frame = processed_frame.copy()
            active_class = CLASSES[current_key]
            save_dir = os.path.join(BASE_DIR, active_class)
            total_saved = count_images(save_dir)

            h, w, _ = display_frame.shape
            cv2.rectangle(display_frame, (w // 4, h // 4), (3 * w // 4, 3 * h // 4), (0, 255, 0), 1)
            cv2.rectangle(display_frame, (0, 0), (w, 60), (25, 25, 25), -1)
            cv2.putText(
                display_frame,
                f"Kelas: {active_class.upper()} | Tersimpan: {total_saved} foto",
                (15, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 255), 2
            )
            cv2.putText(
                display_frame,
                "[1]IC [2]LED [3]Res [4]Mix | [SPASI] Jepret | [Q] Keluar",
                (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1
            )

            cv2.imshow("Hasil Konvolusi Dataset (Tekan SPASI di Sini)", display_frame)

            key = cv2.waitKey(1) & 0xFF

            if chr(key) in CLASSES:
                current_key = chr(key)
                print(f"[INFO] Target folder diubah ke: dataset/{CLASSES[current_key]}")

            elif key == 32:  # Tombol SPASI
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
                filename = f"{active_class}_{timestamp}.jpg"
                filepath = os.path.join(save_dir, filename)

                cv2.imwrite(filepath, processed_frame)
                print(f"[TERSIMPAN] {filepath} (Total: {total_saved + 1})")

                flash = np.ones_like(display_frame) * 255
                cv2.imshow("Hasil Konvolusi Dataset (Tekan SPASI di Sini)", flash)
                cv2.waitKey(60)

            elif key == ord('q') or key == ord('Q'):
                break

    finally:
        cv2.destroyAllWindows()
        scrcpy_proc.terminate()
        print("[INFO] Koneksi kamera HP ditutup.")


if __name__ == "__main__":
    main()