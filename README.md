# Hệ thống Phát hiện Té ngã sử dụng PMG-Transformer (KLTN 042)

Repository lưu trữ toàn bộ mã nguồn, dữ liệu đã tiền xử lý, mô hình huấn luyện, chuyển đổi TFLite và ứng dụng triển khai cho đề tài Khóa luận Tốt nghiệp (**042_KLTN_HoaThanhAn_HuynhNhatHoang**).

- **Video Demo**: [YouTube Shorts](https://www.youtube.com/shorts/AzPN2go9Jsc) (xem thêm trong [`LinkDemo.txt`](./LinkDemo.txt))
- **Tài liệu hướng dẫn**: [`HuongDanSuDung.docx`](./HuongDanSuDung.docx)

---

## Tổng quan kiến trúc

Hệ thống nhận đầu vào từ camera (USB webcam / dữ liệu UP-Fall Camera 2), trích xuất khung xương bằng **MediaPipe Pose** (33 điểm → ánh xạ 17 điểm, cửa sổ 30 khung hình), sau đó đưa qua mô hình **PMG-TFNet** (trong báo cáo còn gọi là mô hình lai PMG–Transformer) dạng TFLite để phân loại té ngã và kích hoạt cảnh báo (Dashboard web, Telegram, Gmail, Blynk, tùy chọn còi GPIO trên Raspberry Pi).

```text
Camera USB / Video
   └─► MediaPipe Pose (33 landmarks → 17 keypoints, cửa sổ 30 frames)
          └─► PMG-Transformer (TFLite float16)
                 ├─► Dashboard Web (MJPEG + trạng thái thời gian thực)
                 └─► Cảnh báo đa kênh (Telegram / Gmail / Blynk / Buzzer GPIO)
```

---

## Cấu trúc thư mục

```text
.
├── HuongDanSuDung.docx                 # Tài liệu hướng dẫn sử dụng chi tiết
├── LinkDemo.txt                        # Đường dẫn video demo hệ thống
└── SourceCode/
    ├── 01_Data_Preprocessing/          # Tiền xử lý dữ liệu UP-Fall Camera 2 (17 keypoints, 30 frames)
    │   ├── notebook/up-fall-camera2.ipynb
    │   ├── upfall_camera2_skeleton_17kp_30f_full.npz
    │   ├── upfall_train.npz / upfall_val.npz / upfall_test.npz
    │   ├── class_weight.json
    │   └── dataset_summary.csv / trial_preprocessing_report.csv
    ├── 02_LSTM_NoAugment/              # Mô hình baseline LSTM (không augment)
    │   ├── train-upfall-no-lstm.ipynb
    │   └── upfall_lstm_baseline_LOCAL_DEPLOY.zip
    ├── 03_Transformer_NoAugment/       # Mô hình baseline Transformer (không augment)
    │   ├── train-upfall-no-trans.ipynb
    │   └── upfall_transformer_baseline_no_augument_LOCAL_DEPLOY.zip
    ├── 04_PMG_TFNet/                   # Huấn luyện mô hình đề xuất PMG-TFNet
    │   ├── pmg-tfnet.ipynb
    │   └── PMG_TFNet_outputs.zip
    ├── 05_Convert_TFLite/              # Phân tích lỗi event-level & chuyển đổi sang TFLite
    │   ├── 02_P3_EventLevel_ErrorAnalysis.ipynb
    │   ├── 03_P4_TFLite_Convert.ipynb
    │   ├── P3_outputs.zip
    │   └── edge_package.zip
    ├── 06_Pi_Source/                   # Source triển khai Edge Server trên Raspberry Pi 4/5
    └── 07_Desktop_Source/              # Source triển khai ứng dụng Desktop trên Windows
```

---

## Hướng dẫn chạy nhanh

### 1. Chạy trên Windows Desktop (`SourceCode/07_Desktop_Source`)

Xem chi tiết tại [`SourceCode/07_Desktop_Source/README.md`](./SourceCode/07_Desktop_Source/README.md).

1. Cài **Python 3.11 (64-bit)**.
2. Vào thư mục `SourceCode/07_Desktop_Source/` và chạy `INSTALL.bat` (cần Internet) để tạo `.venv` và cài đặt thư viện.
3. Nếu dùng cảnh báo Telegram, Gmail hoặc Blynk, sao chép `.env.example` thành `.env` và điền cấu hình (không chia sẻ hoặc commit `.env`).
4. Chạy `RUN_APP.bat` — trình duyệt sẽ mở giao diện tại `http://127.0.0.1:5173`.
5. Chạy `STOP_APP.bat` để dừng cả frontend và backend.

> Frontend đã được build sẵn trong `frontend_dist/`, nên máy chạy không cần cài Node.js hoặc npm.

### 2. Triển khai trên Raspberry Pi (`SourceCode/06_Pi_Source`)

Xem hướng dẫn đầy đủ tại [`SourceCode/06_Pi_Source/README.md`](./SourceCode/06_Pi_Source/README.md).

- **Yêu cầu**: Raspberry Pi 4 Model B hoặc Pi 5, **Raspberry Pi OS 64-bit (`aarch64`)**, Python 3.10–3.12 (thiết bị thử nghiệm: Debian 13 "trixie" + Python 3.11; xem README của Pi nếu dùng trixie), USB webcam UVC.
- Sao chép thư mục `SourceCode/06_Pi_Source/` lên Raspberry Pi, sau đó cài đặt và khởi chạy service:

```bash
cd ~/projects/fall_detection
sudo bash install.sh
sudo reboot
```

- Truy cập dashboard từ máy tính trong cùng mạng LAN qua `http://<IP_CUA_PI>:8002`.

---

## Lưu ý bảo mật

- Không commit file `.env` chứa token/mật khẩu (Telegram, Gmail, Blynk, API keys) lên Git. Các thư mục triển khai đã cung cấp sẵn `.env.example` để tham khảo cấu hình.
