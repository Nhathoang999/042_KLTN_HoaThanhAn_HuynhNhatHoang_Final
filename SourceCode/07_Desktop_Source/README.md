# Fall Detection Desktop Package

Bộ chạy Windows gồm backend PMG–Transformer, MediaPipe Pose và frontend production build.

## Cài lần đầu

1. Cài Python 3.11 64-bit.
2. Giải nén toàn bộ ZIP vào một thư mục không dấu nếu có thể.
3. Chạy `INSTALL.bat` khi máy có Internet để tạo `.venv` và cài dependency.
4. Nếu cần Telegram, Gmail hoặc Blynk, điền bí mật vào `.env`. Không chia sẻ file này.

## Chạy

- Chạy `RUN_APP.bat`; trình duyệt tự mở `http://127.0.0.1:5173`.
- Chạy `STOP_APP.bat` để dừng cả frontend và backend.
- Log chẩn đoán nằm trong `logs/`.

Frontend đã được build sẵn nên máy đích không cần Node.js hoặc npm. Camera USB cần được Windows nhận diện và không bị ứng dụng khác chiếm dụng.
