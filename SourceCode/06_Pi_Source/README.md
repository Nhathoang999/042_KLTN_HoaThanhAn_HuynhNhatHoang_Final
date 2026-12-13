# Raspberry Pi OS Lite - PMG Transformer Fall Detection

Gói này chạy độc lập trên Raspberry Pi theo kiến trúc edge server:

```text
USB camera -> Raspberry Pi (MediaPipe 33 điểm -> 17 điểm -> PMG-Transformer)
                         |                         |
                         +-> lưu log/cảnh báo     +-> MJPEG + trạng thái HTTP
                                                       |
                                               PC mở trình duyệt qua LAN
```

Pi luôn xử lý AI, kể cả khi chưa có máy tính mở dashboard. Máy tính không chạy model và không cần cài Python.

## 1. Phần cứng và hệ điều hành

- Thiết bị thử nghiệm của khóa luận: Raspberry Pi 4 Model B. Pi 5 (RAM 4 GB trở lên) là khuyến nghị nếu cần FPS cao hơn.
- Raspberry Pi OS 64-bit (aarch64), Python 3.10–3.12. Thiết bị thử nghiệm của khóa luận chạy Raspberry Pi OS 64-bit bản **Debian 13 "trixie"** với Python 3.11 (Bảng 3.12 của báo cáo).
- Bản **Bookworm** có sẵn Python 3.11. Bản **trixie** mặc định dùng Python 3.13, nên cần cài thêm Python 3.11 rồi chỉ cho installer dùng bản đó, ví dụ `sudo PYTHON_BIN=/duong/dan/python3.11 bash install.sh`.
- USB webcam UVC cắm trực tiếp vào Pi; nguồn Pi phải đủ dòng.
- PC và Pi ở cùng LAN, router không bật AP/client isolation.

Không dùng Raspberry Pi OS 32-bit. MediaPipe Python ARM64 hiện chỉ có wheel tương thích Python 3.10-3.12; script cài đặt sẽ dừng với thông báo rõ ràng nếu nền tảng sai.

## 2. Chép source từ Windows sang Pi

Trong PowerShell, đứng ở thư mục gốc của repo, thay `pi-user` và IP:

```powershell
ssh pi-user@192.168.1.50 "mkdir -p ~/projects"
scp -r ".\SourceCode\06_Pi_Source" pi-user@192.168.1.50:~/projects/fall_detection
```

SSH vào Pi rồi chạy:

```bash
cd ~/projects/fall_detection
sudo bash install.sh
sudo reboot
```

`install.sh` cài thư viện hệ thống, tạo `.venv`, cài MediaPipe/LiteRT ARM64, tạo viewer token ngẫu nhiên ở phía server và bật service tự khởi động. Token không được in ra terminal hoặc đưa vào giao diện web.

Installer cố ý cài MediaPipe bằng `--no-deps`: metadata của wheel kéo JAX/JAXLIB cho công cụ chuyển đổi GenAI, trong khi PoseLandmarker của hệ thống không dùng chúng và PyPI không phát hành `jaxlib` cho Linux ARM64 này. Các dependency thật sự của Pose được khóa riêng trong `requirements-pi.txt`; cuối bước cài có smoke test tải OpenCV, MediaPipe Pose và LiteRT model trước khi tạo service.

Giữ đường dẫn cài đặt không có dấu cách. Installer trả quyền sở hữu `.venv`, `.env` và `data/` về user chạy service để Pi có thể lưu ảnh/log; không chạy service bằng root.

## 3. Mở dashboard từ máy tính

Trên Pi xem IP:

```bash
hostname -I
```

Kiểm tra giờ hệ thống vì timestamp của ảnh/email/Blynk phụ thuộc vào đồng hồ Pi:

```bash
sudo timedatectl set-timezone Asia/Ho_Chi_Minh
timedatectl status
```

Trên PC mở `http://IP_CUA_PI:8002`, ví dụ `http://192.168.1.50:8002`. Dashboard tự nhận một phiên `HttpOnly` từ Pi; không có ô nhập token và token không xuất hiện trong HTML, JavaScript, `localStorage` hoặc URL luồng camera. `VIEWER_TOKEN` trong `.env` chỉ dành cho client API kỹ thuật dùng header `Authorization: Bearer ...`.

Không hardcode token vào frontend. Trình duyệt lấy phiên tự động khi mở `/`; nếu service Pi restart, trang tự tải lại để nhận phiên mới. Nếu vẫn thấy nền tối, nút `Test Blynk` hoặc ô `Viewer token`, Pi đang chạy source cũ hoặc cache cũ: chép lại toàn bộ `pi_source`, restart service và nhấn `Ctrl+F5`.

Kiểm tra mạng khi PC không mở được trang:

```powershell
ping 192.168.1.50
Test-NetConnection 192.168.1.50 -Port 8002
```

## 4. Kiểm tra USB camera

```bash
v4l2-ctl --list-devices
v4l2-ctl -d /dev/video0 --list-formats-ext
groups
```

Camera đầu tiên là `CAMERA_INDEX=0`. Nếu webcam nằm ở `/dev/video2`, sửa `CAMERA_INDEX=2` trong `.env`, rồi:

```bash
sudo systemctl restart fall-detection-pi
```

## 5. Cơ chế cảnh báo (Thuật toán 2.2 trong báo cáo)

Runtime cài đặt đúng giao thức đã đánh giá ở Mục 3.3.5 / Bảng 3.9:

| Tham số | Biến `.env` | Giá trị | Ý nghĩa |
|---|---|---:|---|
| τ | `FALL_CONFIDENCE_THRESHOLD` | trống → 0,784 | Ngưỡng chọn trên S11–S12 (`hybrid_config.json`) |
| T_step | `WINDOW_STRIDE` | 15 khung | Một quyết định mỗi 15 khung, giống bước trượt khi huấn luyện |
| θ_lie | `LIE_ANGLE_DEGREES` | 0° | Ngưỡng góc nằm; 0° tương đương bỏ bước xác nhận tư thế |
| n_θ | `THETA_FRAMES` | 5 | Số khung cuối dùng tính θ̄ |
| T_post | `FALL_POST_CONFIRM_SECONDS` | 3 s | Thời gian tối đa chờ xác nhận |
| T_c | `FALL_ALERT_COOLDOWN_SECONDS` | 30 s | Thời gian chờ sau mỗi cảnh báo |

Luồng MediaPipe chỉ cập nhật bộ đệm 30 khung; mỗi 15 khung một cửa sổ được đẩy sang luồng `fall-classifier` để chạy mô hình lai (Thuật toán 2.1) và bộ quản lý cảnh báo bốn trạng thái `BINH_THUONG → NGHI_NGO → XAC_NHAN → CHO` (`app/alert_manager.py`). Cửa sổ không qua bộ lọc chất lượng (vai + hông ở khung cuối, ≥ 90% khung có pose hợp lệ, ≤ 30% khung mất pose) bị bỏ qua, giống bước lọc khi tạo dữ liệu.

Pi đã cài từ bản cũ (ngưỡng 0,90 + 5 lần liên tiếp + góc ≥ 45°) cần chuyển `.env`:

```bash
cd ~/projects/fall_detection
sudo bash apply_algorithm22.sh
```

Mỗi quyết định được ghi vào `data/metrics.csv` (xác suất, θ̄, trạng thái, độ dài cửa sổ thực tế, FPS, độ trễ MediaPipe, thời gian từng nhánh mô hình, độ trễ ra quyết định, nhiệt độ CPU, load, RAM) để lập bảng hiệu năng trong Chương 3. Tắt bằng `METRICS_LOG=false`.

Khung hiển thị vẽ đủ topology MediaPipe 33 điểm. Model chỉ dùng đúng 17 điểm của bài toán Camera 2, cửa sổ `(30, 51)`, nội suy thiếu điểm, Center-Hip và Torso-Scale. Không đổi thứ tự khớp.

Model mặc định là `float16`: kích thước nhỏ hơn float32 và sai lệch xác suất rất thấp trong kiểm tra parity. Không dùng `int8_full` làm mặc định vì bản model hiện tại có sai lệch xác suất lớn hơn đáng kể so với float32.

Đối chiếu 300 cửa sổ parity đi kèm dự án:

| Variant | Max sai lệch xác suất so với float32 | Tỷ lệ đổi lớp tại 0,784 |
|---|---:|---:|
| float16 | 0,001369 | 0% |
| dynamic range | 0,034700 | 0,33% |
| int8 full | 0,850840 | 9,67% |

Vì vậy `float16` là lựa chọn cân bằng an toàn cho bản test Pi này. Chỉ đổi variant sau khi benchmark lại trên chính Pi và đánh giá lại theo cùng protocol.

Camera cần thấy toàn thân, đặc biệt vai, hông và chân. Nếu dashboard báo `SHOW FULL BODY`, đặt camera lùi xa hoặc cao hơn; thêm góc camera thứ hai không bắt buộc cho pipeline hiện tại và model này không được huấn luyện để hợp nhất hai camera.

Pipeline huấn luyện dùng khoảng 18 FPS, nên cửa sổ 30 khung tương ứng khoảng 1,67 giây. Dashboard hiển thị `Cửa sổ thời gian`; trạng thái `low_fps` nghĩa là chuỗi đang dài hơn protocol huấn luyện và kết quả trên Pi cần được benchmark lại. Runtime dùng MediaPipe `LIVE_STREAM` bất đồng bộ và chỉ giữ khung mới nhất để tránh tích hàng đợi, không đổi 33 landmark đầu ra. Trước tiên giảm độ phân giải/web FPS như mục 8; không tự giảm 30 timestep.

## 6. Telegram, Gmail và Blynk

Sửa bí mật trong `~/projects/fall_detection/.env`; không đưa file này lên Git. Sau đó restart service.

```bash
nano ~/projects/fall_detection/.env
sudo systemctl restart fall-detection-pi
```

Blynk cần (Template → Datastreams → Virtual Pin):

- V0: String, trạng thái (PI ONLINE lúc khởi động, FALL DETECTED khi té).
- V1: Double, min 0, max 100, xác suất té (%).
- V2: String, link Google Maps/vị trí.
- V3: String, dòng trạng thái gửi mỗi `BLYNK_HEARTBEAT_SECONDS` giây (`giờ | nhãn | AI fps | nhiệt độ`).
- Event: Template → Events & Notifications, Event Code trùng `BLYNK_FALL_EVENT_CODE` (mặc định `fall_detected`), bật Notifications.
- `BLYNK_BASE_URL` phải là server đúng vùng tài khoản (xem góc phải dưới của blynk.cloud), ví dụ `https://sgp1.blynk.cloud`.
- Token là **Auth Token của Device** (Devices → chọn thiết bị → Device Info).

Kiểm tra nhanh toàn bộ cấu hình, script tự dò vùng server và in lỗi của Blynk:

```bash
cd ~/projects/fall_detection
.venv/bin/python blynk_test.py           # ghi thử V0..V3
.venv/bin/python blynk_test.py --event   # thêm sự kiện fall_detected để thử thông báo
```

Dashboard chỉ hiển thị trạng thái gửi Blynk; không có nút test, token hoặc cấu hình Blynk ở phía trình duyệt. Runtime tự ghi `PI ONLINE` vào V0 lúc khởi động và gửi sự kiện khi xác nhận té. Trạng thái từng kênh và lỗi gần nhất hiển thị ngay trên dashboard. Ảnh và log luôn được lưu cục bộ trước khi gửi ra ngoài:

```text
data/evidence/*.jpg
data/events.jsonl
data/runtime.log
```

Để tránh đầy thẻ nhớ, mặc định chỉ giữ 200 ảnh bằng chứng mới nhất và xoay `events.jsonl` ở 5 MB; chỉnh bằng `MAX_EVIDENCE_FILES` và `EVENT_LOG_MAX_BYTES`.

Vị trí trong cảnh báo (Telegram, Email, Blynk V2) lấy tự động theo thứ tự ưu tiên:

1. `LOCATION_LAT`, `LOCATION_LON` nếu được điền (chính xác nhất).
2. `LOCATION_FROM_WIFI=true`: Pi quét các Wi-Fi xung quanh bằng `nmcli` rồi định vị theo địa chỉ MAC của các điểm phát (Google Geolocation API nếu có `GOOGLE_GEOLOCATION_API_KEY`, nếu không dùng beaconDB miễn phí), sau đó đổi tọa độ thành địa chỉ bằng OpenStreetMap Nominatim. Sai số thường vài chục mét nếu các Wi-Fi đã có trong cơ sở dữ liệu.
3. `LOCATION_FROM_IP=true`: ước lượng theo IP Internet công cộng, chỉ chính xác mức quận/thành phố của nhà mạng.
4. `LOCATION_LABEL` luôn được ghi kèm phía trước. Kết quả được lưu 6 giờ.

Kiểm tra: `.venv/bin/python location_test.py`.

Đặt `LOCATION_FROM_WIFI=false` và `LOCATION_FROM_IP=false` nếu không muốn Pi gửi truy vấn tới dịch vụ định vị bên thứ ba.

Buzzer GPIO là tùy chọn và mặc định tắt. Khi dùng, nối đúng BCM pin đã đặt trong `BUZZER_GPIO_BCM`, bật `ENABLE_GPIO_BUZZER=true`; installer sẽ thêm user service vào nhóm `gpio` nếu nhóm này tồn tại.

## 7. Vận hành service

```bash
sudo systemctl status fall-detection-pi
journalctl -u fall-detection-pi -f
curl http://127.0.0.1:8002/healthz
sudo systemctl restart fall-detection-pi
sudo systemctl stop fall-detection-pi
```

Service chỉ ghi vào thư mục `data`, chạy bằng user thường, không có quyền nâng cao và tự khởi động lại khi lỗi. Port 8002 chỉ nên mở trong LAN tin cậy; không port-forward trực tiếp ra Internet. Nếu cần truy cập từ ngoài nhà, dùng VPN như WireGuard/Tailscale và vẫn giữ viewer token.

## 8. Chạy test và benchmark trên Pi

```bash
cd ~/projects/fall_detection
.venv/bin/pip install pytest==8.3.5
.venv/bin/python -m pytest -q tests
```

## 9. Camera rõ và tốc độ 20–25 FPS

Bản mặc định yêu cầu USB camera xuất `MJPG 640×480 @ 25 FPS`, stream web tối đa 25 FPS, JPEG quality 78 và Pose Landmarker Lite. Web vẫn giữ khung 640×480, còn Pose xử lý bản sao 320×240 để giảm tải CPU. Landmark là tọa độ chuẩn hóa nên Lite vẫn trả đúng 33 landmark MediaPipe; pipeline tiếp tục ánh xạ đúng 17 điểm `(x, y, visibility)` của bài toán, không đổi thứ tự khớp hoặc cửa sổ 30 frame. Đổi từ Full sang Lite và giảm ảnh đầu vào ưu tiên tốc độ trên Pi, đổi lại khả năng bắt khớp có thể thấp hơn khi người quá xa hoặc bị che khuất.

Với Pi đã cài từ bản cũ, `.env` không tự bị ghi đè. Chạy:

```bash
cd ~/projects/fall_detection
sudo bash tune_camera.sh
```

Nếu gặp `/usr/bin/python: No module named pip`, không cài package vào Python hệ thống. Chạy installer để tạo virtual environment riêng:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv
cd ~/projects/fall_detection
sudo bash install.sh
```

Sau đó mọi lệnh Python/pip của dự án phải dùng `.venv/bin/python` hoặc `.venv/bin/pip`, không dùng `/usr/bin/python`.

Dashboard hiển thị riêng `Camera / Web` và `Tốc độ AI`. Mục tiêu 20–25 FPS áp dụng cho capture/stream; FPS AI thực tế phụ thuộc Pi, camera và cảnh. Model được huấn luyện quanh 18–20 FPS nên `Tốc độ AI` cần tối thiểu khoảng 14,4 FPS để trạng thái temporal là `ok`. Không khai báo 25 FPS giả nếu camera chỉ thương lượng được 5/10 FPS.

Kiểm tra chế độ camera thực tế:

```bash
v4l2-ctl --device=/dev/video0 --list-formats-ext
journalctl -u fall-detection-pi -n 30 --no-pager
```

Runtime ghi rõ độ phân giải, FPS và FOURCC đã thương lượng. Nếu log không phải `MJPG`, chọn một tổ hợp MJPG mà camera thực sự hỗ trợ. `tune_camera.sh` đưa saturation, contrast và sharpness về mức trung tính của camera đã kiểm tra, đồng thời chọn chống nhấp nháy 50 Hz. Nhiễu nhẹ được giảm bằng temporal blend `0.12`; không tăng quá `0.25` vì sẽ tạo bóng chuyển động và làm sai khung xương.

Ảnh nhiễu màu toàn khung như TV mất sóng không thể sửa đúng bằng denoise phần mềm. Khi đó cần kiểm tra đúng `/dev/videoN`, đổi cổng/cáp USB, nguồn Pi đủ dòng, tránh hub không cấp nguồn và tăng ánh sáng. Dùng `v4l2-ctl --all --device=/dev/video0` để kiểm tra exposure/gain. Không dùng bộ lọc mạnh để che lỗi tín hiệu vì sẽ giảm FPS và làm mất landmark.

## 10. Cấu trúc

```text
pi_source/
  app/                 FastAPI, camera worker, pose, inference, alerts, dashboard
  runtime/assets/      pose_landmarker_lite.task + pose_landmarker_full.task
  runtime/models/      hybrid config + 5 model TFLite float16
  systemd/             service tự chạy khi boot
  tests/               kiểm tra normalization, interpolation, quality gates
  install.sh           cài đặt Raspberry Pi OS Lite
  apply_algorithm22.sh chuyển .env bản cũ sang cấu hình Thuật toán 2.2
  tune_camera.sh       nâng cấu hình camera/FPS cho bản Pi đã cài
  run.sh               chạy thủ công
  .env.example         cấu hình không chứa bí mật
```
