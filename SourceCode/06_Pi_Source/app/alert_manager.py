"""Bộ quản lý cảnh báo bốn trạng thái — cài đặt đúng Thuật toán 2.2 trong báo cáo.

Mỗi cửa sổ (bước trượt T_step = 15 khung) đưa vào một bộ (t_j, p_j, theta_bar_j):
  t_j        thời điểm kết thúc cửa sổ j (giây, đồng hồ monotonic)
  p_j        xác suất Fall của mô hình lai (Thuật toán 2.1)
  theta_bar  trung bình góc nghiêng thân (2.6) trên n_theta khung cuối của cửa sổ

Các bước 2.1 -> 2.4 được thực hiện tuần tự trong cùng một cửa sổ, nên với
theta_lie = 0 độ một cửa sổ có p >= tau được xác nhận và cảnh báo ngay.
"""
from __future__ import annotations

from dataclasses import dataclass

NORMAL = "BINH_THUONG"
SUSPECT = "NGHI_NGO"
CONFIRMED = "XAC_NHAN"
COOLDOWN = "CHO"


@dataclass
class Decision:
    state: str             # trạng thái sau khi xử lý cửa sổ
    alert: bool            # True nếu cửa sổ này phát một cảnh báo (bước 2.4)
    suspect_probability: float | None  # p_s gắn với cảnh báo


class AlertManager:
    def __init__(
        self,
        tau: float,
        theta_lie: float = 0.0,
        post_seconds: float = 3.0,
        cooldown_seconds: float = 30.0,
    ) -> None:
        if not 0.0 < tau < 1.0:
            raise ValueError("tau must be in (0, 1)")
        self.tau = float(tau)
        self.theta_lie = float(theta_lie)
        self.post_seconds = float(post_seconds)
        self.cooldown_seconds = float(cooldown_seconds)
        self.state = NORMAL
        self.t_s: float | None = None
        self.p_s: float | None = None
        self.t_alert: float | None = None

    def update(self, t: float, p: float, theta_bar: float) -> Decision:
        alert = False
        alert_p = None
        # 2.1 Hết thời gian chờ T_c -> trở về bình thường.
        if self.state == COOLDOWN and self.t_alert is not None and t - self.t_alert >= self.cooldown_seconds:
            self.state = NORMAL
        # 2.2 Cửa sổ vượt ngưỡng -> nghi ngờ.
        if self.state == NORMAL and p >= self.tau:
            self.state, self.t_s, self.p_s = SUSPECT, t, p
        # 2.3 Xác nhận tư thế nằm, hoặc hủy nghi ngờ khi quá T_post.
        if self.state == SUSPECT:
            if theta_bar >= self.theta_lie:
                self.state = CONFIRMED
            elif self.t_s is not None and t - self.t_s > self.post_seconds:
                self.state = NORMAL
        # 2.4 Phát cảnh báo rồi chuyển sang chờ.
        if self.state == CONFIRMED:
            self.t_alert = t
            alert, alert_p = True, self.p_s
            self.state = COOLDOWN
        return Decision(self.state, alert, alert_p)
