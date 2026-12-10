const $ = (id) => document.getElementById(id);

function value(id, text) { $(id).textContent = text; }
function escapeHtml(input) {
  return String(input ?? '').replace(/[&<>'"]/g, char => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', "'": '&#39;', '"': '&quot;'
  })[char]);
}

async function request(path, options = {}) {
  const headers = {...(options.headers || {})};
  const response = await fetch(path, {...options, headers, credentials: 'same-origin', cache: 'no-store'});
  // A Pi service restart rotates the in-memory browser session. Reloading the
  // dashboard obtains a fresh HttpOnly cookie without ever exposing a token.
  if (response.status === 401) {
    window.location.reload();
    throw new Error('401 Dashboard session expired');
  }
  if (!response.ok) throw new Error(`${response.status} ${await response.text()}`);
  return response.json();
}

function channelHtml(alerts) {
  const labels = {image: 'ẢNH (LƯU TRÊN PI)', telegram: 'TELEGRAM', email: 'EMAIL', blynk: 'BLYNK'};
  return ['image', 'telegram', 'email', 'blynk'].map(name => {
    const item = alerts[name] || {state: 'not_run', detail: ''};
    return `<div class="channel"><b>${labels[name]}</b><span class="${escapeHtml(item.state)}">${escapeHtml(item.state)}</span><small>${escapeHtml(item.detail)}</small></div>`;
  }).join('');
}

async function refresh() {
  try {
    const data = await request('/api/status');
    value('state', data.state);
    value('label', data.label);
    value('prob', `${(data.fall_probability * 100).toFixed(1)}% · ${data.alert_state || '--'} · ${data.decisions || 0} cửa sổ`);
    value('probTop', `${(data.fall_probability * 100).toFixed(1)}%`);
    value('probLabel', `Xác suất té ngã: ${(data.fall_probability * 100).toFixed(1)}%`);
    value('thresholdLabel', `Ngưỡng cảnh báo τ: ${(Number(data.fall_threshold || 0) * 100).toFixed(1)}%`);
    value('threshold', `τ = ${Number(data.fall_threshold || 0).toFixed(3)} · bước ${data.window_stride || '--'} khung`);
    value('joints', `${data.visible_joints}/33 · AI ${data.model_visible_joints}/17`);
    value('angle', `${data.torso_angle == null ? '--' : data.torso_angle.toFixed(1) + '°'} · θ̄ ${data.theta_bar == null ? '--' : data.theta_bar.toFixed(1) + '°'}`);
    value('captureFps', `${Number(data.capture_fps || 0).toFixed(1)} / ${Number(data.stream_fps || 0).toFixed(1)} FPS (max ${Number(data.stream_target_fps || 0).toFixed(0)})`);
    value('fps', `${data.inference_fps.toFixed(1)} FPS`);
    value('cameraFormat', `${data.camera_fourcc || '--'} · ${data.camera_width || '--'}×${data.camera_height || '--'}`);
    value('temporal', data.sequence_seconds == null ? '--' : `${data.sequence_seconds.toFixed(2)}s · ${data.temporal_quality}`);
    value('model', `PMG ${data.model_variant} · Pose ${data.pose_model_variant || '--'}`);
    $('channels').innerHTML = channelHtml(data.alerts);
    const online = data.state === 'running';
    const isFall = data.label === 'fall';
    $('connection').className = `conn-pill ${online ? 'connected' : 'connecting'}`;
    value('connectionText', online ? 'Máy chủ Pi: Đang kết nối' : 'Pi đang khởi động AI...');
    $('dot').className = `dot ${online ? 'online' : 'warn'}`;
    $('alertBadge').className = `alert-badge ${isFall ? 'danger' : 'safe'}`;
    value('alertBadge', isFall ? 'PHÁT HIỆN TÉ NGÃ' : 'HỆ THỐNG AN TOÀN');
    $('appRoot').className = `app-root ${isFall ? 'alarm-active' : ''}`;
    const percent = Math.max(2, Math.min(100, data.fall_probability * 100));
    $('progress').value = percent;
    $('progress').className = `progress-meter ${isFall ? 'danger' : 'safe'}`;
    const logs = await request('/api/events?limit=8');
    $('events').innerHTML = logs.events.length ? logs.events.map(e =>
      `<div class="event"><b>${escapeHtml(e.time)}</b><span>${(Number(e.confidence) * 100).toFixed(1)}% · θ̄ ${Number.isFinite(e.theta_bar) ? Number(e.theta_bar).toFixed(1) : '--'}°</span></div>`
    ).join('') : 'Chưa có sự kiện.';
  } catch (error) {
    $('dot').className = 'dot warn';
    $('connection').className = 'conn-pill disconnected';
    value('connectionText', 'Mất kết nối máy chủ Pi');
    value('state', 'Mất kết nối');
  }
}

$('stream').addEventListener('load', () => $('streamLoading').hidden = true);
$('stream').addEventListener('error', () => {
  $('streamLoading').hidden = false;
  setTimeout(() => { $('stream').src = `/video.mjpg?v=${Date.now()}`; }, 2500);
});
setInterval(() => value('clock', new Date().toLocaleTimeString('vi-VN')), 1000);
setInterval(refresh, 500);
$('stream').src = `/video.mjpg?v=${Date.now()}`;
refresh();
