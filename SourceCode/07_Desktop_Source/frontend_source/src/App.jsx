import { useState, useEffect, useRef } from 'react';
import './App.css';

function App() {
  const [imageSrc, setImageSrc] = useState(null);
  const [connectionStatus, setConnectionStatus] = useState("CONNECTING"); // CONNECTING, CONNECTED, DISCONNECTED
  const [, setDetectionLabel] = useState("non_fall");
  const [confidence, setConfidence] = useState(0.0);
  const [isFall, setIsFall] = useState(false);
  const [visibleJoints, setVisibleJoints] = useState(0);
  const [modelVisibleJoints, setModelVisibleJoints] = useState(0);
  const [poseDetected, setPoseDetected] = useState(false);
  const [poseQualityOk, setPoseQualityOk] = useState(false);
  const [fallThreshold, setFallThreshold] = useState(90);
  const [videoSourceType, setVideoSourceType] = useState("webcam"); // webcam | video
  const [uploadedFileName, setUploadedFileName] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const [uploadMessage, setUploadMessage] = useState("");
  const [logs, setLogs] = useState([]);
  const [cameras, setCameras] = useState([]);
  const [selectedCameraIndex, setSelectedCameraIndex] = useState(0);
  const [isScanningCameras, setIsScanningCameras] = useState(false);

  const wsRef = useRef(null);
  const fileInputRef = useRef(null);

  const getBackendHost = () => {
    return window.location.hostname || "127.0.0.1";
  };

  const addLog = (message, type = "info") => {
    const timeStr = new Date().toLocaleTimeString('vi-VN');
    setLogs(prev => [{ time: timeStr, text: message, type }, ...prev.slice(0, 29)]);
  };

  const loadCameras = async ({ silent = false } = {}) => {
    setIsScanningCameras(true);
    try {
      const host = getBackendHost();
      const response = await fetch(`http://${host}:8002/cameras`);
      const result = await response.json();
      if (!response.ok) {
        throw new Error(result.detail || "Không thể quét camera");
      }

      setCameras(result.cameras || []);
      setSelectedCameraIndex(result.selected_camera_index ?? 0);
      if (!silent) {
        addLog(`Đã tìm thấy ${(result.cameras || []).length} camera khả dụng`, "success");
      }
    } catch (error) {
      console.error("Error scanning cameras:", error);
      if (!silent) addLog(`Lỗi quét camera: ${error.message}`, "danger");
    } finally {
      setIsScanningCameras(false);
    }
  };

  const connectWebSocket = () => {
    if (wsRef.current) {
      try {
        wsRef.current.close();
      } catch {
        // ignore
      }
    }

    setConnectionStatus("CONNECTING");
    const wsProtocol = window.location.protocol === "https:" ? "wss:" : "ws:";
    const host = getBackendHost();
    const wsUrl = `${wsProtocol}//${host}:8002/ws/video`;

    console.log("Connecting WebSocket to:", wsUrl);
    const ws = new WebSocket(wsUrl);
    wsRef.current = ws;

    ws.onopen = () => {
      console.log("WebSocket connected successfully!");
      setConnectionStatus("CONNECTED");
      addLog("Kết nối máy chủ Backend thành công (Port 8002)", "success");
    };

    ws.onmessage = (event) => {
      try {
        const data = JSON.parse(event.data);
        if (data.image) {
          setImageSrc(`data:image/jpeg;base64,${data.image}`);
        }
        
        const conf = parseFloat((data.confidence * 100).toFixed(1));
        setConfidence(conf);
        setDetectionLabel(data.label || "non_fall");
        setVisibleJoints(Number(data.visible_joints || 0));
        setModelVisibleJoints(Number(data.model_visible_joints || 0));
        setPoseDetected(Boolean(data.pose_detected));
        setPoseQualityOk(Boolean(data.pose_quality_ok));
        if (Number.isFinite(Number(data.fall_threshold))) {
          setFallThreshold(Number(data.fall_threshold) * 100);
        }

        if (data.source_type) {
          setVideoSourceType(data.source_type);
        }

        if (data.label === "fall") {
          setIsFall(true);
          // Add log if not repeated too rapidly
          setLogs(prev => {
            const lastLog = prev[0];
            const now = Date.now();
            if (!lastLog || lastLog.type !== "danger" || (now - (lastLog.timestamp || 0) > 4000)) {
              const timeStr = new Date().toLocaleTimeString('vi-VN');
              return [{ time: timeStr, text: `Phát hiện té ngã! Độ tin cậy: ${conf}%`, type: "danger", timestamp: now }, ...prev.slice(0, 29)];
            }
            return prev;
          });
        } else {
          setIsFall(false);
        }
      } catch (err) {
        console.error("Error parsing WS message:", err);
      }
    };

    ws.onclose = () => {
      // A manual reconnect closes the previous socket.  Its close event must
      // not overwrite the state of the newer socket or start another loop.
      if (wsRef.current !== ws) return;
      console.log("WebSocket connection closed.");
      setConnectionStatus("DISCONNECTED");
      setIsFall(false);
      addLog("Mất kết nối Backend. Bấm 'Kết nối lại WebSocket' để thử lại.", "danger");
    };

    ws.onerror = (error) => {
      console.error("WebSocket error:", error);
      setConnectionStatus("DISCONNECTED");
    };
  };

  /* The dashboard owns one startup WebSocket and one initial camera scan.
     Re-running this effect when callback identities change would reopen the
     camera and recreate the reconnect loop that this component prevents. */
  /* eslint-disable react-hooks/set-state-in-effect, react-hooks/exhaustive-deps */
  useEffect(() => {
    connectWebSocket();
    loadCameras({ silent: true });
    addLog("Khởi động hệ thống Edge Fall Detection Dashboard", "info");

    return () => {
      if (wsRef.current) wsRef.current.close();
    };
  }, []);
  /* eslint-enable react-hooks/set-state-in-effect, react-hooks/exhaustive-deps */

  const handleFileUpload = async (event) => {
    const file = event.target.files?.[0];
    if (!file) return;

    const formData = new FormData();
    formData.append("file", file);

    setIsUploading(true);
    setUploadMessage(`Đang tải lên: ${file.name}...`);
    addLog(`Đang gửi file video: ${file.name}`, "info");

    try {
      const host = getBackendHost();
      const response = await fetch(`http://${host}:8002/upload-video`, {
        method: "POST",
        body: formData,
      });
      const result = await response.json();
      
      if (result.status === "success" || result.info) {
        setUploadedFileName(file.name);
        setVideoSourceType("video");
        setUploadMessage(`Đang phát: ${file.name}`);
        addLog(`Tải lên thành công! Đang phân tích: ${file.name}`, "success");
      } else {
        setUploadMessage(`Lỗi tải lên: ${result.error || "Không xác định"}`);
        addLog(`Lỗi tải video: ${result.error}`, "danger");
      }
    } catch (error) {
      console.error("Error uploading video:", error);
      setUploadMessage("Không kết nối được Backend để tải video");
      addLog("Lỗi kết nối Backend khi tải video", "danger");
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleResetCamera = async () => {
    try {
      const host = getBackendHost();
      addLog(`Đang chuyển sang Camera ${selectedCameraIndex}...`, "info");
      const response = await fetch(`http://${host}:8002/select-camera`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ index: Number(selectedCameraIndex) }),
      });
      const result = await response.json();
      if (!response.ok || result.status !== "success") {
        throw new Error(result.detail || result.error || "Backend không thể chuyển camera");
      }
      console.log(result);
      setVideoSourceType("webcam");
      setUploadedFileName("");
      setUploadMessage("");
      addLog(`Đã kích hoạt Camera ${result.camera_index}`, "success");
    } catch (error) {
      console.error("Error resetting camera:", error);
      addLog(`Lỗi chuyển camera: ${error.message}`, "danger");
    }
  };

  const handleCameraChange = async (event) => {
    const nextIndex = Number(event.target.value);
    setSelectedCameraIndex(nextIndex);

    try {
      const host = getBackendHost();
      const response = await fetch(`http://${host}:8002/select-camera`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ index: nextIndex }),
      });
      const result = await response.json();
      if (!response.ok || result.status !== "success") {
        throw new Error(result.detail || result.error || `Không thể mở Camera ${nextIndex}`);
      }

      setVideoSourceType("webcam");
      setUploadedFileName("");
      setUploadMessage("");
      addLog(`Đã chuyển nguồn sang Camera ${nextIndex}`, "success");
    } catch (error) {
      console.error("Error selecting camera:", error);
      addLog(`Lỗi chuyển camera: ${error.message}`, "danger");
      await loadCameras({ silent: true });
    }
  };

  const clearLogs = () => {
    setLogs([]);
  };

  return (
    <div className={`app-root ${isFall ? "alarm-active" : ""}`}>
      {/* HEADER NAVBAR */}
      <header className="navbar">
        <div className="brand-group">
          <div>
            <h1 className="brand-title">Edge AI Fall Detection</h1>
            <p className="brand-subtitle">Hệ thống giám sát và phát hiện té ngã thời gian thực</p>
          </div>
        </div>

        <div className="header-actions">
          {/* Connection Status Badge */}
          <div className={`conn-pill ${connectionStatus.toLowerCase()}`}>
            <span className="dot-pulse"></span>
            <span>
              {connectionStatus === "CONNECTED" && "Máy chủ: Đang kết nối"}
              {connectionStatus === "CONNECTING" && "Đang thử kết nối..."}
              {connectionStatus === "DISCONNECTED" && "Mất kết nối Backend"}
            </span>
            {connectionStatus === "DISCONNECTED" && (
              <button className="btn-reconnect" onClick={connectWebSocket} title="Thử kết nối lại ngay">
                Thử lại
              </button>
            )}
          </div>

          {/* Fall Alert Indicator */}
          <div className={`alert-badge ${isFall ? "danger" : "safe"}`}>
            {isFall ? "PHÁT HIỆN TÉ NGÃ" : "HỆ THỐNG AN TOÀN"}
          </div>
        </div>
      </header>

      {/* MAIN LAYOUT */}
      <main className="dashboard-grid">
        {/* VIDEO STREAM CARD */}
        <section className="video-card">
          <div className="video-header">
            <div className="video-meta">
              <span className="live-indicator">
                <span className="blink-dot"></span> LIVE STREAM
              </span>
              <span className="source-pill">
                {videoSourceType === "webcam" ? `Camera ${selectedCameraIndex} Trực Tiếp` : `Video Test: ${uploadedFileName || "temp_video.mp4"}`}
              </span>
            </div>

            <div className="confidence-meter-mini">
              <span>Độ tin cậy:</span>
              <strong className={isFall ? "text-danger" : "text-success"}>{confidence}%</strong>
            </div>
          </div>

          <div className="video-viewport">
            {imageSrc ? (
              <img src={imageSrc} alt="AI Camera Stream" className="video-stream-img" />
            ) : (
              <div className="viewport-empty">
                <div className="spinner"></div>
                <p className="empty-title">Đang chờ luồng hình ảnh từ Backend...</p>
                <p className="empty-desc">
                  Hãy chắc chắn rằng bạn đã chạy server backend: <br />
                  <code>python -m uvicorn main:app --port 8002 --reload</code>
                </p>
                {connectionStatus === "DISCONNECTED" && (
                  <button className="btn-primary" onClick={connectWebSocket}>
                    Kết nối lại WebSocket
                  </button>
                )}
              </div>
            )}
            {imageSrc && (
              <div className={`pose-status-badge ${poseQualityOk ? "pose-ok" : "pose-warning"}`}>
                <strong>MediaPipe: {visibleJoints}/33 · AI: {modelVisibleJoints}/17</strong>
                <span>
                  {!poseDetected
                    ? "Không thấy người — đứng lùi và đưa toàn thân vào hình"
                    : poseQualityOk
                      ? "Đủ hông–vai để phân tích"
                      : "Thiếu hông/chân — chưa dùng kết quả dự đoán"}
                </span>
              </div>
            )}

          </div>

          {/* Stream Progress Bar & Confidence bar */}
          <div className="stream-footer">
            <div className="confidence-bar-container">
              <div className="bar-label">
                <span>Ngưỡng cảnh báo: {fallThreshold.toFixed(0)}%</span>
                <span>Xác suất té ngã: <strong>{confidence}%</strong></span>
              </div>
              <div className="progress-track">
                <div 
                  className={`progress-fill ${isFall ? "fill-danger" : "fill-safe"}`}
                  style={{ width: `${Math.min(100, Math.max(confidence, 2))}%` }}
                ></div>
              </div>
            </div>
          </div>
        </section>

        {/* SIDEBAR CONTROLS */}
        <aside className="controls-sidebar">
          {/* VIDEO SOURCE CONTROLS */}
          <div className="card control-box">
            <h2 className="card-title">Nguồn Video & Thử Nghiệm</h2>
            <p className="card-description">
              Chọn nguồn phát trực tiếp từ Webcam hoặc tải file video lên để kiểm tra mô hình AI.
            </p>

            <div className="camera-picker">
              <label htmlFor="camera-select">Camera trực tiếp</label>
              <div className="camera-picker-row">
                <select
                  id="camera-select"
                  value={selectedCameraIndex}
                  onChange={handleCameraChange}
                  disabled={isScanningCameras || cameras.length === 0}
                >
                  {cameras.length === 0 && (
                    <option value={selectedCameraIndex}>Chưa tìm thấy camera</option>
                  )}
                  {cameras.map((camera) => (
                    <option key={camera.index} value={camera.index}>
                      {camera.label} — {camera.backend}{camera.resolution ? ` (${camera.resolution})` : ""}
                    </option>
                  ))}
                </select>
                <button
                  type="button"
                  className="btn-scan-camera"
                  onClick={() => loadCameras()}
                  disabled={isScanningCameras}
                >
                  {isScanningCameras ? "Đang quét..." : "Quét lại"}
                </button>
              </div>
            </div>

            <div className="source-toggle-group">
              <button 
                type="button"
                className={`toggle-btn ${videoSourceType === "webcam" ? "active" : ""}`}
                onClick={handleResetCamera}
                disabled={cameras.length === 0}
              >
                Dùng Camera {selectedCameraIndex}
              </button>

              <button 
                type="button"
                className={`toggle-btn ${videoSourceType === "video" ? "active" : ""}`}
                onClick={() => fileInputRef.current?.click()}
              >
                Tải Video Test
              </button>
            </div>

            {/* Hidden native input */}
            <input 
              ref={fileInputRef}
              type="file"
              accept="video/mp4,video/avi,video/mov,video/mkv,.mp4,.avi,.mov"
              onChange={handleFileUpload}
              hidden
            />

            {/* Upload Zone / Feedback */}
            <div 
              className={`upload-dropzone ${videoSourceType === "video" ? "highlight" : ""}`}
              onClick={() => fileInputRef.current?.click()}
            >
              <div className="dropzone-text">
                <strong>Click để chọn video kiểm tra (.mp4, .avi)</strong>
                <p>Video sẽ được truyền vào luồng phân tích khung xương AI</p>
              </div>
            </div>

            {isUploading && (
              <div className="upload-status uploading">
                <span className="spinner-small"></span> Đang tải video lên server...
              </div>
            )}

            {uploadMessage && !isUploading && (
              <div className="upload-status success">
                {uploadMessage}
              </div>
            )}

            {videoSourceType === "video" && (
              <div className="video-playback-hint">
                <span className="badge-loop">Tự động lặp lại</span>
                Video sẽ tự động phát lại liên tục để bạn quan sát phát hiện té ngã.
              </div>
            )}
          </div>

          {/* SYSTEM INFO */}
          <div className="card info-box">
            <h2 className="card-title">Thông Tin Hệ Thống</h2>
            <div className="info-list">
              <div className="info-item">
                <span className="info-label">Thiết bị AI:</span>
                <span className="info-value">Edge Computing Node</span>
              </div>
              <div className="info-item">
                <span className="info-label">Kiến trúc AI:</span>
                <span className="info-value">PMG-TFNet (TFLite)</span>
              </div>
              <div className="info-item">
                <span className="info-label">Trích xuất xương:</span>
                <span className="info-value">MediaPipe Pose (17 Keypoints)</span>
              </div>
              <div className="info-item">
                <span className="info-label">Nguồn hiện tại:</span>
                <span className="info-value highlight">
                  {videoSourceType === "webcam" ? `Camera ${selectedCameraIndex}` : "Uploaded Video"}
                </span>
              </div>
              <div className="info-item">
                <span className="info-label">Cổng Backend:</span>
                <span className="info-value">8002 (WebSocket / HTTP)</span>
              </div>
            </div>
          </div>

          {/* EVENT LOGS */}
          <div className="card log-box">
            <div className="card-header-row">
              <h2 className="card-title">Nhật Ký Cảnh Báo</h2>
              {logs.length > 0 && (
                <button className="btn-clear-logs" onClick={clearLogs} title="Xóa nhật ký">
                  Xóa
                </button>
              )}
            </div>

            <div className="log-container">
              {logs.length === 0 ? (
                <p className="no-logs">Chưa có sự kiện cảnh báo nào.</p>
              ) : (
                logs.map((log, index) => (
                  <div key={index} className={`log-entry log-${log.type}`}>
                    <span className="log-time">[{log.time}]</span>
                    <span className="log-text">{log.text}</span>
                  </div>
                ))
              )}
            </div>
          </div>
        </aside>
      </main>
    </div>
  );
}

export default App;
