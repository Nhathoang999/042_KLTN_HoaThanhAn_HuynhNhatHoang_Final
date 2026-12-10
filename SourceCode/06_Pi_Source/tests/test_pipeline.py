import numpy as np

from app.inference import normalize_upfall_frame, prepare_upfall_sequence
from app.runtime import has_required_pose_anchors, torso_angle_degrees


def valid_frame():
    frame = np.zeros((17, 3), dtype=np.float32)
    frame[:, 0] = np.linspace(0.35, 0.65, 17)
    frame[:, 1] = np.linspace(0.15, 0.90, 17)
    frame[:, 2] = 0.95
    frame[1, :2], frame[2, :2] = (0.42, 0.30), (0.58, 0.30)
    frame[7, :2], frame[8, :2] = (0.46, 0.56), (0.54, 0.56)
    return frame


def test_center_hip_and_torso_scale_normalization():
    result = normalize_upfall_frame(valid_frame()).reshape(17, 3)
    assert np.allclose((result[7, :2] + result[8, :2]) / 2, [0, 0], atol=1e-6)
    shoulder = (result[1, :2] + result[2, :2]) / 2
    hip = (result[7, :2] + result[8, :2]) / 2
    assert np.isclose(np.linalg.norm(shoulder - hip), 1.0, atol=1e-5)


def test_window_interpolates_missing_coordinates():
    frames = np.stack([valid_frame() for _ in range(30)])
    frames[5:9, 3, :2] = np.nan
    sequence = prepare_upfall_sequence(frames, np.ones(30, dtype=bool))
    assert sequence is not None
    assert sequence.shape == (30, 51)
    assert np.isfinite(sequence).all()


def test_rejects_window_with_more_than_30_percent_missing_pose():
    frames = np.stack([valid_frame() for _ in range(30)])
    detected = np.ones(30, dtype=bool)
    detected[:10] = False
    assert prepare_upfall_sequence(frames, detected) is None


def test_pose_anchor_gate_and_torso_angle():
    frame = valid_frame()
    assert has_required_pose_anchors(frame)
    assert torso_angle_degrees(frame) < 5
    frame[7, :2], frame[8, :2] = (0.20, 0.30), (0.28, 0.30)
    assert torso_angle_degrees(frame) > 80
    frame[7, :2] = np.nan
    assert not has_required_pose_anchors(frame)
