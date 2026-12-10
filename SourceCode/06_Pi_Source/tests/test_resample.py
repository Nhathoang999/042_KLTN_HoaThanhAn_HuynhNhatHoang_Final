import numpy as np

from app.inference import resample_window


def test_resample_slow_stream_to_18fps_grid():
    times = np.arange(0, 3.0, 1 / 8)               # Pi running at 8 FPS
    raw = np.zeros((len(times), 17, 3), np.float32)
    raw[:, 0, 0] = times                            # x grows 1 unit per second
    q = np.ones(len(times), bool)
    out, quality, real = resample_window(times, raw, q, t_end=times[-1], fps=18, seq_len=30)
    assert out.shape == (30, 17, 3) and quality.all()
    np.testing.assert_allclose(np.diff(out[:, 0, 0]), 1 / 18, atol=1e-5)   # same velocity as at 18 FPS
    assert 13 <= real <= 15                         # ~1.67 s * 8 FPS real frames


def test_resample_uses_nearest_when_neighbour_missing():
    times = np.array([0.0, 0.5, 1.0, 1.5, 2.0])
    raw = np.ones((5, 17, 3), np.float32)
    raw[3, 5] = np.nan
    out, _, _ = resample_window(times, raw, np.ones(5, bool), t_end=2.0, fps=18, seq_len=30)
    assert np.isfinite(out[:, 5]).all()


def test_resample_needs_enough_history():
    times = np.array([0.0, 0.5, 1.0])
    raw = np.ones((3, 17, 3), np.float32)
    assert resample_window(times, raw, np.ones(3, bool), t_end=1.0) is None
